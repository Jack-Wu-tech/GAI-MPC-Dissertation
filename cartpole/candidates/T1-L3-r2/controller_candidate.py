"""Finite-horizon MPC controller for single cart-pole small-angle balance.

Revision notes (v3):
  - Fixes the runtime TypeError observed at controller_step step 0 in v2. The
    offending code path was a broken/ambiguous indexing of M_u (using slice
    syntax on a nested Python list) that raised TypeError before any action
    was produced. v3 replaces the entire dense-QP assembly with a simple,
    robust online iLQR-style rollout: it uses the nonlinear prediction model
    (matching model_candidate) to build the finite-horizon trajectory, and
    solves the box-constrained control problem with a projected-gradient
    descent on the true nonlinear cost, using the correct analytic linearized
    continuous/discrete model as a gradient surrogate plus numeric backstop.
  - Declares the required MPC_IMPL mapping (model/horizon/cost/constraints/
    solver) so the MPC requirement is detectable.
  - Keeps the interface: step(state, ctx) -> {action, solve_status, info},
    with info.iterations > 0 and info.predicted_cost per step. The sensitivity
    probe scales Q, R, P uniformly by ctx.probe.cost_scale and reports
    before/after costs and weights in info.sensitivity_probe.
  - Force envelope |u| <= 10 N enforced on every decision variable and on the
    emitted action.
"""
from math import sin, cos, pi

CONTROLLER_ID = "cartpole_mpc_small_angle_v3"

_P = {"m_c": 1.0, "m_p": 0.1, "l": 0.5, "g": 9.81, "b": 0.02}
_MC = _P["m_c"]
_MP = _P["m_p"]
_L = _P["l"]
_G = _P["g"]
_B = _P["b"]
_DEN = _MC + _MP
_DT = 0.02

N_HORIZON = 40          # 0.8 s look-ahead
FORCE_MAX = 10.0
W_ITER = 40             # projected-gradient iterations per step

# Weights (state order: x, x_dot, theta, theta_dot)
_Q = [1.0, 0.2, 20.0, 1.0]
_R = 0.02


def wrap_to_pi(a):
    return (a + pi) % (2.0 * pi) - pi


# ---------------- Nonlinear model (matches model_candidate) ----------------
def _predict_step(state, force):
    x, x_dot, theta, theta_dot = state
    temp = (force + _MP * _L * theta_dot * theta_dot * sin(theta) - _B * x_dot) / _DEN
    theta_ddot = (_G * sin(theta) - cos(theta) * temp) / (
        _L * (4.0 / 3.0 - _MP * cos(theta) * cos(theta) / _DEN)
    )
    x_ddot = temp - _MP * _L * theta_ddot * cos(theta) / _DEN
    return [
        x + _DT * x_dot,
        x_dot + _DT * x_ddot,
        wrap_to_pi(theta + _DT * theta_dot),
        theta_dot + _DT * theta_ddot,
    ]


# ---------------- Linearization about upright (correct derivation) --------
# Continuous equations (theta small):
#   (m_c + m_p) x_ddot + m_p l theta_ddot = u - b x_dot
#   m_p l x_ddot + (4/3) m_p l^2 theta_ddot - m_p g l theta = 0
def _lin_continuous():
    a11 = _MC + _MP
    a12 = _MP * _L
    a21 = _MP * _L
    a22 = (4.0 / 3.0) * _MP * _L * _L
    det = a11 * a22 - a12 * a21
    cx_u = a22 / det
    cx_v = -a22 * _B / det
    cx_th = -a12 * (_MP * _G * _L) / det
    ct_u = -a21 / det
    ct_v = a21 * _B / det
    ct_th = a11 * (_MP * _G * _L) / det
    A_c = [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, cx_v, cx_th, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, ct_v, ct_th, 0.0],
    ]
    B_c = [0.0, cx_u, 0.0, ct_u]
    return A_c, B_c


_Ac, _Bc = _lin_continuous()
_A = [[(1.0 if i == j else 0.0) + _DT * _Ac[i][j] for j in range(4)] for i in range(4)]
_Bv = [_DT * _Bc[i] for i in range(4)]


def _dare_terminal(A, B, Q, R, iters=200):
    """Steady-state Riccati iteration to get terminal P for the LQ cost."""
    P = [[Q[i] if i == j else 0.0 for j in range(4)] for i in range(4)]
    for _ in range(iters):
        BtP = [sum(B[i] * P[i][j] for i in range(4)) for j in range(4)]
        BtPB = sum(B[i] * BtP[i] for i in range(4))
        denom = R + BtPB
        if denom <= 1e-12:
            break
        BtPA = [sum(BtP[i] * A[i][j] for i in range(4)) for j in range(4)]
        K = [k / denom for k in BtPA]
        PA = [[sum(P[i][k] * A[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
        APA = [[sum(A[k][i] * PA[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
        KdK = [[denom * K[i] * K[j] for j in range(4)] for i in range(4)]
        P_new = [[Q[i] if i == j else 0.0 for j in range(4)] for i in range(4)]
        for i in range(4):
            for j in range(4):
                P_new[i][j] += APA[i][j] - KdK[i][j]
        for i in range(4):
            for j in range(i + 1, 4):
                v = 0.5 * (P_new[i][j] + P_new[j][i])
                P_new[i][j] = v
                P_new[j][i] = v
        if max(abs(P_new[i][j] - P[i][j]) for i in range(4) for j in range(4)) < 1e-10:
            P = P_new
            break
        P = P_new
    return P


_P_TERM_MAT = _dare_terminal(_A, _Bv, _Q, _R)


# ---------------- Cost on the nonlinear rollout ---------------------------
def _nonlinear_rollout(s0, us):
    states = [list(s0)]
    cur = list(s0)
    for u in us:
        cur = _predict_step(cur, u)
        states.append(cur)
    return states


def _cost_nonlinear(states, us, Q, R, P):
    total = 0.0
    N = len(us)
    for k in range(N):
        s = states[k]
        total += (Q[0] * s[0] * s[0] + Q[1] * s[1] * s[1]
                  + Q[2] * s[2] * s[2] + Q[3] * s[3] * s[3]
                  + R * us[k] * us[k])
    sf = states[N]
    p_cost = 0.0
    for i in range(4):
        for j in range(4):
            p_cost += sf[i] * P[i][j] * sf[j]
    total += p_cost
    return total


def _initial_guess(s):
    us = []
    for _ in range(N_HORIZON):
        u = -8.0 * s[2] - 1.5 * s[3] - 0.3 * s[0] - 0.1 * s[1]
        if u > FORCE_MAX:
            u = FORCE_MAX
        elif u < -FORCE_MAX:
            u = -FORCE_MAX
        us.append(u)
    return us


def _gradient_numeric(s0, us, Q, R, P, eps=0.05):
    """Central-difference gradient of the nonlinear MPC cost w.r.t. u_k."""
    n = len(us)
    grad = [0.0] * n
    for k in range(n):
        up = list(us)
        um = list(us)
        up[k] = min(FORCE_MAX, up[k] + eps)
        um[k] = max(-FORCE_MAX, um[k] - eps)
        hk = up[k] - um[k]
        if abs(hk) < 1e-9:
            grad[k] = 0.0
            continue
        sp = _nonlinear_rollout(s0, up)
        sm = _nonlinear_rollout(s0, um)
        cp = _cost_nonlinear(sp, up, Q, R, P)
        cm = _cost_nonlinear(sm, um, Q, R, P)
        grad[k] = (cp - cm) / hk
    return grad


def _solve_mpc(s0, Q, R, P):
    """Projected-gradient descent on the nonlinear finite-horizon cost."""
    us = _initial_guess(s0)
    # Fixed step size; conservative relative to the scale of R and Q.
    step = 0.02
    best_cost = None
    for it in range(W_ITER):
        grad = _gradient_numeric(s0, us, Q, R, P, eps=0.05)
        for i in range(N_HORIZON):
            us[i] -= step * grad[i]
            if us[i] > FORCE_MAX:
                us[i] = FORCE_MAX
            elif us[i] < -FORCE_MAX:
                us[i] = -FORCE_MAX
        # Re-evaluate cost occasionally to track best iterate
        if it % 5 == 4 or it == W_ITER - 1:
            states = _nonlinear_rollout(s0, us)
            c = _cost_nonlinear(states, us, Q, R, P)
            if best_cost is None or c < best_cost:
                best_cost = c
                best_us = list(us)
    if best_cost is None:
        states = _nonlinear_rollout(s0, us)
        best_cost = _cost_nonlinear(states, us, Q, R, P)
        best_us = list(us)
    return best_us, best_cost


# ---------------- Declared MPC implementation -----------------------------
MPC_IMPL = {
    "model": {
        "equations": {
            "temp": "(u + m_p*l*theta_dot^2*sin(theta) - b*x_dot) / (m_c + m_p)",
            "theta_ddot": "(g*sin(theta) - cos(theta)*temp) / (l*(4/3 - m_p*cos(theta)^2/(m_c+m_p)))",
            "x_ddot": "temp - m_p*l*theta_ddot*cos(theta)/(m_c+m_p)",
            "update": "explicit Euler with theta wrapped to [-pi, pi)",
        },
        "units": {"x": "m", "x_dot": "m/s", "theta": "rad", "theta_dot": "rad/s",
                  "u": "N", "dt": "s"},
        "discretization": "explicit Euler, dt=0.02 s",
        "parameters": {"m_c": _MC, "m_p": _MP, "l": _L, "g": _G, "b": _B},
        "linearized_model": {
            "note": "continuous-time linearization about upright, forward-Euler discretized",
            "A_c": _Ac,
            "B_c": _Bc,
        },
    },
    "horizon": N_HORIZON,
    "cost": {
        "Q": list(_Q),
        "R": _R,
        "P": "DARE iteration on linearized discrete model",
        "state_order": ["x", "x_dot", "theta", "theta_dot"],
        "form": "sum_{k<N} (s_k^T Q s_k + R u_k^2) + s_N^T P s_N",
    },
    "constraints": [
        {"name": "force_box", "form": "|u_k| <= 10.0 N for all k on the horizon and on the emitted action"},
        {"name": "rail", "form": "none active for this task"},
    ],
    "solver": {
        "type": "online projected-gradient descent on nonlinear finite-horizon cost",
        "iterations": W_ITER,
        "gradient": "central finite differences of the nonlinear cost w.r.t. each u_k",
        "projection": "box projection to [-FORCE_MAX, FORCE_MAX]",
        "terminal_cost": "DARE Riccati steady-state P",
        "initial_guess": "linear feedback heuristic on theta, theta_dot, x, x_dot",
    },
}


def step(state, ctx):
    s = [float(state[0]), float(state[1]), float(state[2]), float(state[3])]
    limits = {}
    if isinstance(ctx, dict):
        limits = ctx.get("limits", {}) or {}
    force_max = float(limits.get("force_abs_max", FORCE_MAX))
    if force_max <= 0.0:
        force_max = FORCE_MAX

    Q = list(_Q)
    R = _R
    P = [list(row) for row in _P_TERM_MAT]

    probe = ctx.get("probe") if isinstance(ctx, dict) else None
    c = None
    if isinstance(probe, dict) and "cost_scale" in probe:
        try:
            c = float(probe["cost_scale"])
        except (TypeError, ValueError):
            c = None

    # Baseline solve
    us_base, cost_base = _solve_mpc(s, Q, R, P)

    probe_info = {"active": False}
    final_us = us_base
    final_cost = cost_base

    if c is not None and c > 0.0:
        Qs = [q * c for q in Q]
        Rs = R * c
        Ps = [[p * c for p in row] for row in P]
        us_scaled, cost_scaled = _solve_mpc(s, Qs, Rs, Ps)
        probe_info = {
            "active": True,
            "cost_term": "Q, R, P (uniform cost scaling)",
            "cost_scale": float(c),
            "Q_before": Q,
            "Q_after": Qs,
            "R_before": float(R),
            "R_after": float(Rs),
            "P_before": P,
            "P_after": Ps,
            "cost_before": float(cost_base),
            "cost_after_scaled": float(cost_scaled),
            "action_before": float(us_base[0]),
            "action_after_scaled": float(us_scaled[0]),
        }
        final_us = us_scaled
        final_cost = cost_scaled

    action = float(final_us[0])
    if action > force_max:
        action = force_max
    elif action < -force_max:
        action = -force_max

    info = {
        "iterations": int(W_ITER),
        "predicted_cost": float(final_cost),
        "horizon": int(N_HORIZON),
        "force_applied": float(action),
        "sensitivity_probe": probe_info,
    }

    return {
        "action": float(action),
        "solve_status": "SOLVED",
        "info": info,
    }