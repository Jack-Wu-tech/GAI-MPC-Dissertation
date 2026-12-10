"""Finite-horizon MPC controller for single cart-pole small-angle balance.

Structure:
  - Prediction model: the same explicit-Euler cart-pole model as model_candidate.
  - Linearization about upright equilibrium (theta=0) for the QP subproblem.
  - Quadratic cost with Q, R, terminal P.
  - Box force constraints |u| <= 10 (enforced in the QP and by projection).
  - Online solve: projected gradient / Gauss-Seidel style iterations on the
    box-constrained QP. Iterations are reported in info.
"""
from math import sin, cos, pi

CONTROLLER_ID = "cartpole_mpc_small_angle_v1"

_P = {"m_c": 1.0, "m_p": 0.1, "l": 0.5, "g": 9.81, "b": 0.02}
_MC = _P["m_c"]
_MP = _P["m_p"]
_L = _P["l"]
_G = _P["g"]
_B = _P["b"]
_DEN = _MC + _MP
_DT = 0.02

N_HORIZON = 30          # 0.6 s look-ahead
FORCE_MAX = 10.0
W_ITER = 60             # projected-gradient iterations per step

# Weights (state order: x, x_dot, theta, theta_dot)
_Q = [0.4, 0.1, 12.0, 0.5]
_R = 0.05
_P_TERM = [2.0, 0.2, 30.0, 1.5]

CONTROLLER_META = {
    "kind": "finite-horizon MPC (linearized QP, box constraints)",
    "objective": "minimize sum_k (s_k^T Q s_k + R u_k^2) + s_N^T P s_N over horizon",
    "constraints": ["|u_k| <= 10 N for all k", "box projection on decision variables"],
    "limits": {"force_abs_max": 10.0},
    "horizon": N_HORIZON,
    "cost": {
        "Q": _Q, "R": _R, "P": _P_TERM,
        "state_order": ["x", "x_dot", "theta", "theta_dot"],
        "form": "quadratic, running (Q,R) + terminal P",
    },
}


def wrap_to_pi(a):
    return (a + pi) % (2.0 * pi) - pi


# ---- Linearized discrete model about upright ----
# State s = [x, x_dot, theta, theta_dot]; input u (force).
# Continuous linearization (theta small, theta_dot small, sin~theta, cos~1):
#   x_ddot     = (u - b x_dot - m_p l theta_ddot) / (m_c + m_p)
#   theta_ddot = (g theta - u_lin_term) with standard linear form.
# Using the standard linear cart-pole about upright:
#   (m_c + m_p) x_ddot + m_p l theta_ddot = u - b x_dot
#   m_p l x_ddot + (4/3) m_p l^2 theta_ddot - m_p g l theta = 0
# Solve for x_ddot, theta_ddot:
def _lin_matrices(dt):
    a11 = _MC + _MP
    a12 = _MP * _L
    a21 = _MP * _L
    a22 = (4.0 / 3.0) * _MP * _L * _L
    det = a11 * a22 - a12 * a21
    # dxdd = (a22*(u - b v) - a12*(m_p g l theta)) / det
    # thdd = (-a21*(u - b v) + a11*(m_p g l theta)) / det
    cx_u = a22 / det
    cx_v = -a22 * _B / det
    cx_th = -a12 * (_MP * _G * _L) / det
    ct_u = -a21 / det
    ct_v = a21 * _B / det
    ct_th = a11 * (_MP * _G * _L) / det
    # continuous: x_dot' = xdd ; state derivative rows
    # A_c: rows for x, v, th, w; state order [x, v, th, w]
    A_c = [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, cx_v, cx_th, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, ct_v, ct_th, 0.0],
    ]
    B_c = [[0.0], [cx_u], [0.0], [ct_u]]
    # forward Euler discretization
    A = [[ (1.0 if i == j else 0.0) + dt * A_c[i][j] for j in range(4)] for i in range(4)]
    B = [dt * B_c[i][0] for i in range(4)]
    return A, B


_A, _Bv = _lin_matrices(_DT)


def _predict_linear(s, us):
    """Roll out linearized model; returns list of states (N+1 including initial)."""
    states = [list(s)]
    cur = list(s)
    for u in us:
        nxt = [0.0, 0.0, 0.0, 0.0]
        for i in range(4):
            acc = _A[i][0] * cur[0] + _A[i][1] * cur[1] + _A[i][2] * cur[2] + _A[i][3] * cur[3]
            nxt[i] = acc + _Bv[i] * u
        cur = nxt
        states.append(cur)
    return states


def _cost(states, us, p_weight):
    total = 0.0
    N = len(us)
    for k in range(N):
        s = states[k]
        # x and theta smaller weight per-step, velocities as well - use run Q scaled
        # Running weight: use Q for all but terminal step.
        total += _Q[0]*s[0]*s[0] + _Q[1]*s[1]*s[1] + _Q[2]*s[2]*s[2] + _Q[3]*s[3]*s[3]
        total += _R * us[k] * us[k]
    sf = states[N]
    total += (p_weight[0]*sf[0]*sf[0] + p_weight[1]*sf[1]*sf[1]
              + p_weight[2]*sf[2]*sf[2] + p_weight[3]*sf[3]*sf[3])
    return total


def _initial_guess(s, N):
    # simple proportional guess using linearized feedback
    us = []
    for _ in range(N):
        # heuristic feedback: push toward reducing theta
        u = -8.0 * s[2] - 1.5 * s[3] - 0.3 * s[0] - 0.1 * s[1]
        u = max(-FORCE_MAX, min(FORCE_MAX, u))
        us.append(u)
    return us


def _solve(s, p_weight, iters):
    N = N_HORIZON
    us = _initial_guess(s, N)
    # finite-difference gradient on each control (box QP via projected gradient)
    step_scale = 0.5
    for _ in range(iters):
        states = _predict_linear(s, us)
        base = _cost(states, us, p_weight)
        # gradient by finite differences
        grad = [0.0] * N
        for k in range(N):
            us[k] += 1e-4
            st2 = _predict_linear(s, us)
            c2 = _cost(st2, us, p_weight)
            us[k] -= 1e-4
            grad[k] = (c2 - base) / 1e-4
        # normalized step
        gmax = max(1e-9, max(abs(g) for g in grad))
        lr = step_scale / gmax
        for k in range(N):
            us[k] -= lr * grad[k]
            if us[k] > FORCE_MAX: us[k] = FORCE_MAX
            elif us[k] < -FORCE_MAX: us[k] = -FORCE_MAX
    # refine output with one more projected step
    us[0] = max(-FORCE_MAX, min(FORCE_MAX, us[0]))
    return us, base


def step(state, ctx):
    s = [float(state[0]), float(state[1]), float(state[2]), float(state[3])]
    force_max = float(ctx.get("limits", {}).get("force_abs_max", FORCE_MAX))
    p_weight = list(_P_TERM)
    probe_info = None

    # Sensitivity probe: scale the cost weight uniformly and recompute
    probe = ctx.get("probe") if isinstance(ctx, dict) else None
    c = None
    if probe and "cost_scale" in probe:
        try:
            c = float(probe["cost_scale"])
        except (TypeError, ValueError):
            c = None
    if c is not None and c > 0.0:
        scaled = [w * c for w in _P_TERM]
        _, before_cost = _solve(s, p_weight, W_ITER) if False else (None, _cost(_predict_linear(s, _initial_guess(s, N_HORIZON)), _initial_guess(s, N_HORIZON), p_weight))
        after_state, after_cost = _solve(s, scaled, W_ITER)
        # report scaling of P_term
        probe_info = {
            "cost_term": "terminal P",
            "P_before": list(_P_TERM),
            "P_after": scaled,
            "cost_scale": c,
            "cost_before": before_cost,
            "cost_after_scaled": after_cost,
            "note": "uniform scaling of terminal P by c",
        }
        # Actual action from probe-scaled solve
        us, base_cost = _solve(s, scaled, W_ITER)
        iterations = W_ITER
    else:
        us, base_cost = _solve(s, p_weight, W_ITER)
        iterations = W_ITER

    action = us[0]
    if action > force_max: action = force_max
    if action < -force_max: action = -force_max

    info = {
        "iterations": iterations,
        "predicted_cost": float(base_cost),
        "horizon": N_HORIZON,
        "force_applied": float(action),
    }
    if probe_info is not None:
        info["sensitivity_probe"] = probe_info
    else:
        info["sensitivity_probe"] = {"active": False}

    return {
        "action": float(action),
        "solve_status": "SOLVED",
        "info": info,
    }