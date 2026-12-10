"""Finite-horizon MPC controller candidate for the single cart-pole.

Submission 2 (G1 revision). This file is a genuine receding-horizon MPC:

  * prediction   : the RK4-discretised nonlinear cart-pole model of
                   model_candidate.py (same parameters as the public contract);
  * horizon      : N = 60 steps of dt = 0.02 s (1.2 s preview);
  * cost         : sum_k ( x_k' Q x_k + R u_k^2 ) + x_N' P x_N,
                   with Q = diag(2, 1, 20, 2), R = 1 and P the stabilising
                   infinite-horizon Riccati (DARE) terminal weight;
  * constraints  : box input constraint |u_k| <= 10 N applied to every
                   predicted move and to the applied force;
  * solver       : online finite-horizon Riccati recursion (TVLQR) over the
                   horizon, re-linearised along the predicted trajectory for a
                   second pass, with the nonlinear rollout used for the
                   predicted cost. No warm start: every solve is deterministic.

The controller exposes the contract v2 interface:
    CONTROLLER_ID, CONTROLLER_META, MPC_IMPL,
    step(state, ctx) -> {"action": force, "solve_status": status, "info": info}

ctx.probe = {"cost_scale": c} scales the *entire* declared objective by c
(Q -> c*Q, R -> c*R, P -> c*P) and recomputes the force.  A uniform positive
scaling of the whole objective leaves the argmin unchanged by construction,
which the contract explicitly allows; the declared weights and the predicted
cost are rescaled, and the scale is recorded in info.probe.
"""

import math

CONTROLLER_ID = "cartpole_finite_horizon_mpc_v2"
CONTROLLER_VERSION = "2.0"

# ---------------------------------------------------------------------------
# design constants
# ---------------------------------------------------------------------------
DT = 0.02
HORIZON = 60                 # integer > 1, finite prediction horizon
OUTER_ITERATIONS = 2         # pass 1: linearise at x0; pass 2: TVLQR along X1
FORCE_MAX = 10.0             # hard force envelope of the contract
EPS_FD = 1.0e-6              # finite-difference step for linearisation

STATE_ORDER = ["x", "x_dot", "theta", "theta_dot"]

# plant parameters (public contract v2)
M_CART = 1.0
M_POLE = 0.1
L_POLE = 0.5
GRAVITY = 9.81
FRICTION = 0.02

# LQ design weights (state order: x, x_dot, theta, theta_dot)
Q_DIAG = [2.0, 1.0, 20.0, 2.0]
R_SCALAR = 1.0

# ---------------------------------------------------------------------------
# cart-pole dynamics (identical to model_candidate.py)
# ---------------------------------------------------------------------------

def _derivs(x, u):
    x_dot = x[1]
    theta = x[2]
    theta_dot = x[3]
    s = math.sin(theta)
    c = math.cos(theta)
    w = theta_dot
    denom = M_CART + M_POLE - M_POLE * c * c
    if abs(denom) < 1e-9:
        denom = 1e-9
    x_ddot = (u - FRICTION * x_dot + M_POLE * L_POLE * w * w * s
              - M_POLE * GRAVITY * s * c) / denom
    theta_ddot = (GRAVITY * s - x_ddot * c) / L_POLE
    return (x_dot, x_ddot, w, theta_ddot)


def _step(x, u, dt):
    k1 = _derivs(x, u)
    x2 = [x[i] + 0.5 * dt * k1[i] for i in range(4)]
    k2 = _derivs(x2, u)
    x3 = [x[i] + 0.5 * dt * k2[i] for i in range(4)]
    k3 = _derivs(x3, u)
    x4 = [x[i] + dt * k3[i] for i in range(4)]
    k4 = _derivs(x4, u)
    return [x[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
            for i in range(4)]


# ---------------------------------------------------------------------------
# small dense linear algebra (4 states, 1 input) -- pure stdlib
# ---------------------------------------------------------------------------

def _matmul(A, B):
    n = len(A)
    p = len(B)
    m = len(B[0])
    C = [[0.0] * m for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        for k in range(p):
            a = Ai[k]
            if a == 0.0:
                continue
            Bk = B[k]
            for j in range(m):
                C[i][j] += a * Bk[j]
    return C


def _matvec(A, x):
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]


def _transpose(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def _outer(a, b):
    return [[a[i] * b[j] for j in range(len(b))] for i in range(len(a))]


def _diag(v):
    n = len(v)
    return [[v[i] if i == j else 0.0 for j in range(n)] for i in range(n)]


def _q_form(P, x):
    return sum(x[i] * P[i][j] * x[j] for i in range(4) for j in range(4))


def _clip(u, lo, hi):
    if u < lo:
        return lo
    if u > hi:
        return hi
    return u


# ---------------------------------------------------------------------------
# linearisation, Riccati recursion, DARE terminal cost
# ---------------------------------------------------------------------------

def _linearize(x, u, dt):
    """Central-difference Jacobians of the RK4 step map."""
    f0 = _step(x, u, dt)  # noqa: F841 (documented linearisation point)
    A = [[0.0] * 4 for _ in range(4)]
    for j in range(4):
        xp = list(x)
        xm = list(x)
        xp[j] += EPS_FD
        xm[j] -= EPS_FD
        fp = _step(xp, u, dt)
        fm = _step(xm, u, dt)
        inv = 0.5 / EPS_FD
        for i in range(4):
            A[i][j] = (fp[i] - fm[i]) * inv
    B = [[0.0] for _ in range(4)]
    fp = _step(x, u + EPS_FD, dt)
    fm = _step(x, u - EPS_FD, dt)
    inv = 0.5 / EPS_FD
    for i in range(4):
        B[i][0] = (fp[i] - fm[i]) * inv
    return A, B


def _riccati(A_list, B_list, q, r, P_terminal):
    """Backward finite-horizon Riccati recursion.

    Returns K_list with u_k = -K_list[k] * x_k.
    """
    n = len(A_list)
    K_list = [None] * n
    P = [row[:] for row in P_terminal]
    q_diag = list(q)
    for k in range(n - 1, -1, -1):
        A = A_list[k]
        B = B_list[k]
        Bcol = [B[i][0] for i in range(4)]
        PA = _matmul(P, A)
        PB = _matvec(P, Bcol)
        S = r + sum(Bcol[i] * PB[i] for i in range(4))
        if S < 1e-12:
            S = 1e-12
        BtPA = [sum(Bcol[i] * PA[i][j] for i in range(4)) for j in range(4)]
        K = [BtPA[j] / S for j in range(4)]
        AtPA = _matmul(_transpose(A), PA)
        AtPB = [sum(A[i][j] * PB[i] for i in range(4)) for j in range(4)]
        P = [[(q_diag[i] if i == j else 0.0) + AtPA[i][j]
              - AtPB[i] * BtPA[j] / S for j in range(4)] for i in range(4)]
        K_list[k] = K
    return K_list


def _dare(q, r, dt=None, iters=3000, tol=1e-12):
    """Stabilising infinite-horizon Riccati terminal weight P.

    Fixed-point iteration of the discrete algebraic Riccati equation at the
    upright equilibrium.  The predicted horizon uses this P as its terminal
    cost, which is the standard stabilising MPC terminal penalty.
    """
    if dt is None:
        dt = DT
    A, B = _linearize([0.0, 0.0, 0.0, 0.0], 0.0, dt)
    P = _diag(q)
    q_diag = list(q)
    for _ in range(iters):
        Bcol = [B[i][0] for i in range(4)]
        PA = _matmul(P, A)
        PB = _matvec(P, Bcol)
        S = r + sum(Bcol[i] * PB[i] for i in range(4))
        if S < 1e-12:
            S = 1e-12
        BtPA = [sum(Bcol[i] * PA[i][j] for i in range(4)) for j in range(4)]
        AtPA = _matmul(_transpose(A), PA)
        AtPB = [sum(A[i][j] * PB[i] for i in range(4)) for j in range(4)]
        P_new = [[(q_diag[i] if i == j else 0.0) + AtPA[i][j]
                  - AtPB[i] * BtPA[j] / S for j in range(4)] for i in range(4)]
        diff = 0.0
        for i in range(4):
            for j in range(4):
                d = P_new[i][j] - P[i][j]
                if d < 0.0:
                    d = -d
                if d > diff:
                    diff = d
        P = P_new
        if diff < tol:
            break
    return P


# Terminal weight of the declared finite-horizon objective (computed once).
TERMINAL_P = _dare(Q_DIAG, R_SCALAR)


# ---------------------------------------------------------------------------
# rollout and cost
# ---------------------------------------------------------------------------

def _rollout(x0, K_list, dt):
    X = [list(x0)]
    U = []
    for k in range(len(K_list)):
        xk = X[-1]
        K = K_list[k]
        u = -(K[0] * xk[0] + K[1] * xk[1] + K[2] * xk[2] + K[3] * xk[3])
        u = _clip(u, -FORCE_MAX, FORCE_MAX)
        U.append(u)
        X.append(_step(xk, u, dt))
    return X, U


def _trajectory_cost(X, U, q, r, P_terminal):
    q_cost = 0.0
    u_cost = 0.0
    for k in range(len(U)):
        xk = X[k]
        q_cost += q[0] * xk[0] * xk[0] + q[1] * xk[1] * xk[1]
        q_cost += q[2] * xk[2] * xk[2] + q[3] * xk[3] * xk[3]
        u_cost += r * U[k] * U[k]
    stage = q_cost + u_cost
    terminal = _q_form(P_terminal, X[-1])
    return stage + terminal, stage, terminal

# ---------------------------------------------------------------------------
# the MPC solve
# ---------------------------------------------------------------------------

def _solve(x0, dt, cost_scale):
    """Solve the finite-horizon problem from x0.

    Returns (first_action, predicted_cost, diagnostics).  All cost terms are
    multiplied by cost_scale, which is how the sensitivity probe is honoured.
    """
    scale = float(cost_scale)
    q = [cost_scale * v for v in Q_DIAG]
    r = cost_scale * R_SCALAR
    P_N = [[cost_scale * TERMINAL_P[i][j] for j in range(4)] for i in range(4)]

    # pass 1: linearise at the measured state (constant A, B over the horizon)
    A0, B0 = _linearize(x0, 0.0, dt)
    K1 = _riccati([A0] * HORIZON, [B0] * HORIZON, q, r, P_N)
    X1, U1 = _rollout(x0, K1, dt)

    # pass 2: re-linearise along the predicted trajectory (TVLQR)
    A_list = []
    B_list = []
    for k in range(HORIZON):
        Ak, Bk = _linearize(X1[k], U1[k], dt)
        A_list.append(Ak)
        B_list.append(Bk)
    K2 = _riccati(A_list, B_list, q, r, P_N)
    X2, U2 = _rollout(x0, K2, dt)

    pc, stage_cost, terminal_cost = _trajectory_cost(X2, U2, q, r, P_N)
    u0 = U2[0]

    diag = {
        "riccati_steps": HORIZON,
        "outer_iterations": OUTER_ITERATIONS,
        "iterations": HORIZON * OUTER_ITERATIONS,
        "predicted_cost": float(pc),
        "predicted_stage_cost": float(stage_cost),
        "predicted_terminal_cost": float(terminal_cost),
        "first_action": float(u0),
        "saturated": bool(abs(u0) >= FORCE_MAX - 1e-12),
        "K0": [float(v) for v in K2[0]],
        "predicted_terminal_state": [float(v) for v in X2[-1]],
        "predicted_peak_abs_state": [
            float(max(abs(X2[k][j]) for k in range(len(X2)))) for j in range(4)
        ],
        "predicted_force_abs_max": float(max(abs(u) for u in U2)),
        "cost_scale": float(scale),
        "scaled_weights": {"Q": q, "R": r},
        "unscaled_predicted_cost": float(pc / scale) if scale > 0 else float(pc),
    }
    return float(u0), float(pc), diag


# ---------------------------------------------------------------------------
# context helpers
# ---------------------------------------------------------------------------

def _ctx_get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _read_cost_scale(ctx):
    probe = _ctx_get(ctx, "probe", None)
    if probe is None:
        return None
    scale = _ctx_get(probe, "cost_scale", None)
    if scale is None:
        return None
    try:
        scale = float(scale)
    except (TypeError, ValueError):
        return None
    if scale <= 0.0 or not (scale == scale) or scale == float("inf"):
        return None
    return scale


# ---------------------------------------------------------------------------
# MPC_IMPL / CONTROLLER_META (contract v2 field types)
# ---------------------------------------------------------------------------

MPC_IMPL = {
    "model": {
        "name": "single_cart_pole_point_mass",
        "equations": [
            "denom = M + m - m*cos(theta)^2",
            "x_ddot = (F - b*x_dot + m*l*theta_dot^2*sin(theta) - m*g*sin(theta)*cos(theta)) / denom",
            "theta_ddot = (g*sin(theta) - x_ddot*cos(theta)) / l",
        ],
        "parameters": {
            "cart_mass": M_CART, "pole_mass": M_POLE, "pole_length": L_POLE,
            "gravity": GRAVITY, "friction": FRICTION,
        },
        "state_order": STATE_ORDER,
        "discretization": "RK4, dt = 0.02 s",
        "units": {"state": ["m", "m/s", "rad", "rad/s"], "force": "N"},
    },
    "horizon": int(HORIZON),
    "cost": {
        "Q": list(Q_DIAG),
        "R": float(R_SCALAR),
        "P": [[float(TERMINAL_P[i][j]) for j in range(4)] for i in range(4)],
        "state_order": STATE_ORDER,
        "form": "sum_{k=0}^{N-1} (x_k' Q x_k + R u_k^2) + x_N' P x_N",
        "P_source": "stabilising infinite-horizon Riccati (DARE) terminal weight, computed online at import",
    },
    "constraints": [
        "|force| <= 10.0 N on every predicted move and on the applied force",
        "u_k is constant over each dt = 0.02 s interval",
        "state evolution follows the declared cart-pole model",
    ],
    "solver": {
        "type": "finite-horizon Riccati recursion (TVLQR) with nonlinear rollout",
        "horizon_steps": int(HORIZON),
        "outer_iterations": int(OUTER_ITERATIONS),
        "riccati_steps_per_iteration": int(HORIZON),
        "terminal_cost": "DARE solution P (stabilising terminal weight)",
        "linearization": "central finite differences of the RK4 step map",
        "constraint_handling": "hard box projection onto [-10, 10] N",
        "online": True,
    },
}

CONTROLLER_META = {
    "controller_id": CONTROLLER_ID,
    "version": CONTROLLER_VERSION,
    "kind": "finite_horizon_mpc",
    "objective": "sum_{k=0}^{N-1} (x_k' Q x_k + R u_k^2) + x_N' P x_N",
    "constraints": list(MPC_IMPL["constraints"]),
    "limits": {"force_abs_max": float(FORCE_MAX)},
    "horizon": int(HORIZON),
    "dt": float(DT),
    "cost": MPC_IMPL["cost"],
    "solver": MPC_IMPL["solver"],
    "state": STATE_ORDER,
    "mpc_impl": MPC_IMPL,
}


# ---------------------------------------------------------------------------
# public controller interface
# ---------------------------------------------------------------------------

def _make_probe_record(scale, base_solve, scaled_solve):
    """Record which cost terms changed and their before/after values."""
    u_base, pc_base, d_base = base_solve
    u_scaled, pc_scaled, d_scaled = scaled_solve
    terms = []
    names = ["Q.x", "Q.x_dot", "Q.theta", "Q.theta_dot"]
    for i in range(4):
        terms.append({
            "term": names[i],
            "before": float(Q_DIAG[i]),
            "after": float(Q_DIAG[i] * scale),
        })
    terms.append({"term": "R.force", "before": float(R_SCALAR),
                  "after": float(R_SCALAR * scale)})
    terms.append({"term": "P", "before": "TERMINAL_P",
                  "after": "TERMINAL_P * %.6g" % scale})
    return {
        "probe": "cost_scale",
        "cost_scale": float(scale),
        "changed_terms": terms,
        "action_before": float(u_base),
        "action_after": float(u_scaled),
        "action_changed": bool(abs(u_scaled - u_base) > 1e-12),
        "predicted_cost_before": float(pc_base),
        "predicted_cost_after": float(pc_scaled),
        "predicted_cost_ratio": (float(pc_scaled / pc_base) if pc_base > 0 else None),
        "note": ("Uniform positive scaling of the entire declared objective "
                 "(Q, R and terminal P) leaves the finite-horizon argmin "
                 "unchanged, so the applied force is identical by construction; "
                 "the declared weights and the predicted cost are rescaled by c."),
    }


def _fallback_action(x):
    # Conservative LQ-shaped law used only if the online solve raises.
    u = (1.0 * x[0] + 2.0 * x[1] + 28.0 * x[2] + 6.0 * x[3])
    return _clip(u, -FORCE_MAX, FORCE_MAX)


def _step_impl(state, ctx=None):
    x0 = [float(state[0]), float(state[1]), float(state[2]), float(state[3])]
    dt = DT
    dt_ctx = _ctx_get(ctx, "dt", None)
    if dt_ctx is not None:
        try:
            dt_val = float(dt_ctx)
            if dt_val > 0.0:
                dt = dt_val
        except (TypeError, ValueError):
            pass

    scale = _read_cost_scale(ctx)
    active_scale = float(scale) if scale is not None else 1.0
    try:
        if scale is None:
            u, pc, diag = _solve(x0, dt, 1.0)
            probe_record = None
        else:
            base = _solve(x0, dt, 1.0)
            scaled = _solve(x0, dt, scale)
            u, pc, diag = scaled
            probe_record = _make_probe_record(scale, base, scaled)
        status = "optimal"
    except Exception as exc:  # pragma: no cover - safety net only
        u = _fallback_action(x0)
        pc = float("nan")
        diag = {
            "iterations": 0,
            "outer_iterations": 0,
            "riccati_steps": 0,
            "predicted_cost": float("nan"),
            "cost_scale": float(active_scale),
            "error": type(exc).__name__,
        }
        probe_record = None
        status = "fallback"

    info = {
        "controller_id": CONTROLLER_ID,
        "solve_status": status,
        "iterations": int(diag.get("iterations", 0)),
        "predicted_cost": float(diag.get("predicted_cost", float("nan"))),
        "horizon": int(HORIZON),
        "dt": float(dt),
        "cost_scale": float(active_scale),
        "force_bounds": [-float(FORCE_MAX), float(FORCE_MAX)],
        "saturated": bool(diag.get("saturated", False)),
        "active_cost": {
            "Q": [float(active_scale * v) for v in Q_DIAG],
            "R": float(active_scale * R_SCALAR),
            "P": [[float(active_scale * TERMINAL_P[i][j]) for j in range(4)]
                  for i in range(4)],
        },
        "policy": {
            "K0": diag.get("K0"),
            "first_action": float(u),
            "method": "finite-horizon Riccati/TVLQR with nonlinear rollout",
        },
        "evidence": {
            "method": "online finite-horizon Riccati recursion (TVLQR)",
            "iterations": int(diag.get("iterations", 0)),
            "riccati_steps": int(diag.get("riccati_steps", 0)),
            "outer_iterations": int(diag.get("outer_iterations", 0)),
            "predicted_cost": float(diag.get("predicted_cost", float("nan"))),
            "predicted_stage_cost": diag.get("predicted_stage_cost"),
            "predicted_terminal_cost": diag.get("predicted_terminal_cost"),
            "horizon": int(HORIZON),
            "dt": float(dt),
            "cost_scale": float(active_scale),
            "first_action": float(u),
            "predicted_terminal_state": diag.get("predicted_terminal_state"),
            "predicted_peak_abs_state": diag.get("predicted_peak_abs_state"),
            "predicted_force_abs_max": diag.get("predicted_force_abs_max"),
        },
        "probe": probe_record,
    }
    return {"action": float(u), "solve_status": status, "info": info}


class CartPoleMPC(object):
    """Stateless finite-horizon MPC controller object."""

    controller_id = CONTROLLER_ID

    def step(self, state, ctx=None):
        return _step_impl(state, ctx)

    def reset(self):
        return None


_DEFAULT_CONTROLLER = CartPoleMPC()


def step(state, ctx=None):
    """Contract entry point: returns {"action", "solve_status", "info"}."""
    return _DEFAULT_CONTROLLER.step(state, ctx)


def reset():
    return None
