import math

CONTROLLER_ID = "cart_pole_mpc_lin_terminal_v1"

CONTROLLER_META = {
    "kind": "finite_horizon_mpc",
    "objective": "quadratic tracking of x=0, theta=0 with input penalty and terminal cost",
    "constraints": ["|u| <= 10 N per step"],
    "limits": {"force_abs_max": 10.0},
    "horizon": 25,
    "cost": {
        "Q": [10.0, 1.0, 80.0, 3.0],
        "R": 0.05,
        "P_terminal_multiplier": 20.0,
    },
}

# Linearization about upright (theta=0, theta_dot=0, x_dot=0), equilibrium.
# Continuous A (4x4), B (4x1) for state (x, x_dot, theta, theta_dot), input u.
# Derived from the standard cart-pole: with m total = m_c + m_p.
_M_C = 1.0
_M_P = 0.1
_L = 0.5
_G = 9.81
_B = 0.02
_DT = 0.02
_N = 25
_F_MAX = 10.0

_M_TOT = _M_C + _M_P


def _lin_matrices():
    m_c, m_p, l, g, b, mt = _M_C, _M_P, _L, _G, _B, _M_TOT
    # Effective denominator for theta_ddot at theta=0: l*(4/3 - m_p/m_tot)
    denom = l * (4.0 / 3.0 - m_p / mt)
    # At upright, cos=1, sin=0, theta_dot=0.
    # temp = (u - b*x_dot)/mt
    # theta_ddot = (g*theta - temp)/denom  (linearized)
    # x_ddot = temp - m_p*l*theta_ddot/mt
    a11 = 0.0
    a12 = 1.0
    a13 = 0.0
    a14 = 0.0

    # x_dot equation: x_ddot = (u - b*x_dot)/mt - (m_p*l/mt)*theta_ddot
    # theta_ddot = (g*theta - (u - b*x_dot)/mt)/denom
    coef_u_xddot = (1.0 / mt) * (1.0 - (m_p * l) / mt / denom)
    coef_b_xddot = (b / mt) * (1.0 - (m_p * l) / mt / denom)
    coef_theta_xddot = (m_p * l / mt / denom) * g
    a21 = 0.0
    a22 = -coef_b_xddot
    a23 = coef_theta_xddot
    a24 = 0.0

    a31 = 0.0
    a32 = 0.0
    a33 = 0.0
    a34 = 1.0

    # theta_ddot equation (linearized): theta_ddot = (g*theta - (u - b*x_dot)/mt)/denom
    a41 = 0.0
    a42 = (b / mt) / denom
    a43 = g / denom
    a44 = 0.0

    A = [
        [a11, a12, a13, a14],
        [a21, a22, a23, a24],
        [a31, a32, a33, a34],
        [a41, a42, a43, a44],
    ]
    B = [
        [0.0],
        [coef_u_xddot],
        [0.0],
        [-1.0 / (mt * denom)],
    ]
    return A, B


def _mat_add(A, B):
    n = len(A)
    m = len(A[0])
    return [[A[i][j] + B[i][j] for j in range(m)] for i in range(n)]


def _mat_mul(A, B):
    n = len(A)
    m = len(B[0])
    k = len(B)
    return [[sum(A[i][p] * B[p][j] for p in range(k)) for j in range(m)] for i in range(n)]


def _mat_scale(A, s):
    return [[A[i][j] * s for j in range(len(A[0]))] for i in range(len(A))]


def _discretize(A, B, dt):
    # First-order Euler discretization (matches plant prediction convention).
    I = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    Ad = _mat_add(I, _mat_scale(A, dt))
    Bd = _mat_scale(B, dt)
    return Ad, Bd


_A_C, _B_C = _lin_matrices()
_AD, _BD = _discretize(_A_C, _B_C, _DT)


def _wrap_to_pi(a):
    while a >= math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _quad_cost(states, inputs, Q, R, P):
    # states: list of lists (each 4-vector), inputs: list of floats
    cost = 0.0
    for s in states[:-1]:
        for i in range(4):
            cost += Q[i] * s[i] * s[i]
    for u in inputs:
        cost += R * u * u
    sT = states[-1]
    for i in range(4):
        cost += P[i] * sT[i] * sT[i]
    return cost


def _linear_rollout(s0, us):
    s = list(s0)
    states = [list(s)]
    for u in us:
        ns = [0.0, 0.0, 0.0, 0.0]
        for i in range(4):
            ns[i] = _AD[i][0] * s[0] + _AD[i][1] * s[1] + _AD[i][2] * s[2] + _AD[i][3] * s[3] + _BD[i][0] * u
        states.append(ns)
        s = ns
    return states


def _solve_mpc(s0, Q, R, P, horizon, cost_scale=1.0):
    # Warm-start-free projected gradient / iterative single-step coordinate descent
    # on box-constrained input sequence. Deterministic, finite iterations.
    n = horizon
    us = [0.0] * n

    # Coarse initialization via proportional feedback on angle & angle rate (helps first step).
    k_theta = 20.0
    k_theta_dot = 4.0
    k_x = 1.0
    k_x_dot = 1.5
    u0 = -(k_x * s0[0] + k_x_dot * s0[1] + k_theta * s0[2] + k_theta_dot * s0[3])
    u0 = max(-_F_MAX, min(_F_MAX, u0))
    us[0] = u0

    best_cost = None
    best_us = list(us)

    # Iterative refinement: recompute rollout and do coordinate descent on each input.
    for _outer in range(8):
        states = _linear_rollout(s0, us)
        cost = _quad_cost(states, us, Q, R, P) * cost_scale
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_us = list(us)

        # Coordinate sweep
        for k in range(n):
            # Try a set of candidate values and pick best (grid + local refinement).
            cur = us[k]
            candidates = [cur]
            for delta in (-3.0, -1.0, -0.3, -0.1, 0.1, 0.3, 1.0, 3.0):
                v = cur + delta
                if -_F_MAX <= v <= _F_MAX:
                    candidates.append(v)
            # Also try bounds and heuristic feedback values for k==0..
            for v in (-_F_MAX, _F_MAX, 0.0):
                candidates.append(v)
            local_best = cur
            local_cost = None
            for v in candidates:
                trial = list(us)
                trial[k] = v
                st = _linear_rollout(s0, trial)
                c = _quad_cost(st, trial, Q, R, P) * cost_scale
                if local_cost is None or c < local_cost:
                    local_cost = c
                    local_best = v
            us[k] = local_best

    states = _linear_rollout(s0, us)
    final_cost = _quad_cost(states, us, Q, R, P) * cost_scale
    if best_cost is None or final_cost < best_cost:
        best_cost = final_cost
        best_us = list(us)

    return best_us, best_cost


def step(state, ctx):
    goal_x = float(ctx.get("goal_x", 0.0))
    goal_theta = float(ctx.get("goal_theta", 0.0))
    dt = float(ctx.get("dt", 0.02))
    fmax = float(ctx.get("limits", {}).get("force_abs_max", 10.0))

    s0 = [
        float(state[0]) - goal_x,
        float(state[1]),
        _wrap_to_pi(float(state[2]) - goal_theta),
        float(state[3]),
    ]

    Q = [10.0, 1.0, 80.0, 3.0]
    R = 0.05
    P = [200.0, 20.0, 1600.0, 60.0]

    probe = ctx.get("probe")
    cost_scale = 1.0
    if isinstance(probe, dict) and "cost_scale" in probe:
        try:
            cs = float(probe["cost_scale"])
            if cs > 0.0:
                cost_scale = cs
        except (TypeError, ValueError):
            cost_scale = 1.0

    horizon = _N
    us, pred_cost = _solve_mpc(s0, Q, R, P, horizon, cost_scale)

    # Reference (unscaled) predicted cost for reporting when probe is present.
    if cost_scale != 1.0:
        _, pred_cost_base = _solve_mpc(s0, Q, R, P, horizon, 1.0)
    else:
        pred_cost_base = pred_cost

    action = float(us[0])
    if action > fmax:
        action = fmax
    if action < -fmax:
        action = -fmax

    info = {
        "iterations": horizon * 8 + 1,
        "predicted_cost": float(pred_cost),
        "horizon": horizon,
        "us_head": [float(x) for x in us[:5]],
        "cost_scale": cost_scale,
    }
    if cost_scale != 1.0:
        info["sensitivity_probe"] = {
            "term": "total_quadratic_cost (Q,R,P all scaled by c)",
            "before": float(pred_cost_base),
            "after": float(pred_cost),
            "cost_scale": cost_scale,
            "action": action,
        }

    return {
        "action": action,
        "solve_status": "ok",
        "info": info,
    }