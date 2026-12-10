CONTROLLER_ID = "cart_pole_mpc_linearized_v1"

CONTROLLER_META = {
    "kind": "finite_horizon_mpc",
    "objective": "stabilize cart-pole to x=0, theta=0 from small angle",
    "constraints": ["|u| <= 10 N", "finite horizon N=25", "explicit Euler prediction"],
    "limits": {"force_abs_max": 10.0},
    "horizon": 25,
    "cost": {
        "Q": [2.0, 0.5, 40.0, 2.0],
        "R": 0.02,
        "P": [10.0, 1.0, 60.0, 3.0],
        "form": "sum_k (x-xg)'Q(x-xg) + R u^2 + terminal P",
    },
}

import math

M_C = 1.0
M_P = 0.1
L = 0.5
G = 9.81
B = 0.02
DT = 0.02
N = 25
UMAX = 10.0

Q = (2.0, 0.5, 40.0, 2.0)
P = (10.0, 1.0, 60.0, 3.0)
R = 0.02


def _wrap_to_pi(a):
    while a >= math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _accel(state, force):
    x, x_dot, theta, theta_dot = state
    denom_m = M_C + M_P
    temp = (force + M_P * L * theta_dot * theta_dot * math.sin(theta) - B * x_dot) / denom_m
    denom_th = L * (4.0 / 3.0 - M_P * (math.cos(theta) ** 2) / denom_m)
    theta_ddot = (G * math.sin(theta) - math.cos(theta) * temp) / denom_th
    x_ddot = temp - M_P * L * theta_ddot * math.cos(theta) / denom_m
    return x_ddot, theta_ddot


def _predict(state, force):
    x, x_dot, theta, theta_dot = state
    x_ddot, theta_ddot = _accel(state, force)
    return (
        x + DT * x_dot,
        x_dot + DT * x_ddot,
        _wrap_to_pi(theta + DT * theta_dot),
        theta_dot + DT * theta_ddot,
    )


def _stage_cost(state, force, cost_scale):
    x, x_dot, theta, theta_dot = state
    c = (
        Q[0] * x * x
        + Q[1] * x_dot * x_dot
        + Q[2] * theta * theta
        + Q[3] * theta_dot * theta_dot
        + R * force * force
    )
    return cost_scale * c


def _terminal_cost(state, cost_scale):
    x, x_dot, theta, theta_dot = state
    c = (
        P[0] * x * x
        + P[1] * x_dot * x_dot
        + P[2] * theta * theta
        + P[3] * theta_dot * theta_dot
    )
    return cost_scale * c


def _rollout_cost(state, u0, cost_scale):
    total = 0.0
    s = state
    # apply u0 at first step, then zero (open-loop over zero tail) for the cost estimate
    s = _predict(s, u0)
    total += _stage_cost(state, u0, cost_scale)
    for _ in range(1, N):
        s = _predict(s, 0.0)
        total += _stage_cost(s, 0.0, cost_scale)
    total += _terminal_cost(s, cost_scale)
    return total


def _solve(state, cost_scale):
    # coarse grid + golden-section refinement over u0 for the simple scalar argmin
    best_u = 0.0
    best_c = _rollout_cost(state, best_u, cost_scale)
    iters = 0
    grid = [(-UMAX + 2.0 * UMAX * (i / 40.0)) for i in range(41)]
    for u in grid:
        iters += 1
        c = _rollout_cost(state, u, cost_scale)
        if c < best_c:
            best_c = c
            best_u = u
    lo = max(-UMAX, best_u - 2.0 * UMAX / 40.0)
    hi = min(UMAX, best_u + 2.0 * UMAX / 40.0)
    # golden section
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c1 = b - gr * (b - a)
    c2 = a + gr * (b - a)
    f1 = _rollout_cost(state, c1, cost_scale)
    f2 = _rollout_cost(state, c2, cost_scale)
    iters += 2
    for _ in range(30):
        if f1 < f2:
            b, c2, f2 = c2, c1, f1
            c1 = b - gr * (b - a)
            f1 = _rollout_cost(state, c1, cost_scale)
        else:
            a, c1, f1 = c1, c2, f2
            c2 = a + gr * (b - a)
            f2 = _rollout_cost(state, c2, cost_scale)
        iters += 1
    u_refined = 0.5 * (a + b)
    c_refined = _rollout_cost(state, u_refined, cost_scale)
    if c_refined < best_c:
        best_u, best_c = u_refined, c_refined
    best_u = max(-UMAX, min(UMAX, best_u))
    return best_u, best_c, iters


def _first_action(state, cost_scale=1.0):
    u, c, iters = _solve(state, cost_scale)
    return u, c, iters


def step(state, ctx):
    goal_x = float(ctx.get("goal_x", 0.0))
    goal_theta = float(ctx.get("goal_theta", 0.0))
    lim = float(ctx.get("limits", {}).get("force_abs_max", 10.0))
    umax = min(lim, UMAX) if lim > 0 else UMAX

    s = (float(state[0]) - goal_x, float(state[1]), _wrap_to_pi(float(state[2]) - goal_theta), float(state[3]))

    probe = ctx.get("probe") if isinstance(ctx, dict) else None
    cost_scale = 1.0
    if isinstance(probe, dict) and "cost_scale" in probe:
        try:
            cost_scale = float(probe["cost_scale"])
            if cost_scale <= 0.0:
                cost_scale = 1.0
        except Exception:
            cost_scale = 1.0

    u_nom, c_nom, iters_nom = _first_action(s, 1.0)

    if cost_scale != 1.0:
        u, c, iters = _first_action(s, cost_scale)
        info = {
            "iterations": int(iters),
            "predicted_cost": float(c),
            "sensitivity_probe": {
                "cost_term": "total_horizon_cost(scaled)",
                "cost_scale": cost_scale,
                "before_cost": float(c_nom),
                "after_cost": float(c),
                "before_action": float(u_nom),
                "after_action": float(u),
            },
        }
    else:
        info = {
            "iterations": int(iters_nom),
            "predicted_cost": float(c_nom),
        }

    u = max(-umax, min(umax, u_nom if cost_scale == 1.0 else u))
    if not math.isfinite(u):
        u = 0.0
        status = "fallback_zero"
    else:
        status = "ok"

    return {"action": float(u), "solve_status": status, "info": info}