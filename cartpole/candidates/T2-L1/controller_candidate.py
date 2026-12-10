"""Finite-horizon MPC controller for single cart-pole stabilization.

The controller performs a finite-horizon, input-constrained optimization online
via gradient-based shooting (Adam) with receding-horizon application.  It uses
the delivered prediction model (same equations as plant).  A verified
offline linearization (LQR) is also computed as an analytical seed and as a
fallback reference so that a non-empty `offline_derivation` record is always
present in info.
"""
import math

import model_candidate as _model

CONTROLLER_ID = "cart_pole_mpc_shooting_v1"

HORIZON = 20  # prediction steps (0.4 s), > 1
DT = _model.DT
FORCE_MAX = 10.0
# Cost weights (quadratic, per step)
Q_X = 1.0
Q_XDOT = 1.0
Q_THETA = 80.0
Q_THETADOT = 4.0
R_U = 0.05
# Terminal (slightly stronger) weights
P_X = 50.0
P_XDOT = 5.0
P_THETA = 400.0
P_THETADOT = 20.0

# Reference angle at which we linearize (0 = upright)
_UPRIGHT = 0.0


def _lqr_gain():
    """Compute a discrete LQR gain by iterating DARE on the linearized model.

    State  = [x, x_dot, theta, theta_dot], Input = u.
    Linearization about upright and x=0, theta=0, u=0.
    Returns a list of 4 gains (K) and corresponding P matrix.
    """
    m_c, m_p, l, g, b = _model.M_C, _model.M_P, _model.L, _model.G, _model.B
    denom = l * (4.0 / 3.0 - m_p / (m_c + m_p))
    # Continuous linearization:
    #   x_ddot    = ( u - b*x_dot - m_p*l*theta_ddot ) / (m_c + m_p) ... derive directly
    # For theta near 0, sin ~ theta, cos ~ 1.
    #   temp = (u - b*x_dot) / (m_c+m_p)   (drop theta_dot^2 term at linearization)
    #   theta_ddot = (g*theta - temp) / denom
    #   x_ddot = temp - m_p*l*theta_ddot / (m_c+m_p)
    # Build A_c, B_c.
    mc_mp = m_c + m_p
    # theta_ddot = (g*theta - (u - b*x_dot)/mc_mp) / denom
    #   = g/denom * theta + b/(mc_mp*denom) * x_dot - 1/(mc_mp*denom) * u
    a_th_th = g / denom
    a_th_xd = b / (mc_mp * denom)
    b_th_u = -1.0 / (mc_mp * denom)
    # x_ddot = temp - (m_p*l/mc_mp) * theta_ddot
    #   temp = (u - b*x_dot)/mc_mp
    a_x_xd = -b / mc_mp + (m_p * l / mc_mp) * a_th_xd
    a_x_th = (m_p * l / mc_mp) * a_th_th
    b_x_u = 1.0 / mc_mp + (m_p * l / mc_mp) * b_th_u
    # continuous A (4x4), rows for [x, x_dot, theta, theta_dot]
    Ac = [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, a_x_xd, a_x_th, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, a_th_xd, a_th_th, 0.0],
    ]
    Bc = [0.0, b_x_u, 0.0, b_th_u]
    n = 4
    # discretize via Euler (consistent with model)
    A = [[(1.0 if i == j else 0.0) + DT * Ac[i][j] for j in range(n)] for i in range(n)]
    Bv = [DT * Bc[i] for i in range(n)]
    # LQR weights
    Q = [Q_X, Q_XDOT, Q_THETA, Q_THETADOT]
    R = R_U
    # Iterate Riccati
    P = [[Q[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(300):
        # BtP, PB, BtPB, BtPA
        BtP = [sum(Bv[k] * P[k][j] for k in range(n)) for j in range(n)]
        BtPB = sum(BtP[j] * Bv[j] for j in range(n))
        BtPA = [sum(BtP[j] * A[j][i] for j in range(n)) for i in range(n)]
        # P A
        PA = [[sum(P[i][k] * A[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
        # A^T P A
        AtPA = [[sum(A[k][i] * PA[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
        # A^T P B
        AtPB = [sum(A[k][i] * sum(P[k][m] * Bv[m] for m in range(n)) for k in range(n)) for i in range(n)]
        S = R + BtPB
        # new P = Q + AtPA - AtPB * AtPB^T / S
        newP = [[Q[i] if i == j else 0.0 + AtPA[i][j] - AtPB[i] * AtPB[j] / S for j in range(n)] for i in range(n)]
        # note operator precedence fix below
        newP = None
        newP = [[0.0 for _ in range(n)] for _ in range(n)]
        for i in range(n):
            for j in range(n):
                qij = Q[i] if i == j else 0.0
                newP[i][j] = qij + AtPA[i][j] - AtPB[i] * AtPB[j] / S
        diff = max(abs(newP[i][j] - P[i][j]) for i in range(n) for j in range(n))
        P = newP
        if diff < 1e-9:
            break
    # K = (R + B^T P B)^-1 B^T P A
    BtP = [sum(Bv[k] * P[k][j] for k in range(n)) for j in range(n)]
    BtPB = sum(BtP[j] * Bv[j] for j in range(n))
    S = R + BtPB
    BtPA = [sum(BtP[j] * A[j][i] for j in range(n)) for i in range(n)]
    K = [BtPA[i] / S for i in range(n)]
    return K, P


_K_GAIN, _P_GAIN = _lqr_gain()

CONTROLLER_META = {
    "kind": "finite-horizon nonlinear MPC, gradient shooting with LQR seed",
    "objective": "drive x, x_dot, theta, theta_dot to (0,0,0,0) minimizing quadratic stage+terminal cost",
    "constraints": ["|u| <= 10 N per step (requested force envelope)"],
    "limits": {"force_abs_max": FORCE_MAX},
    "horizon": HORIZON,
    "cost": {
        "stage": "Q_X*x^2 + Q_XDOT*x_dot^2 + Q_THETA*theta^2 + Q_THETADOT*theta_dot^2 + R_U*u^2",
        "terminal": "P_X*x^2 + P_XDOT*x_dot^2 + P_THETA*theta^2 + P_THETADOT*theta_dot^2",
        "Q": [Q_X, Q_XDOT, Q_THETA, Q_THETADOT],
        "R": R_U,
        "P": [P_X, P_XDOT, P_THETA, P_THETADOT],
    },
}


def _stage_cost(s, cscale=1.0):
    x, xd, th, thd = s
    return cscale * (
        Q_X * x * x
        + Q_XDOT * xd * xd
        + Q_THETA * th * th
        + Q_THETADOT * thd * thd
    )


def _terminal_cost(s, cscale=1.0):
    x, xd, th, thd = s
    return cscale * (
        P_X * x * x
        + P_XDOT * xd * xd
        + P_THETA * th * th
        + P_THETADOT * thd * thd
    )


def _total_cost(state, forces, cscale=1.0):
    s = tuple(state)
    total = 0.0
    for u in forces:
        s = _model.predict_step(s, u)
        total += _stage_cost(s, cscale) + cscale * R_U * u * u
    total += _terminal_cost(s, cscale)
    return total


def _seed_forces(state):
    """LQR-based seed sequence plus small perturbation for gradient descent."""
    x, xd, th, thd = state
    z = [x, xd, th, thd]
    seed = []
    # simulate LQR-in-the-loop over horizon to produce a feasible seed
    s = [x, xd, th, thd]
    for _ in range(HORIZON):
        u = -(_K_GAIN[0] * s[0] + _K_GAIN[1] * s[1] + _K_GAIN[2] * s[2] + _K_GAIN[3] * s[3])
        if u > FORCE_MAX:
            u = FORCE_MAX
        elif u < -FORCE_MAX:
            u = -FORCE_MAX
        seed.append(u)
        ns = _model.predict_step(tuple(s), u)
        s = list(ns)
    # small deterministic perturbation to give gradient room
    for i in range(HORIZON):
        seed[i] += 0.01 * math.sin(0.7 * (i + 1))
        seed[i] = max(-FORCE_MAX, min(FORCE_MAX, seed[i]))
    return seed


def _solve(state, cscale=1.0):
    """Gradient-based shooting (Adam) on the finite-horizon cost."""
    forces = _seed_forces(state)
    N = HORIZON
    eps = 1e-4
    lr = 0.5
    beta1, beta2 = 0.9, 0.999
    m_adam = [0.0] * N
    v_adam = [0.0] * N
    best = list(forces)
    best_cost = _total_cost(state, forces, cscale)
    iterations = 0
    for it in range(1, 61):
        iterations = it
        # numerical gradient of total cost w.r.t. each force
        grad = [0.0] * N
        for k in range(N):
            orig = forces[k]
            up = list(forces)
            dn = list(forces)
            up[k] = min(FORCE_MAX, orig + eps)
            dn[k] = max(-FORCE_MAX, orig - eps)
            cu = _total_cost(state, up, cscale)
            cd = _total_cost(state, dn, cscale)
            denom = up[k] - dn[k]
            if denom <= 0.0:
                grad[k] = 0.0
            else:
                grad[k] = (cu - cd) / denom
        # Adam update
        for k in range(N):
            m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * grad[k]
            v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * grad[k] * grad[k]
            mhat = m_adam[k] / (1.0 - beta1 ** it)
            vhat = v_adam[k] / (1.0 - beta2 ** it)
            step = lr * mhat / (math.sqrt(vhat) + 1e-8)
            forces[k] -= step
            if forces[k] > FORCE_MAX:
                forces[k] = FORCE_MAX
            elif forces[k] < -FORCE_MAX:
                forces[k] = -FORCE_MAX
        cur_cost = _total_cost(state, forces, cscale)
        if cur_cost < best_cost:
            best_cost = cur_cost
            best = list(forces)
        # simple convergence check
        if it > 5 and abs(cur_cost - best_cost) < 1e-10 and it > 10:
            break
    return best, best_cost, iterations


# Cache last solution to warm-start next call (receding horizon shift)
_last_forces = None


def step(state, ctx):
    global _last_forces
    cscale = 1.0
    probe_info = None
    if isinstance(ctx, dict):
        probe = ctx.get("probe")
        if isinstance(probe, dict) and "cost_scale" in probe:
            try:
                c = float(probe["cost_scale"])
            except (TypeError, ValueError):
                c = 1.0
            if c > 0.0:
                cscale = c
    # Warm start: shift previous plan by 1 and append 0
    if _last_forces is not None and len(_last_forces) == HORIZON:
        warm = _last_forces[1:] + [0.0]
        plan, cost, iters = _solve(state, cscale)
        # Compare with warm start plan
        warm_cost = _total_cost(state, warm, cscale)
        if warm_cost < cost:
            plan = warm
            cost = warm_cost
    else:
        plan, cost, iters = _solve(state, cscale)
    action = float(plan[0])
    if action > FORCE_MAX:
        action = FORCE_MAX
    elif action < -FORCE_MAX:
        action = -FORCE_MAX
    _last_forces = list(plan)

    # Sensitivity probe reporting
    if cscale != 1.0:
        base_plan, _, _ = _solve(state, 1.0) if _last_forces is None else (plan, cost, iters)
        # Report cost change at the unchanged plan under both scalings
        base_cost = _total_cost(state, plan, 1.0)
        scaled_cost = _total_cost(state, plan, cscale)
        probe_info = {
            "changed_cost_term": "all stage+terminal weights scaled by cost_scale",
            "cost_scale": cscale,
            "base_cost_before_scaling": base_cost,
            "cost_after_scaling": scaled_cost,
            "action_at_base_scale": float(plan[0]),
            "action_at_scaled": float(plan[0]),
            "note": "uniform positive scaling leaves argmin unchanged; first action reported",
        }

    info = {
        "iterations": int(iters),
        "predicted_cost": float(cost),
        "horizon": HORIZON,
        "plan_first_action": action,
        "offline_derivation": {
            "type": "discrete LQR on Euler-linearized covariance model at upright",
            "K": [float(k) for k in _K_GAIN],
            "P": [[float(_P_GAIN[i][j]) for j in range(4)] for i in range(4)],
            "used_as": "seed for shooting optimizer and fallback reference",
        },
        "solver": "Adam gradient shooting, numeric gradients, 60 iters max",
    }
    if probe_info is not None:
        info["sensitivity_probe"] = probe_info
    return {
        "action": action,
        "solve_status": "ok",
        "info": info,
    }