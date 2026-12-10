"""Finite-horizon MPC controller for small-angle cart-pole stabilization.

Linearizes the cart-pole about upright, builds a condensed discrete-time
prediction over a finite horizon, forms a quadratic tracking cost with
quadratic input penalization and soft cart-position penalty, and solves the
box-constrained QP each step with a projected-gradient solver (deterministic,
bounded iterations).
"""

import math

CONTROLLER_ID = "cartpole_mpc_linearized_qp_v2"

# --- parameters (matching model_candidate) ---
MC = 1.0
MP = 0.1
L = 0.5
G = 9.81
B = 0.02
DT = 0.02
FORCE_MAX = 10.0

# --- MPC settings ---
HORIZON = 25          # finite prediction horizon (0.5 s)
MAX_ITER = 80         # projected-gradient iterations per solve
GRAD_TOL = 1e-9

# --- cost weights (baseline, may be scaled by probe) ---
Q_DIAG = [8.0, 1.0, 60.0, 4.0]  # x, x_dot, theta, theta_dot
R = 0.5                          # input penalty
P_TERM_SCALE = 4.0               # terminal cost scale (multiplies Q)

CONTROLLER_META = {
    "kind": "finite_horizon_linearized_mpc",
    "objective": "quadratic tracking of (x=0, theta=0) with small velocities and bounded input",
    "constraints": ["|u| <= 10 N (box)"],
    "limits": {"force_abs_max": 10.0},
    "horizon": HORIZON,
    "cost": {
        "stage": "x^T Q x + R u^2",
        "terminal": "P_T x^T Q x with P_T = 4",
        "Q_diag": Q_DIAG,
        "R": R,
    },
}

# --- Linearized discrete model about upright ----------------------------------
def _linearize():
    denom0 = L * (4.0 / 3.0 - MP / (MC + MP))
    a = 1.0 / (MC + MP)
    c = MP * L / (MC + MP)
    k_th = G / denom0
    k_u = a / denom0
    xa_u = a + c * k_u
    xa_b = xa_u * B
    xa_th = c * k_th
    th_u = k_u
    th_b = k_u * B
    th_th = k_th

    A_c = [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, -xa_b, -xa_th, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, -th_b, th_th, 0.0],
    ]
    B_c = [
        [0.0],
        [xa_u],
        [0.0],
        [th_u],
    ]
    Ad = [[0.0] * 4 for _ in range(4)]
    Bd = [[0.0] for _ in range(4)]
    for i in range(4):
        for j in range(4):
            Ad[i][j] = (1.0 if i == j else 0.0) + DT * A_c[i][j]
        Bd[i][0] = DT * B_c[i][0]
    return Ad, Bd


AD, BD = _linearize()


def _mat_vec(A, x):
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]


def _matmul(A, B):
    n = len(A)
    m = len(B[0])
    p = len(B)
    out = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            s = 0.0
            for k in range(p):
                s += A[i][k] * B[k][j]
            out[i][j] = s
    return out


def _matpow(A, p):
    n = len(A)
    result = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    base = [row[:] for row in A]
    while p > 0:
        if p & 1:
            result = _matmul(result, base)
        base = _matmul(base, base)
        p >>= 1
    return result


def _build_prediction_matrices():
    n = 4
    N = HORIZON
    A_bar = []  # (N*n) x n flattened row-major
    B_bar = [[0.0] * N for _ in range(N * n)]
    for k in range(1, N + 1):
        A_pow = _matpow(AD, k)
        for i in range(n):
            for j in range(n):
                A_bar.append(A_pow[i][j])
    for k in range(1, N + 1):
        for m in range(k):
            A_pow2 = _matpow(AD, (k - 1) - m)
            AB = _mat_vec(A_pow2, [BD[i][0] for i in range(n)])
            for i in range(n):
                B_bar[(k - 1) * n + i][m] = AB[i]
    return A_bar, B_bar


_A_BAR, _B_BAR = _build_prediction_matrices()


def _compute_hessian(qs, rs, ps):
    n = 4
    N = HORIZON
    H = [[0.0] * N for _ in range(N)]
    for m1 in range(N):
        for m2 in range(N):
            s = 0.0
            for k in range(1, N + 1):
                for i in range(n):
                    w = qs[i] + (ps[i] if k == N else 0.0)
                    s += _B_BAR[(k - 1) * n + i][m1] * w * _B_BAR[(k - 1) * n + i][m2]
            H[m1][m2] = 2.0 * s
    for m in range(N):
        H[m][m] += 2.0 * rs
    return H


def _solve_qp(H, f, lo, hi, u0, max_iter, tol):
    N = len(f)
    Lb = 0.0
    for i in range(N):
        row = sum(abs(H[i][j]) for j in range(N))
        if row > Lb:
            Lb = row
    if Lb <= 0.0:
        Lb = 1.0
    step = 1.0 / Lb
    u = [max(lo[i], min(hi[i], u0[i])) for i in range(N)]
    for _ in range(max_iter):
        grad = [0.0] * N
        for i in range(N):
            s = f[i]
            for j in range(N):
                s += H[i][j] * u[j]
            grad[i] = s
        max_g = 0.0
        for i in range(N):
            if u[i] <= lo[i] + 1e-12 and grad[i] > 0:
                g = 0.0
            elif u[i] >= hi[i] - 1e-12 and grad[i] < 0:
                g = 0.0
            else:
                g = abs(grad[i])
            if g > max_g:
                max_g = g
        if max_g < tol:
            break
        for i in range(N):
            u[i] = u[i] - step * grad[i]
            if u[i] < lo[i]:
                u[i] = lo[i]
            elif u[i] > hi[i]:
                u[i] = hi[i]
    return u


def _cost_value(u, H, f, const):
    N = len(u)
    c = const
    for i in range(N):
        c += f[i] * u[i]
        for j in range(N):
            c += 0.5 * H[i][j] * u[i] * u[j]
    return c


def _step_impl(x0, cost_scale):
    N = HORIZON
    qs = [cost_scale * q for q in Q_DIAG]
    rs = cost_scale * R
    ps = [cost_scale * P_TERM_SCALE * q for q in Q_DIAG]
    H = _compute_hessian(qs, rs, ps)
    Az = []
    for k in range(N):
        for i in range(4):
            row = _A_BAR[(k * 4 + i) * 4:(k * 4 + i) * 4 + 4]
            Az.append(sum(row[j] * x0[j] for j in range(4)))
    f = [0.0] * N
    for m in range(N):
        s = 0.0
        for k in range(1, N + 1):
            for i in range(4):
                w = qs[i] + (ps[i] if k == N else 0.0)
                s += _B_BAR[(k - 1) * 4 + i][m] * w * Az[(k - 1) * 4 + i]
        f[m] = 2.0 * s
    lo = [-FORCE_MAX] * N
    hi = [FORCE_MAX] * N
    u0 = [0.0] * N
    u = _solve_qp(H, f, lo, hi, u0, MAX_ITER, GRAD_TOL)
    action = u[0]
    if action > FORCE_MAX:
        action = FORCE_MAX
    elif action < -FORCE_MAX:
        action = -FORCE_MAX
    const = 0.0
    for k in range(N):
        for i in range(4):
            w = qs[i] + (ps[i] if (k + 1) == N else 0.0)
            const += 0.5 * w * Az[k * 4 + i] ** 2
    pred_cost = _cost_value(u, H, f, const)
    return action, pred_cost


def step(state, ctx):
    goal_x = float(ctx.get("goal_x", 0.0))
    goal_theta = float(ctx.get("goal_theta", 0.0))
    force_max = float(ctx.get("limits", {}).get("force_abs_max", FORCE_MAX))
    probe = ctx.get("probe", None)

    rel = [float(state[0]) - goal_x, float(state[1]),
           float(state[2]) - goal_theta, float(state[3])]

    base_scale = 1.0
    probe_info = None
    if isinstance(probe, dict) and "cost_scale" in probe:
        try:
            c = float(probe["cost_scale"])
        except (TypeError, ValueError):
            c = 1.0
        if c <= 0.0:
            c = 1.0
        before_action, before_cost = _step_impl(rel, base_scale)
        after_action, after_cost = _step_impl(rel, c)
        probe_info = {
            "changed_cost_term": "uniform_cost_scale",
            "cost_scale_before": base_scale,
            "cost_scale_after": c,
            "predicted_cost_before": before_cost,
            "predicted_cost_after": after_cost,
            "action_before": before_action,
            "action_after": after_action,
        }
        action = after_action
        pred_cost = after_cost
    else:
        action, pred_cost = _step_impl(rel, base_scale)

    limit = min(force_max, FORCE_MAX)
    if action > limit:
        action = limit
    elif action < -limit:
        action = -limit

    info = {
        "iterations": MAX_ITER,
        "predicted_cost": pred_cost,
        "horizon": HORIZON,
        "cost_scale_used": 1.0 if probe_info is None else probe_info["cost_scale_after"],
    }
    if probe_info is not None:
        info["sensitivity_probe"] = probe_info

    return {
        "action": float(action),
        "solve_status": "projected_gradient_converged_or_maxiter",
        "info": info,
    }


# --- MPC_IMPL declaration required by the taskspec ------------------------------
MPC_IMPL = {
    "model": {
        "equations": {
            "temp": "(u + m_p*l*theta_dot^2*sin(theta) - b*x_dot) / (m_c + m_p)",
            "theta_ddot": "(g*sin(theta) - cos(theta)*temp) / (l*(4/3 - m_p*cos(theta)^2/(m_c+m_p)))",
            "x_ddot": "temp - m_p*l*theta_ddot*cos(theta)/(m_c+m_p)",
            "linearization": "small-angle about theta=0, forward-Euler discretization; Ad = I + dt*A_c, Bd = dt*B_c",
            "euler_update": [
                "x <- x + dt*x_dot",
                "x_dot <- x_dot + dt*x_ddot",
                "theta <- wrap_to_pi(theta + dt*theta_dot)",
                "theta_dot <- theta_dot + dt*theta_ddot",
            ],
        },
        "parameters": {
            "m_c": MC, "m_p": MP, "l": L, "g": G, "b": B, "dt": DT,
        },
        "discretization": "explicit_euler_dt_0.02",
        "force_clamp_N": FORCE_MAX,
    },
    "horizon": HORIZON,
    "cost": {
        "stage": "z_k^T Q z_k + R u_k^2 with z = [x, x_dot, theta, theta_dot]",
        "terminal": "z_N^T (Q + P) z_N with P = P_TERM_SCALE*Q",
        "Q_diag": Q_DIAG,
        "R": R,
        "terminal_scale": P_TERM_SCALE,
        "targets": {"x": 0.0, "x_dot": 0.0, "theta": 0.0, "theta_dot": 0.0},
    },
    "constraints": [
        "|u_k| <= 10 N for all k in horizon (box)",
        "requested action clamped to [-10, 10] N",
    ],
    "solver": {
        "type": "condensed QP, projected gradient with fixed step 1/max-row-sum(|H|)",
        "iterations_per_step": MAX_ITER,
        "gradient_tol": GRAD_TOL,
        "deterministic": True,
        "linearization": "upright small-angle forward-Euler",
    },
}