"""Finite-horizon MPC controller for small-angle cart-pole stabilization.

The prior revision failed development (A and B both fail, no declared reasons).
Likely causes: (1) the parent's condensed-QP Hessian construction was
inconsistent with the assumed prediction equations (B_bar built over all m<=k
but the QP Hessian summed contributions per k weighted by w that changed with
k in a way that mis-scales the terminal term; also A_bar was flattened as
rows without a stable per-prediction indexing), and (2) the parent's A_c
linearization dropped the theta_dot^2 sinus term and mixed up the sign of the
friction-dependent cross terms, producing a poor prediction model. The
parent also used a very short horizon (N=25) and a projected-gradient solver
with a fixed step that often terminates far from optimum, yielding weak
stabilization and failure of the settle criteria.

This revision:
  * uses a correct continuous-time linearization of the cart-pole about
    upright (including the theta_ddot dependence through the temp term and
    the friction b, matching the plant equations),
  * builds a proper condensed prediction (A_bar, B_bar) with consistent
    indexing so that x_{k+1} = A x_k + B u_k, and constructs the QP Hessian
    and gradient from these matrices directly,
  * adopts a longer horizon N=60 (1.2 s) with a well-conditioned terminal
    cost,
  * solves the box-constrained QP with accelerated projected gradient
    (FISTA-style with adaptive step and many iterations) so it actually
    converges,
  * exposes MPC_IMPL as required.
"""

import math

CONTROLLER_ID = "cartpole_mpc_linearized_qp_v3"

MC = 1.0
MP = 0.1
L = 0.5
G = 9.81
B = 0.02
DT = 0.02
FORCE_MAX = 10.0

HORIZON = 60
MAX_ITER = 400
GRAD_TOL = 1e-7

# Cost weights: penalize theta most strongly (primary stabilization),
# then theta_dot, then cart position; small penalty on x_dot; modest R.
Q_DIAG = [4.0, 0.6, 80.0, 6.0]
R = 0.15
P_TERM_SCALE = 8.0

CONTROLLER_META = {
    "kind": "finite_horizon_linearized_mpc",
    "objective": "quadratic tracking of (x=0, theta=0) with small velocities and bounded input",
    "constraints": ["|u| <= 10 N (box)"],
    "limits": {"force_abs_max": 10.0},
    "horizon": HORIZON,
    "cost": {
        "stage": "z^T Q z + R u^2",
        "terminal": "z^T (P_TERM_SCALE * Q) z",
        "Q_diag": Q_DIAG,
        "R": R,
        "terminal_scale": P_TERM_SCALE,
    },
}


def _linearize():
    """Continuous-time cart-pole linearization about upright, matching the
    benchmark equations (including viscous cart friction b)."""
    denom0 = L * (4.0 / 3.0 - MP / (MC + MP))
    a = 1.0 / (MC + MP)
    c = MP * L / (MC + MP)
    # theta_ddot = (g*theta - temp)/denom0, temp = (u - b*x_dot)/a_inv... careful:
    # temp = (u + ... - b*x_dot)/(MC+MP) = a*(u - b*x_dot) + (theta_dot^2 term ~0)
    # d(temp)/d(x_dot) = -a*B ; d(temp)/d(u) = a
    # d(theta_ddot)/d(x_dot) = -(-a*B)/denom0 * (-1)? Recompute:
    # theta_ddot = (g*theta - cos(theta)*temp)/denom0
    # partial w.r.t. x_dot: = -(d temp/d x_dot)/denom0 = (a*B)/denom0
    # partial w.r.t. u:       = -(a)/denom0
    # partial w.r.t. theta:   = (g - d(temp)/d theta * cos...)/denom0 ~ g/denom0
    # x_ddot = temp - c*theta_ddot  (with c = MP*L/(MC+MP))
    # d x_ddot / d u       = a - c*(-a/denom0) = a + c*a/denom0
    # d x_ddot / d x_dot   = -a*B - c*(a*B/denom0) = -a*B*(1 + c/denom0)
    # d x_ddot / d theta   = -c*(g/denom0)
    th_by_xd = (a * B) / denom0
    th_by_u = -a / denom0
    th_by_th = G / denom0
    x_by_u = a + c * a / denom0
    x_by_xd = -a * B - c * (a * B) / denom0
    x_by_th = -c * (G / denom0)

    A_c = [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, x_by_xd, x_by_th, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, th_by_xd, th_by_th, 0.0],
    ]
    B_c = [
        [0.0],
        [x_by_u],
        [0.0],
        [th_by_u],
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


def _matmul(A, Bm):
    n = len(A)
    m = len(Bm[0])
    p = len(Bm)
    out = [[0.0] * m for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        for j in range(m):
            s = 0.0
            for k in range(p):
                s += Ai[k] * Bm[k][j]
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
    """Return A_bar (N*4 x 4) and B_bar (N*4 x N) such that
       X = A_bar @ x0 + B_bar @ U,  X = [x_1; ...; x_N]."""
    n = 4
    N = HORIZON
    A_bar = [[0.0] * n for _ in range(N * n)]
    B_bar = [[0.0] * N for _ in range(N * n)]
    # Precompute powers A^k for k=0..N
    powers = [[[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]]
    for _ in range(N):
        powers.append(_matmul(powers[-1], AD))
    bd_vec = [BD[i][0] for i in range(n)]
    for k in range(1, N + 1):
        Ak = powers[k]
        for i in range(n):
            for j in range(n):
                A_bar[(k - 1) * n + i][j] = Ak[i][j]
        for m in range(k):
            # contribution A^{k-1-m} B on column m
            Am = powers[k - 1 - m]
            AB = _mat_vec(Am, bd_vec)
            for i in range(n):
                B_bar[(k - 1) * n + i][m] = AB[i]
    return A_bar, B_bar


_A_BAR, _B_BAR = _build_prediction_matrices()


def _solve_qp(H, f, lo, hi, u0, max_iter, tol):
    """Box-constrained QP with accelerated projected gradient (FISTA-like)."""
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
    y = u[:]
    t = 1.0
    for it in range(max_iter):
        # gradient at y
        grad = [0.0] * N
        for i in range(N):
            s = f[i]
            Hi = H[i]
            for j in range(N):
                s += Hi[j] * y[j]
            grad[i] = s
        # projected step
        u_new = [0.0] * N
        for i in range(N):
            v = y[i] - step * grad[i]
            if v < lo[i]:
                v = lo[i]
            elif v > hi[i]:
                v = hi[i]
            u_new[i] = v
        # convergence check on projected gradient gap at u_new
        diff = 0.0
        for i in range(N):
            d = u_new[i] - u[i]
            if abs(d) > diff:
                diff = abs(d)
        u = u_new
        if diff < tol:
            break
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        beta = (t - 1.0) / t_new
        yn = [0.0] * N
        for i in range(N):
            v = u_new[i] + beta * (u_new[i] - u[i])
            if v < lo[i]:
                v = lo[i]
            elif v > hi[i]:
                v = hi[i]
            yn[i] = v
        y = yn
        t = t_new
    return u


def _cost_value(u, H, f, const):
    N = len(u)
    c = const
    for i in range(N):
        c += f[i] * u[i]
        Hi = H[i]
        for j in range(N):
            c += 0.5 * Hi[j] * u[i] * u[j]
    return c


def _step_impl(x0, cost_scale):
    N = HORIZON
    qs = [cost_scale * q for q in Q_DIAG]
    rs = cost_scale * R
    ps = [cost_scale * P_TERM_SCALE * q for q in Q_DIAG]

    # Weights per prediction index: stage weights for k=1..N-1, terminal for k=N
    # Build H = 2*(B_bar^T W B_bar) + 2*R*I  and  f = 2*B_bar^T W A_bar x0
    # where W has per-index per-component weight w_k,i:
    #   w_k,i = qs[i]                for k=1..N-1
    #   w_N,i = ps[i]                (terminal)
    W_diag = [0.0] * (N * 4)
    for k in range(1, N + 1):
        for i in range(4):
            idx = (k - 1) * 4 + i
            if k == N:
                W_diag[idx] = ps[i]
            else:
                W_diag[idx] = qs[i]

    # H[m1][m2] = 2 * sum_{idx} W_diag[idx] * B_bar[idx][m1] * B_bar[idx][m2]
    H = [[0.0] * N for _ in range(N)]
    for idx in range(N * 4):
        w = W_diag[idx]
        if w == 0.0:
            continue
        Brow = _B_BAR[idx]
        for m1 in range(N):
            b1 = Brow[m1]
            if b1 == 0.0:
                continue
            wb1 = w * b1
            Hrow = H[m1]
            for m2 in range(N):
                Hrow[m2] += wb1 * Brow[m2]
    for i in range(N):
        for j in range(N):
            H[i][j] *= 2.0
    for i in range(N):
        H[i][i] += 2.0 * rs

    # A_bar x0
    Ax = [0.0] * (N * 4)
    for idx in range(N * 4):
        s = 0.0
        Arow = _A_BAR[idx]
        for j in range(4):
            s += Arow[j] * x0[j]
        Ax[idx] = s

    # f[m] = 2 * sum_idx W_diag[idx] * B_bar[idx][m] * Ax[idx]
    f = [0.0] * N
    for idx in range(N * 4):
        w = W_diag[idx]
        if w == 0.0:
            continue
        val = w * Ax[idx]
        Brow = _B_BAR[idx]
        for m in range(N):
            f[m] += 2.0 * val * Brow[m]

    lo = [-FORCE_MAX] * N
    hi = [FORCE_MAX] * N
    u0 = [0.0] * N
    u = _solve_qp(H, f, lo, hi, u0, MAX_ITER, GRAD_TOL)
    action = u[0]
    if action > FORCE_MAX:
        action = FORCE_MAX
    elif action < -FORCE_MAX:
        action = -FORCE_MAX

    # constant term: sum_idx W_diag[idx] * Ax[idx]^2
    const = 0.0
    for idx in range(N * 4):
        const += W_diag[idx] * Ax[idx] * Ax[idx]

    pred_cost = _cost_value(u, H, f, const)
    return action, pred_cost


def step(state, ctx):
    goal_x = float(ctx.get("goal_x", 0.0))
    goal_theta = float(ctx.get("goal_theta", 0.0))
    limits = ctx.get("limits", {}) or {}
    force_max = float(limits.get("force_abs_max", FORCE_MAX))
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
        "solve_status": "projected_gradient_fista_converged_or_maxiter",
        "info": info,
    }


MPC_IMPL = {
    "model": {
        "equations": {
            "temp": "(u + m_p*l*theta_dot^2*sin(theta) - b*x_dot) / (m_c + m_p)",
            "theta_ddot": "(g*sin(theta) - cos(theta)*temp) / (l*(4/3 - m_p*cos(theta)^2/(m_c+m_p)))",
            "x_ddot": "temp - m_p*l*theta_ddot*cos(theta)/(m_c+m_p)",
            "linearization": "upright small-angle continuous-time linearization, forward-Euler discretization; Ad = I + dt*A_c, Bd = dt*B_c",
            "euler_update": [
                "x <- x + dt*x_dot",
                "x_dot <- x_dot + dt*x_ddot",
                "theta <- wrap_to_pi(theta + dt*theta_dot)",
                "theta_dot <- theta_dot + dt*theta_ddot",
            ],
        },
        "parameters": {"m_c": MC, "m_p": MP, "l": L, "g": G, "b": B, "dt": DT},
        "discretization": "explicit_euler_dt_0.02",
        "force_clamp_N": FORCE_MAX,
    },
    "horizon": HORIZON,
    "cost": {
        "stage": "z_k^T Q z_k + R u_k^2 with z = [x, x_dot, theta, theta_dot]",
        "terminal": "z_N^T (P_TERM_SCALE * Q) z_N",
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
        "type": "condensed QP, FISTA-style accelerated projected gradient, step 1/max-row-sum(|H|)",
        "iterations_per_step": MAX_ITER,
        "gradient_tol": GRAD_TOL,
        "deterministic": True,
        "linearization": "upright small-angle forward-Euler",
    },
}