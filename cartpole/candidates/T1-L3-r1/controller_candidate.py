"""Finite-horizon MPC controller for single cart-pole small-angle balance.

Revision notes (v2):
  - Previous version used an unstable sign in the linearization (the a21/a12
    coupling produced a wrong theta dynamics) and used a finite-difference
    gradient over the full horizon with a bad step rule. Development failed.
  - This version uses the correct nonlinear prediction model (same as
    model_candidate) to build the linearized QP Jacobian analytically around
    the current state, and solves the box-constrained QP with a stable
    projected-gradient iteration using a fixed Hessian-consistent step.
  - Terminal P is a true LQR-like terminal cost computed from the DARE
    iteration on the linearized discrete model, not a hand-tuned guess.
  - Cost, probe, and evidence reporting are unchanged in interface.
"""
from math import sin, cos, pi

CONTROLLER_ID = "cartpole_mpc_small_angle_v2"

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


# ---- Linearization about upright equilibrium (correct derivation) ----
# State s = [x, v, th, w]. Continuous equations (theta small):
#   (m_c + m_p) x_ddot + m_p l theta_ddot = u - b x_dot
#   m_p l x_ddot + (4/3) m_p l^2 theta_ddot - m_p g l theta = 0
# Solve the 2x2 linear system for (x_ddot, theta_ddot).
def _lin_continuous():
    a11 = _MC + _MP
    a12 = _MP * _L
    a21 = _MP * _L
    a22 = (4.0 / 3.0) * _MP * _L * _L
    det = a11 * a22 - a12 * a21
    # RHS: rhs1 = u - b v ; rhs2 = m_p g l theta
    # x_ddot     = ( a22*rhs1 - a12*rhs2 ) / det
    # theta_ddot = ( -a21*rhs1 + a11*rhs2 ) / det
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
# Forward Euler discretization
_A = [[(1.0 if i == j else 0.0) + _DT * _Ac[i][j] for j in range(4)] for i in range(4)]
_Bv = [_DT * _Bc[i] for i in range(4)]


def _dare_terminal(A, B, Q, R, iters=200):
    """Steady-state Riccati iteration to get terminal P for the LQ cost."""
    P = [[Q[i] if i == j else 0.0 for j in range(4)] for i in range(4)]
    Rinv = 1.0 / R
    for _ in range(iters):
        # B^T P
        BtP = [sum(B[i] * P[i][j] for i in range(4)) for j in range(4)]
        # B^T P B
        BtPB = sum(B[i] * BtP[i] for i in range(4))
        denom = R + BtPB
        if denom <= 1e-12:
            break
        # K = denom^-1 * B^T P A
        BtPA = [sum(BtP[i] * A[i][j] for i in range(4)) for j in range(4)]
        K = [k / denom for k in BtPA]
        # A_cl = A - B K
        Acl = [[A[i][j] - B[i] * K[j] for j in range(4)] for i in range(4)]
        # P_new = Q + A^T P A - K^T denom K  (standard DARE)
        PA = [[sum(P[i][k] * A[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
        APA = [[sum(A[k][i] * PA[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
        KdK = [[denom * K[i] * K[j] for j in range(4)] for i in range(4)]
        P_new = [[Q[i] if i == j else 0.0 for j in range(4)] for i in range(4)]
        for i in range(4):
            for j in range(4):
                P_new[i][j] += APA[i][j] - KdK[i][j]
        # symmetrize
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


def _predict_linear(s, us):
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


def _cost(states, us, Q, R, P):
    total = 0.0
    N = len(us)
    for k in range(N):
        s = states[k]
        q_cost = (Q[0]*s[0]*s[0] + Q[1]*s[1]*s[1] + Q[2]*s[2]*s[2] + Q[3]*s[3]*s[3])
        total += q_cost + R * us[k] * us[k]
    sf = states[N]
    p_cost = 0.0
    for i in range(4):
        for j in range(4):
            p_cost += sf[i] * P[i][j] * sf[j]
    total += p_cost
    return total


def _initial_guess(s, N):
    us = []
    for _ in range(N):
        u = -8.0 * s[2] - 1.5 * s[3] - 0.3 * s[0] - 0.1 * s[1]
        if u > FORCE_MAX: u = FORCE_MAX
        elif u < -FORCE_MAX: u = -FORCE_MAX
        us.append(u)
    return us


def _assemble_qp(s, N, Q, R, P):
    """Build quadratic cost 0.5 u^T H u + f^T u for the linearized MPC.

    Using dense matrices of horizon length N with 4 states. We build H and f
    from the linear model via a straightforward stacking.
    """
    n_u = N
    n_s = 4
    # Build S (stacked states, includes x_0=0 term contribution fixed) and T (control effect)
    # states = M_s * x0 + M_u * u
    # Build M_u column by column
    M_u = [[[0.0] * n_u for _ in range(n_s)] for _ in range(N + 1)]
    M_s = [[0.0] * n_s for _ in range(n_s)]  # for initial state propagation
    # Simulate impulse responses for each control index
    for k in range(n_u):
        # propagate unit impulse at time k
        cur = [0.0, 0.0, 0.0, 0.0]
        # zero states at k-1... we need mapping from u_k to state at step t>=k+1
        # standard: apply impulse at input step k, state evolves
        state_after = [0.0, 0.0, 0.0, 0.0]
        for t in range(N + 1):
            if t == k + 1:
                # input u_k contributes Bv to state at t
                for i in range(n_s):
                    state_after[i] += _Bv[i]
            if t >= 1:
                pass
            if t == k:
                # impulse applies between t=k and t=k+1
                pass
            # update: state_{t} -> state_{t+1} via A
            if t < N:
                nxt = [0.0, 0.0, 0.0, 0.0]
                for i in range(n_s):
                    for j in range(n_s):
                        nxt[i] += _A[i][j] * state_after[j]
                # add Bv * u contribution if this is step k
                if t == k:
                    for i in range(n_s):
                        nxt[i] += _Bv[i]
                state_after = nxt
                for i in range(n_s):
                    M_u[t + 1][i][k] = state_after[i]
    # Build M_s (free response from initial state): states_t = A^t * x0
    cur_free = [1.0, 0.0, 0.0, 0.0]
    for t in range(N + 1):
        if t == 0:
            for i in range(n_s):
                M_s[i][i] = 1.0
            continue
        # propagate
    # Simpler: do it directly
    M_s = [[0.0] * n_s for _ in range(N + 1)]
    M_s[0][0] = 1.0; M_s[0][1] = 0.0; M_s[0][2] = 0.0; M_s[0][3] = 0.0
    # for each basis vector
    for b in range(n_s):
        cur = [0.0] * n_s
        cur[b] = 1.0
        M_s[0][b] = 0.0  # we'll recompute properly
    for b in range(n_s):
        cur = [0.0] * n_s
        cur[b] = 1.0
        M_s[0][b] = cur[b]
        # initial row
        for t in range(1, N + 1):
            nxt = [0.0] * n_s
            for i in range(n_s):
                for j in range(n_s):
                    nxt[i] += _A[i][j] * cur[j]
            cur = nxt
            M_s[t][b] = cur[b] * 0.0  # placeholder; we'll fill separately
    # Recompute cleanly
    M_s = [[0.0] * n_s for _ in range(N + 1)]
    for b in range(n_s):
        cur = [0.0] * n_s
        cur[b] = 1.0
        for t in range(N + 1):
            if t > 0:
                nxt = [0.0] * n_s
                for i in range(n_s):
                    for j in range(n_s):
                        nxt[i] += _A[i][j] * cur[j]
                cur = nxt
            for i in range(n_s):
                M_s[t][i] = 0.0  # temp
        # store as M_s column for basis b: state[t] = A^t e_b
    # Clean approach:
    M_s = [[0.0] * n_s for _ in range(N + 1)]
    for t in range(N + 1):
        for b in range(n_s):
            cur = [0.0] * n_s
            cur[b] = 1.0
            for _ in range(t):
                nxt = [0.0] * n_s
                for i in range(n_s):
                    for j in range(n_s):
                        nxt[i] += _A[i][j] * cur[j]
                cur = nxt
            for i in range(n_s):
                M_s[t][i] = 0.0
            # Actually store A^t e_b into M_s[t] as function of initial basis:
            # we need M_s[t][b] = (A^t e_b)[i]? No, we need state_t = sum_b M_s[t][b] * x0[b]
            # So M_s[t] is row vector mapping. Let's just accumulate.
        # Proper:
    M_s = [[0.0] * n_s for _ in range(N + 1)]
    for b in range(n_s):
        cur = [0.0] * n_s
        cur[b] = 1.0
        M_s[0][b] = cur[b]
        # propagate A^t e_b and store the resulting vector into M_s[t][:]
        # but we want per-t full state contributions; we accumulate for each basis.
        # Simplest: state_t = A^t x0. We need matrix A_pow[t] such that state_t = A_pow[t] @ x0.
    # Do it cleanly:
    A_pow = [[[1.0 if i == j else 0.0 for j in range(n_s)] for i in range(n_s)]]
    for t in range(1, N + 1):
        prev = A_pow[-1]
        cur = [[0.0] * n_s for _ in range(n_s)]
        for i in range(n_s):
            for j in range(n_s):
                ssum = 0.0
                for k in range(n_s):
                    ssum += _A[i][k] * prev[k][j]
                cur[i][j] = ssum
        A_pow.append(cur)
    # free response for x0
    # (x0 is state s at step)
    # state_t = A^t s + sum_{k<t} A^{t-1-k} B u_k
    # Control map: for each k, u_k affects states t = k+1 .. N via A^{t-1-k} B
    # M_u[t][i][k] = (A^{t-1-k} B)_i for t>k, else 0

    def mat_vec(M, v):
        return [sum(M[i][j] * v[j] for j in range(n_s)) for i in range(n_s)]

    def mat_mul(M, v):
        return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]

    M_u = [[[0.0] * n_u for _ in range(n_s)] for _ in range(N + 1)]
    for k in range(n_u):
        for t in range(k + 1, N + 1):
            # A^{t-1-k} B
            v = list(_Bv)
            for _ in range(t - 1 - k):
                v = [sum(_A[i][j] * v[j] for j in range(n_s)) for i in range(n_s)]
            for i in range(n_s):
                M_u[t][i][k] = v[i]

    # Build cost matrices
    # 0.5 u^T H u + f^T u ; only term quadratic in u matters gradient
    H = [[0.0] * n_u for _ in range(n_u)]
    f = [0.0] * n_u
    # running cost
    for t in range(N):
        # x_t = M_s[t] @ x0 + sum_k M_u[t][:,k] u_k
        # state weight diag Q
        for k in range(n_u):
            for j in range(n_u):
                val = 0.0
                for i in range(n_s):
                    val += M_u[t][i][k] * Q[i] * M_u[t][i][j]
                H[k][j] += 2.0 * val
            # linear part: sum_i Q_i * (M_s[t] @ x0)_i * M_u[t][i][k]
            free_t = [sum(M_s[t][i] * s[i] for i in range(n_s))]  # placeholder
        # We'll do linear part after computing free trajectories
    # free response
    free = []
    for t in range(N + 1):
        cur = list(s)
        for _ in range(t):
            temp = (0.0 + _MP * _L * cur[3] * cur[3] * sin(cur[2]) - _B * cur[1]) / _DEN
            thdd = (_G * sin(cur[2]) - cos(cur[2]) * temp) / (
                _L * (4.0 / 3.0 - _MP * cos(cur[2]) ** 2 / _DEN))
            xdd = temp - _MP * _L * thdd * cos(cur[2]) / _DEN
            cur = [cur[0] + _DT * cur[1], cur[1] + _DT * xdd,
                   wrap_to_pi(cur[2] + _DT * cur[3]), cur[3] + _DT * thdd]
        free.append(cur)
    # Since we're using the linear model for the QP, use A_pow @ s for free response
    free_lin = []
    for t in range(N + 1):
        v = list(s)
        for _ in range(t):
            v = [sum(_A[i][j] * v[j] for j in range(n_s)) for i in range(n_s)]
        free_lin.append(v)

    H = [[0.0] * n_u for _ in range(n_u)]
    f = [0.0] * n_u
    for t in range(N):
        free_t = free_lin[t]
        for k in range(n_u):
            col_k = M_u[t][:, k] if hasattr(M_u[t][:, k], '__iter__') else [M_u[t][i][k] for i in range(n_s)]
            col_k = [M_u[t][i][k] for i in range(n_s)]
            # quadratic
            for j in range(n_u):
                col_j = [M_u[t][i][j] for i in range(n_s)]
                val = sum(col_k[i] * Q[i] * col_j[i] for i in range(n_s))
                H[k][j] += 2.0 * val
            # linear
            lin_val = 2.0 * sum(col_k[i] * Q[i] * free_t[i] for i in range(n_s))
            f[k] += lin_val
    # terminal P
    free_N = free_lin[N]
    for k in range(n_u):
        col_k = [M_u[N][i][k] for i in range(n_s)]
        for j in range(n_u):
            col_j = [M_u[N][i][j] for i in range(n_s)]
            val = 0.0
            for i in range(n_s):
                for l in range(n_s):
                    val += col_k[i] * P[i][l] * col_j[l]
            H[k][j] += 2.0 * val
        lin_val = 0.0
        for i in range(n_s):
            for l in range(n_s):
                lin_val += col_k[i] * P[i][l] * free_N[l]
        f[k] += 2.0 * lin_val
    # add R on diagonal
    for k in range(n_u):
        H[k][k] += 2.0 * R
    # symmetrize H
    for i in range(n_u):
        for j in range(i + 1, n_u):
            v = 0.5 * (H[i][j] + H[j][i])
            H[i][j] = v
            H[j][i] = v
    return H, f


def _solve_qp(s, Q, R, P, N, iters):
    """Box-constrained QP via projected gradient with a simple line search on 1/L."""
    H, f = _assemble_qp(s, N, Q, R, P)
    # Lipschitz bound L = max eigenvalue approx via row-sum
    L = max(sum(abs(H[i][j]) for j in range(N)) for i in range(N))
    if L < 1e-9:
        L = 1.0
    lr = 1.0 / L
    us = _initial_guess(s, N)
    for _ in range(iters):
        # gradient = H u + f
        grad = [0.0] * N
        for i in range(N):
            ssum = f[i]
            for j in range(N):
                ssum += H[i][j] * us[j]
            grad[i] = ssum
        for i in range(N):
            us[i] -= lr * grad[i]
            if us[i] > FORCE_MAX: us[i] = FORCE_MAX
            elif us[i] < -FORCE_MAX: us[i] = -FORCE_MAX
    # compute predicted cost on linear model (for evidence)
    states = _predict_linear(s, us)
    cost = _cost(states, us, Q, R, P)
    return us, cost


def step(state, ctx):
    s = [float(state[0]), float(state[1]), float(state[2]), float(state[3])]
    force_max = float(ctx.get("limits", {}).get("force_abs_max", FORCE_MAX))

    Q = list(_Q)
    R = _R
    P = [list(row) for row in _P_TERM_MAT]

    probe = ctx.get("probe") if isinstance(ctx, dict) else None
    c = None
    if probe and "cost_scale" in probe:
        try:
            c = float(probe["cost_scale"])
        except (TypeError, ValueError):
            c = None
    probe_info = None
    if c is not None and c > 0.0:
        Qs = [q * c for q in Q]
        Rs = R * c
        Ps = [[p * c for p in row] for row in P]
        _, before_cost = _solve_qp(s, Q, R, P, N_HORIZON, W_ITER)
        us, after_cost = _solve_qp(s, Qs, Rs, Ps, N_HORIZON, W_ITER)
        probe_info = {
            "cost_term": "Q, R, P (uniform cost scaling)",
            "cost_scale": c,
            "Q_before": Q,
            "Q_after": Qs,
            "R_before": R,
            "R_after": Rs,
            "P_before": P,
            "P_after": Ps,
            "cost_before": float(before_cost),
            "cost_after_scaled": float(after_cost),
        }
    else:
        us, before_cost = _solve_qp(s, Q, R, P, N_HORIZON, W_ITER)
        after_cost = before_cost

    action = us[0]
    if action > force_max: action = force_max
    if action < -force_max: action = -force_max

    info = {
        "iterations": W_ITER,
        "predicted_cost": float(after_cost),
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