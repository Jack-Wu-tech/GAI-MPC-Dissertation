import numpy as np


def build_constraints(N, dt, rate, force_limit, u_prev):
    # Maximum change in commanded force over one control interval
    max_delta = rate * dt

    # Build difference matrix D such that (D @ U)_i = U_i - U_{i-1}
    # with U_{-1} = u_prev handled through the lower/upper bounds.
    D = np.zeros((N, N))
    for i in range(N):
        D[i, i] = 1.0
        if i > 0:
            D[i, i - 1] = -1.0
    delta_bounds = np.full(N, max_delta)

    # Row-wise magnitude constraints on U
    I = np.eye(N)

    C = np.vstack([I, D])
    lower = np.concatenate([
        np.full(N, -force_limit),
        np.full(N, -max_delta) + np.where(np.arange(N) == 0, u_prev, 0.0),
    ])
    upper = np.concatenate([
        np.full(N, force_limit),
        np.full(N, max_delta) + np.where(np.arange(N) == 0, u_prev, 0.0),
    ])

    return C, lower, upper
