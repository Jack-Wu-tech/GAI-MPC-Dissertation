import numpy as np

def build_constraints(N, dt, rate, force_limit, u_prev):
    # Magnitude limits: -force_limit <= U[i] <= force_limit
    I = np.eye(N)
    # Slew limits: |U[i] - U[i-1]| <= rate*dt, with U[-1] defined as u_prev
    # Build D such that D @ U gives successive differences including entry.
    D = np.zeros((N, N))
    D[0, 0] = 1.0
    for i in range(1, N):
        D[i, i] = 1.0
        D[i, i - 1] = -1.0
    delta_max = rate * dt

    C = np.vstack([I, -I, D, -D])
    lower = np.concatenate([
        -force_limit * np.ones(N),
        -force_limit * np.ones(N),
        -delta_max * np.ones(N) + np.concatenate([[u_prev], np.zeros(N - 1)]),
        -delta_max * np.ones(N) - np.concatenate([[u_prev], np.zeros(N - 1)]),
    ])
    upper = np.concatenate([
        force_limit * np.ones(N),
        force_limit * np.ones(N),
        delta_max * np.ones(N) + np.concatenate([[u_prev], np.zeros(N - 1)]),
        delta_max * np.ones(N) - np.concatenate([[u_prev], np.zeros(N - 1)]),
    ])
    return C, lower, upper
