import numpy as np

def build_constraints(N, dt, rate, force_limit, u_prev):
    # Force magnitude bounds: |U_i| <= force_limit
    I = np.eye(N)
    ones = np.ones(N)
    magnitude_rows = np.vstack([I, -I])
    magnitude_upper = np.concatenate([force_limit * ones, force_limit * ones])
    magnitude_lower = np.concatenate([N * [-np.inf], N * [-np.inf]])

    # Slew bounds between successive sampled commands, including entry from u_prev.
    # |U_0 - u_prev| <= rate*dt
    # |U_i - U_{i-1}| <= rate*dt for i=1..N-1
    D = np.zeros((N, N))
    D[0, 0] = 1.0
    for i in range(1, N):
        D[i, i] = 1.0
        D[i, i - 1] = -1.0
    rate_cmd = rate * dt
    slew_rows = np.vstack([D, -D])
    slew_upper = np.concatenate([
        np.array([rate_cmd + u_prev] + [rate_cmd] * (N - 1)),
        np.array([rate_cmd - u_prev] + [rate_cmd] * (N - 1)),
    ])
    slew_lower = np.concatenate([N * [-np.inf], N * [-np.inf]])

    C = np.vstack([magnitude_rows, slew_rows])
    lower = np.concatenate([magnitude_lower, slew_lower])
    upper = np.concatenate([magnitude_upper, slew_upper])
    return C, lower, upper
