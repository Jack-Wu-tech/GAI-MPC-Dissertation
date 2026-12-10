import numpy as np

def build_constraints(N, dt, rate, force_limit, u_prev):
    # Force magnitude constraints: -force_limit <= U[i] <= force_limit
    # Slew constraints: |U[i] - U[i-1]| <= rate * dt, with U[-1] = u_prev
    slew_limit = rate * dt
    I = np.eye(N)
    D = np.zeros((N, N))
    for i in range(N):
        D[i, i] = 1.0
        if i > 0:
            D[i, i - 1] = -1.0
    # D @ U gives [U[0], U[1]-U[0], ..., U[N-1]-U[N-2]]
    # First entry must satisfy |U[0] - u_prev| <= slew_limit
    # Lower bounds for D @ U: first is u_prev - slew_limit, rest -slew_limit
    lower_D = np.full(N, -slew_limit)
    lower_D[0] = u_prev - slew_limit
    upper_D = np.full(N, slew_limit)
    upper_D[0] = u_prev + slew_limit

    C = np.vstack([I, D])
    lower = np.concatenate([np.full(N, -force_limit), lower_D])
    upper = np.concatenate([np.full(N, force_limit), upper_D])
    return C, lower, upper
