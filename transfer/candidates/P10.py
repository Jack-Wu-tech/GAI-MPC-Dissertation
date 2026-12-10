import numpy as np

def build_constraints(N, dt, rate, force_limit, u_prev):
    # Force magnitude limits: -force_limit <= U <= force_limit
    I = np.eye(N)
    A_force = np.vstack([I, -I])
    b_force = np.concatenate([np.full(N, force_limit), np.full(N, force_limit)])

    # Slew limits between successive commands, including entry into first interval
    # rate is in N/s, dt in s, so max change per interval is rate*dt
    max_delta = rate * dt
    # Differences: U[0]-u_prev, U[1]-U[0], ..., U[N-1]-U[N-2]
    D = np.zeros((N, N))
    D[0, 0] = 1.0
    for i in range(1, N):
        D[i, i] = 1.0
        D[i, i - 1] = -1.0

    b_slew = np.empty(N)
    b_slew[0] = max_delta + u_prev
    b_slew[1:] = max_delta

    A_slew = np.vstack([D, -D])
    b_slew_full = np.concatenate([b_slew, b_slew])

    C = np.vstack([A_force, A_slew])
    upper = np.concatenate([b_force, b_slew_full])
    lower = -upper

    return C, lower, upper
