import numpy as np

def build_constraints(N, dt, rate, force_limit, u_prev):
    max_change = rate * dt

    # Magnitude constraints: -force_limit <= U[i] <= force_limit
    C_mag = np.eye(N)
    lower_mag = np.full(N, -force_limit)
    upper_mag = np.full(N, force_limit)

    # Slew constraints between successive commands, including entry into first interval.
    # For i = 0: -max_change <= U[0] - u_prev <= max_change
    # For i >= 1: -max_change <= U[i] - U[i-1] <= max_change
    C_slew = np.zeros((N, N))
    lower_slew = np.empty(N)
    upper_slew = np.empty(N)

    C_slew[0, 0] = 1.0
    lower_slew[0] = u_prev - max_change
    upper_slew[0] = u_prev + max_change

    for i in range(1, N):
        C_slew[i, i] = 1.0
        C_slew[i, i - 1] = -1.0
        lower_slew[i] = -max_change
        upper_slew[i] = max_change

    C = np.vstack((C_mag, C_slew))
    lower = np.concatenate((lower_mag, lower_slew))
    upper = np.concatenate((upper_mag, upper_slew))

    return C, lower, upper
