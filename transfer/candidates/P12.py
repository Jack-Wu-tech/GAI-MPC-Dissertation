import numpy as np

def build_constraints(N, dt, rate, force_limit, u_prev):
    max_delta = rate * dt
    rows = []
    lower = []
    upper = []

    # Magnitude limits: -force_limit <= u_i <= force_limit
    for i in range(N):
        row = np.zeros(N)
        row[i] = 1.0
        rows.append(row)
        lower.append(-force_limit)
        upper.append(force_limit)

    # Slew limits between successive commands, including entry into first interval:
    # -max_delta <= u_0 - u_prev <= max_delta
    row = np.zeros(N)
    row[0] = 1.0
    rows.append(row)
    lower.append(u_prev - max_delta)
    upper.append(u_prev + max_delta)

    # -max_delta <= u_i - u_{i-1} <= max_delta for i = 1..N-1
    for i in range(1, N):
        row = np.zeros(N)
        row[i] = 1.0
        row[i - 1] = -1.0
        rows.append(row)
        lower.append(-max_delta)
        upper.append(max_delta)

    C = np.array(rows)
    return C, np.array(lower), np.array(upper)
