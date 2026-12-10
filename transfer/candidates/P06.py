import numpy as np

def build_constraints(N, dt, rate, force_limit, u_prev):
    max_delta = rate * dt
    rows = []
    lower = []
    upper = []

    # Magnitude constraints: -force_limit <= u_i <= force_limit
    for i in range(N):
        row = np.zeros(N)
        row[i] = 1.0
        rows.append(row)
        lower.append(-force_limit)
        upper.append(force_limit)

    # Slew constraints:
    # u_0 - u_prev <= max_delta  and  u_prev - u_0 <= max_delta
    row = np.zeros(N)
    row[0] = 1.0
    rows.append(row)
    lower.append(-np.inf)
    upper.append(u_prev + max_delta)

    row = np.zeros(N)
    row[0] = -1.0
    rows.append(row)
    lower.append(-np.inf)
    upper.append(max_delta - u_prev)

    # For i >= 1: u_i - u_{i-1} <= max_delta and u_{i-1} - u_i <= max_delta
    for i in range(1, N):
        row = np.zeros(N)
        row[i] = 1.0
        row[i - 1] = -1.0
        rows.append(row)
        lower.append(-np.inf)
        upper.append(max_delta)

        row = np.zeros(N)
        row[i] = -1.0
        row[i - 1] = 1.0
        rows.append(row)
        lower.append(-np.inf)
        upper.append(max_delta)

    C = np.array(rows)
    lower = np.array(lower, dtype=float)
    upper = np.array(upper, dtype=float)
    return C, lower, upper
