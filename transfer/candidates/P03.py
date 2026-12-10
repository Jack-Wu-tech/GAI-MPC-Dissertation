import numpy as np

def build_constraints(N, dt, rate, force_limit, u_prev):
    # Maximum change in force allowed over one control interval
    max_delta = rate * dt

    # Build constraint matrix for:
    # 1. Force magnitude limits: -force_limit <= U[i] <= force_limit
    # 2. Slew limits between successive commands: |U[i] - U[i-1]| <= max_delta
    #    with U[-1] = u_prev for the first interval.
    
    C = []
    lower = []
    upper = []

    # Magnitude constraints
    for i in range(N):
        row = np.zeros(N)
        row[i] = 1.0
        C.append(row)
        lower.append(-force_limit)
        upper.append(force_limit)

    # Slew constraints
    for i in range(N):
        row = np.zeros(N)
        row[i] = 1.0
        if i == 0:
            # U[0] - u_prev
            C.append(row)
            lower.append(-max_delta + u_prev)
            upper.append(max_delta + u_prev)
        else:
            row[i - 1] = -1.0
            C.append(row)
            lower.append(-max_delta)
            upper.append(max_delta)

    C = np.array(C, dtype=float)
    lower = np.array(lower, dtype=float)
    upper = np.array(upper, dtype=float)

    return C, lower, upper
