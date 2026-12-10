import numpy as np

def build_constraints(N, dt, rate, force_limit, u_prev):
    # U = [u_0, ..., u_{N-1}]
    # Force limits: |u_i| <= force_limit
    # Slew limits: |u_0 - u_prev| <= rate*dt, |u_i - u_{i-1}| <= rate*dt
    
    max_delta = rate * dt
    
    C = []
    lower = []
    upper = []
    
    # Force magnitude constraints
    for i in range(N):
        row = np.zeros(N)
        row[i] = 1.0
        C.append(row)
        lower.append(-force_limit)
        upper.append(force_limit)
    
    # Slew constraints
    # First interval: u_0 - u_prev
    row = np.zeros(N)
    row[0] = 1.0
    C.append(row)
    lower.append(-max_delta + u_prev)
    upper.append(max_delta + u_prev)
    
    # Subsequent intervals: u_i - u_{i-1}
    for i in range(1, N):
        row = np.zeros(N)
        row[i] = 1.0
        row[i-1] = -1.0
        C.append(row)
        lower.append(-max_delta)
        upper.append(max_delta)
    
    C = np.array(C)
    lower = np.array(lower, dtype=float)
    upper = np.array(upper, dtype=float)
    
    return C, lower, upper
