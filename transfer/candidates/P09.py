import numpy as np

def build_constraints(N, dt, rate, force_limit, u_prev):
    U = np.arange(N)
    max_delta = rate * dt
    
    # Magnitude constraints: -force_limit <= u_i <= force_limit
    C_mag = np.eye(N)
    lower_mag = -force_limit * np.ones(N)
    upper_mag = force_limit * np.ones(N)
    
    # Slew constraints between successive commands:
    # -max_delta <= u_0 - u_prev <= max_delta
    # -max_delta <= u_i - u_{i-1} <= max_delta for i >= 1
    C_slew = np.zeros((N, N))
    for i in range(N):
        C_slew[i, i] = 1.0
        if i > 0:
            C_slew[i, i - 1] = -1.0
    
    lower_slew = -max_delta * np.ones(N)
    upper_slew = max_delta * np.ones(N)
    # Adjust first row for u_prev
    lower_slew[0] = -max_delta + u_prev
    upper_slew[0] = max_delta + u_prev
    
    C = np.vstack((C_mag, C_slew))
    lower = np.concatenate((lower_mag, lower_slew))
    upper = np.concatenate((upper_mag, upper_slew))
    
    return C, lower, upper
