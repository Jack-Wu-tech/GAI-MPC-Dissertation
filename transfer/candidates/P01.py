import numpy as np

def build_constraints(N, dt, rate, force_limit, u_prev):
    # Force magnitude constraints: -force_limit <= U[i] <= force_limit
    A_force = np.eye(N)
    lower_force = -force_limit * np.ones(N)
    upper_force = force_limit * np.ones(N)
    
    # Slew rate constraints: |U[i] - U[i-1]| <= rate * dt
    # For i=0: |U[0] - u_prev| <= rate * dt
    max_delta = rate * dt
    A_slew = np.zeros((N, N))
    lower_slew = -max_delta * np.ones(N)
    upper_slew = max_delta * np.ones(N)
    
    A_slew[0, 0] = 1.0
    lower_slew[0] = u_prev - max_delta
    upper_slew[0] = u_prev + max_delta
    
    for i in range(1, N):
        A_slew[i, i] = 1.0
        A_slew[i, i - 1] = -1.0
    
    C = np.vstack((A_force, A_slew))
    lower = np.concatenate((lower_force, lower_slew))
    upper = np.concatenate((upper_force, upper_slew))
    
    return C, lower, upper
