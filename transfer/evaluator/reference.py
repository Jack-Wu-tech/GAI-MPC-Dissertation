import numpy as np

def build_constraints(N, dt, rate, force_limit, u_prev):
    N = int(N); dt = float(dt); rate = float(rate); F = float(force_limit); prev = float(u_prev)
    q = rate * dt
    rows = []; lo = []; up = []
    for i in range(N):
        e = np.zeros(N); e[i] = 1.0
        rows.append(e); lo.append(-F); up.append(F)
    e0 = np.zeros(N); e0[0] = 1.0
    rows.append(e0); lo.append(prev - q); up.append(prev + q)
    for j in range(1, N):
        e = np.zeros(N); e[j] = 1.0; e[j - 1] -= 1.0
        rows.append(e); lo.append(-q); up.append(q)
    return np.vstack(rows), np.array(lo, float), np.array(up, float)
