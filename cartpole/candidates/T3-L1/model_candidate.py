import math

MODEL_ID = "single_cart_pole_euler_v1"

MODEL_META = {
    "equations": {
        "temp": "(u + m_p*l*theta_dot^2*sin(theta) - b*x_dot) / (m_c + m_p)",
        "theta_ddot": "(g*sin(theta) - cos(theta)*temp) / (l*(4/3 - m_p*cos(theta)^2/(m_c+m_p)))",
        "x_ddot": "temp - m_p*l*theta_ddot*cos(theta)/(m_c+m_p)",
        "x_next": "x + dt*x_dot",
        "x_dot_next": "x_dot + dt*x_ddot",
        "theta_next": "wrap_to_pi(theta + dt*theta_dot)",
        "theta_dot_next": "theta_dot + dt*theta_ddot",
    },
    "units": {
        "x": "m", "x_dot": "m/s", "theta": "rad", "theta_dot": "rad/s",
        "u": "N", "dt": "s",
    },
    "discretization": {
        "method": "explicit_euler",
        "dt": 0.02,
        "angle_wrap": "[-pi, pi)",
    },
    "parameters": {
        "m_c": 1.0, "m_p": 0.1, "l": 0.5, "g": 9.81, "b": 0.02,
    },
    "force_abs_max": 10.0,
}


def _wrap_to_pi(a):
    while a >= math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _derivs(x, x_dot, theta, theta_dot, u):
    m_c = 1.0
    m_p = 0.1
    l = 0.5
    g = 9.81
    b = 0.02
    temp = (u + m_p * l * theta_dot * theta_dot * math.sin(theta) - b * x_dot) / (m_c + m_p)
    theta_ddot = (g * math.sin(theta) - math.cos(theta) * temp) / (
        l * (4.0 / 3.0 - m_p * math.cos(theta) ** 2 / (m_c + m_p))
    )
    x_ddot = temp - m_p * l * theta_ddot * math.cos(theta) / (m_c + m_p)
    return x_ddot, theta_ddot


def predict_step(state, force, dt=0.02):
    x, x_dot, theta, theta_dot = state
    u = max(-10.0, min(10.0, float(force)))
    x_ddot, theta_ddot = _derivs(x, x_dot, theta, theta_dot, u)
    nx = x + dt * x_dot
    nx_dot = x_dot + dt * x_ddot
    ntheta = _wrap_to_pi(theta + dt * theta_dot)
    ntheta_dot = theta_dot + dt * theta_ddot
    return [nx, nx_dot, ntheta, ntheta_dot]


def rollout(state, forces, dt=0.02):
    s = list(state)
    out = [list(s)]
    for u in forces:
        s = predict_step(s, u, dt)
        out.append(list(s))
    return out