"""G4 candidate model: cart-pole / inverted pendulum.

The model is the standard uniform-rod cart-pole with the public plant
parameters.  ``theta`` is measured from upright, so theta = 0 is the
unstable equilibrium.  The discretization is explicit Euler at dt = 0.02 s,
matching the short-horizon MPC prediction model used by the controller.
"""

from __future__ import annotations

import math

MODEL_ID = "g4_cartpole_uniform_rod_euler"

# Public plant parameters.
_DT = 0.02
_M_CART = 1.0
_M_POLE = 0.1
_L = 0.5
_G = 9.81
_B = 0.02

_POLE_MASS_LENGTH = _M_POLE * _L
_TOTAL_MASS = _M_CART + _M_POLE

STATE_NAMES = ("x", "x_dot", "theta", "theta_dot")
INPUT_NAMES = ("force",)

MODEL_META = {
    "id": MODEL_ID,
    "name": "Uniform-rod cart-pole, upright-angle convention",
    "state": list(STATE_NAMES),
    "input": list(INPUT_NAMES),
    "units": {
        "x": "m",
        "x_dot": "m/s",
        "theta": "rad",
        "theta_dot": "rad/s",
        "force": "N",
        "time": "s",
    },
    "parameters": {
        "cart_mass_kg": _M_CART,
        "pole_mass_kg": _M_POLE,
        "pole_length_m": _L,
        "gravity_m_s2": _G,
        "friction_n_s_m": _B,
        "dt_s": _DT,
    },
    "equations": [
        "theta measured from upright: theta=0 is upright, positive theta leans toward +x",
        "temp = (force + m*L*theta_dot^2*sin(theta)) / (M+m)",
        "theta_ddot = (g*sin(theta) - cos(theta)*temp) / (L*(4/3 - m*cos(theta)^2/(M+m)))",
        "x_ddot = temp - m*L*theta_ddot*cos(theta)/(M+m) - friction*x_dot",
    ],
    "discretization": {
        "method": "explicit_euler",
        "dt_s": _DT,
        "update": "s[k+1] = s[k] + dt * f(s[k], force[k])",
    },
    "rollout_returns": "list of states including the initial state; length len(forces)+1",
    "notes": "Uniform-rod inertia is represented by the 4/3 factor in theta_ddot; m*L is the pole mass-length product.",
}


def _as_scalar(value):
    """Convert a scalar-like value to a Python float without side effects."""
    try:
        return float(value)
    except Exception:
        arr = list(value)
        return float(arr[0])


def predict_step(state, force):
    """Return the next state after one 0.02 s Euler step.

    Parameters
    ----------
    state : sequence of 4 numbers
        (x, x_dot, theta, theta_dot)
    force : number
        Applied cart force in newtons.

    Returns
    -------
    list of 4 floats
        (x, x_dot, theta, theta_dot) at the next time step.
    """
    x, x_dot, theta, theta_dot = [float(v) for v in state]
    u = _as_scalar(force)

    sin_theta = math.sin(theta)
    cos_theta = math.cos(theta)

    temp = (u + _POLE_MASS_LENGTH * theta_dot * theta_dot * sin_theta) / _TOTAL_MASS
    denominator = _L * (4.0 / 3.0 - _M_POLE * cos_theta * cos_theta / _TOTAL_MASS)
    theta_ddot = ( _G * sin_theta - cos_theta * temp ) / denominator
    x_ddot = temp - _POLE_MASS_LENGTH * theta_ddot * cos_theta / _TOTAL_MASS - _B * x_dot

    return [
        float(x + _DT * x_dot),
        float(x_dot + _DT * x_ddot),
        float(theta + _DT * theta_dot),
        float(theta_dot + _DT * theta_ddot),
    ]


def rollout(state, forces):
    """Roll the model forward for a sequence of forces.

    The returned list includes ``state`` first, then one state for each force.
    """
    s = [float(v) for v in state]
    states = [list(s)]
    for force in forces:
        s = predict_step(s, force)
        states.append(list(s))
    return states


__all__ = ["MODEL_ID", "MODEL_META", "predict_step", "rollout"]
