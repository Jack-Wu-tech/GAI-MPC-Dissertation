"""Pendulum candidate protocol + A/B evidence checks."""
from __future__ import annotations
from typing import Any, Mapping

MODEL_REQUIRED = ("MODEL_ID","MODEL_META","predict_step","rollout")
CTRL_REQUIRED = ("CONTROLLER_ID","CONTROLLER_META","step")
MPC_IMPL_REQUIRED = ("model","horizon","cost","constraints","solver")

def _errs(module, required, kind):
    return [f"{kind} missing {name}" for name in required if not hasattr(module, name)]

def check_candidate(controller, model=None):
    errors = _errs(controller, CTRL_REQUIRED, "controller")
    if model is not None:
        errors += _errs(model, MODEL_REQUIRED, "model")
    meta = getattr(controller, "CONTROLLER_META", None)
    if not isinstance(meta, Mapping):
        errors.append("CONTROLLER_META must be a mapping")
    else:
        limits = meta.get("limits")
        if not isinstance(limits, Mapping):
            errors.append("CONTROLLER_META.limits missing mapping")
        elif "force_abs_max" not in limits:
            errors.append("CONTROLLER_META.limits.force_abs_max missing")
    return errors

def check_mpc_impl(controller):
    impl = getattr(controller, "MPC_IMPL", None)
    if not isinstance(impl, Mapping):
        return False, ["no MPC_IMPL declaration"], {}
    missing = [k for k in MPC_IMPL_REQUIRED if k not in impl]
    reasons = [f"MPC_IMPL missing {k}" for k in missing]
    model = impl.get("model")
    if isinstance(model, Mapping):
        if not (model.get("equations") or model.get("description")):
            reasons.append("MPC_IMPL.model lacks equations/description")
    else:
        reasons.append("MPC_IMPL.model must be mapping")
    try:
        if float(impl.get("horizon", 0)) <= 1:
            reasons.append("MPC_IMPL.horizon must be >1")
    except Exception:
        reasons.append("MPC_IMPL.horizon not numeric")
    if not isinstance(impl.get("cost"), Mapping) or not impl.get("cost"):
        reasons.append("MPC_IMPL.cost empty")
    if not impl.get("constraints"):
        reasons.append("MPC_IMPL.constraints empty")
    return (not missing and not reasons), reasons, dict(impl)

def evidence_ok(steps):
    online = 0
    offline = 0
    for s in steps:
        ev = s.get("evidence") or {}
        if isinstance(ev, dict):
            if ev.get("offline_derivation"):
                offline += 1
            if float(ev.get("iterations") or 0) > 0 or ev.get("predicted_cost") is not None:
                online += 1
    return {"online_steps": online, "offline_steps": offline, "ok": bool(online or offline)}