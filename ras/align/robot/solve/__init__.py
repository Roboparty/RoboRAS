"""Reusable deterministic calibration; see README.md for JSON task contracts."""
from .camera import (HeadPnPResult, WristView, WristResult, IntrinsicsResult,
                     solve_head_pnp, solve_wrist_handeye, solve_intrinsics, project_points)
from .kinematics import SerialChain, KinematicView, KinematicResult, solve_kinematics
from .mapping import MonotoneMapping, fit_gripper_mapping
from .controller import (Targets, MonotoneMoveJ, AccelerationMoveJ, ControllerTrace,
                         ControllerFit, fit_controller,
                         CausalResidual, fit_causal_residual, parameters_for_speed)
from .physical import PhysicalDriveConfig, PhysicalB, ABHandoff, prepare_ab_handoff, to_physx_targets
from .temporal import TimeOffsetResult, estimate_time_offset

__all__ = [
    "HeadPnPResult", "WristView", "WristResult", "IntrinsicsResult", "solve_head_pnp",
    "solve_wrist_handeye", "solve_intrinsics", "project_points", "SerialChain",
    "KinematicView", "KinematicResult", "solve_kinematics", "MonotoneMapping",
    "fit_gripper_mapping", "Targets", "MonotoneMoveJ", "AccelerationMoveJ",
    "ControllerTrace", "ControllerFit", "fit_controller",
    "CausalResidual", "fit_causal_residual", "parameters_for_speed",
    "PhysicalDriveConfig", "PhysicalB", "ABHandoff", "prepare_ab_handoff", "to_physx_targets",
    "TimeOffsetResult", "estimate_time_offset", "solve_task",
]


def _targets(data):
    import numpy as np
    q = np.asarray(data["position"], float)
    v = np.asarray(data["velocity"], float)
    return Targets(q, v, np.asarray(data.get("precursor", q), float),
                   np.asarray(data.get("precursor_velocity", v), float))


def solve_task(data):
    """Dispatch a JSON-compatible task dict and return a JSON-safe result dict.

    No file loading or robot access. Caller owns provenance, train/heldout
    selection, calibration schema, adoption gates and output persistence.
    """
    mode = data.get("mode", data.get("kind"))
    if mode == "layered":
        from ras.robots.model_families import model_family
        return model_family(data).solve(data)
    elif mode == "head_pnp":
        result = solve_head_pnp(data["points_world_m"], data["image_points_px"], data["K"], data.get("D"))
    elif mode == "wrist_handeye":
        result = solve_wrist_handeye([WristView(**v) for v in data["views"]], data.get("initial_mount"))
    elif mode == "intrinsics":
        views = [(v["object_points_m"], v["image_points_px"]) if isinstance(v, dict) else v for v in data["views"]]
        result = solve_intrinsics(views, data["image_size"], data["initial_K"], data.get("initial_D"))
    elif mode == "kinematics":
        c = data["chain"]
        chain = SerialChain.from_dh(**c) if "a_m" in c else SerialChain(**c)
        result = solve_kinematics(chain, [KinematicView(**v) for v in data["views"]],
                                   data.get("initial_base"), data.get("initial_mount"), **data.get("options", {}))
    elif mode == "gripper":
        result = fit_gripper_mapping(data["command_m"], data["measured_m"],
                                     weights=data.get("weights"), increasing=data.get("increasing", True))
    elif mode == "controller":
        if data.get('split') == 'holdout' or data.get('fit_permitted') is False:
            raise ValueError('Independent controller holdout cannot be used for fitting')
        acceleration = data.get("acceleration", True)
        cls = AccelerationMoveJ if acceleration else MonotoneMoveJ
        initial = cls(**data["initial"]) if "initial" in data else None
        result = fit_controller([ControllerTrace(**v) for v in data["traces"]], initial,
                                 acceleration=acceleration, delay_candidates=data.get("delay_candidates"))
    elif mode in ("causal_residual", "driver_residual"):
        result = fit_causal_residual([ControllerTrace(**v) for v in data["traces"]],
                                      [_targets(v) for v in data["driver_targets"]],
                                      simulated_q=data.get("simulated_q"), delay_s=data.get("delay_s", .02),
                                      ridge=data.get("ridge", 1e-5))
    elif mode == "ab_handoff":
        cls = AccelerationMoveJ if data.get("acceleration", True) else MonotoneMoveJ
        residual = CausalResidual(**data["residual"]) if "residual" in data else None
        result = prepare_ab_handoff(cls(**data.get("driver", {})), PhysicalB(**data["physical_B"]),
                                     data["command_t"], data["command_q"], data["grid"], data["initial"],
                                     joint_names=data.get("joint_names"), residual=residual)
    elif mode == "temporal":
        result = estimate_time_offset(data["reference_t"], data["reference_values"],
                                       data["observed_t"], data["observed_values"],
                                       bounds=data.get("bounds", (-.3, .3)))
    else:
        raise ValueError(f"Unknown solve mode: {mode!r}")
    return result.to_dict()
