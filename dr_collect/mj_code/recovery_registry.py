"""Extensible registry and continuous-interval samplers for Recovery failure modes."""
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_CONFIG = Path(__file__).resolve().parent / "recovery_modes.json"
FAMILY_SAMPLERS = {}


def register_family(name: str):
    """Register a sampler callable for a Recovery failure family."""
    def _wrap(fn):
        FAMILY_SAMPLERS[name] = fn
        return fn
    return _wrap


def load_registry(config_path=None) -> dict:
    """Load and validate recovery_modes.json."""
    path = DEFAULT_CONFIG if config_path is None else Path(config_path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if "modes" not in cfg or not isinstance(cfg["modes"], dict):
        raise ValueError(f"Invalid recovery registry: {path}")
    return cfg


def resolve_modes(registry: dict, requested_modes=None) -> list:
    """Resolve active recovery mode names from config or CLI override."""
    modes_cfg = registry["modes"]
    if not requested_modes:
        active = [name for name, mc in modes_cfg.items() if mc.get("enabled", True)]
        if not active:
            raise ValueError("No enabled modes in recovery registry")
        return active
    seen = []
    for name in requested_modes:
        if name not in modes_cfg:
            raise ValueError(f"Unknown recovery mode {name!r}; known: {sorted(modes_cfg)}")
        if name not in seen:
            seen.append(name)
    return seen


def _away_lateral_sign(sc: dict, p_obj: dict, obj_i: int) -> float:
    axis = np.asarray(p_obj["planned_approach_direction_world"][:2], dtype=float)
    axis /= max(float(np.linalg.norm(axis)), 1e-9)
    lat2d = np.array([-axis[1], axis[0]], dtype=float)
    pos_o = np.asarray(sc["objects"][obj_i]["initial_xy"], dtype=float)
    obstacles = [np.asarray(sc["bin_xy"], dtype=float)] + [
        np.asarray(oo["initial_xy"], dtype=float) for j, oo in enumerate(sc["objects"]) if j != obj_i
    ]
    d_plus = min(float(np.linalg.norm(pos_o + lat2d * 0.065 - obs)) for obs in obstacles)
    d_minus = min(float(np.linalg.norm(pos_o - lat2d * 0.065 - obs)) for obs in obstacles)
    return 1.0 if d_plus >= d_minus else -1.0


@register_family("noisy_pose_3d")
def _sample_noisy_pose_3d(mode: str, mcfg: dict, registry: dict, sc: dict, pl: dict, obj_i: int, seed: int):
    """Sample continuous 3D noisy target pose offsets and emit run_r6_mujoco CLI flags."""
    rng = np.random.default_rng(int(seed) + 991)
    o = sc["objects"][obj_i]
    p_obj = pl["objects"][obj_i]
    sku = int(o["model_id"])
    R_mm = 0.5 * float(o["body_jaw_profile"]["width_max_m"]) * 1000.0
    H_mm = float(registry["sku_height_mm"][str(sku)])
    h_grasp = float(o["grasp_height_mm"])

    if "lat_delta_above_R_mm" in mcfg:
        sign = _away_lateral_sign(sc, p_obj, obj_i) if mcfg.get("sign_rule") == "away_from_basket_and_other_bottles" else 1.0
        lat_mm = sign * (R_mm + float(rng.uniform(*mcfg["lat_delta_above_R_mm"])))
    else:
        lat_mm = float(rng.uniform(*mcfg["lat_mm"]))

    if "depth_mm_rel_neg_R" in mcfg:
        depth_mm = -(R_mm + float(rng.uniform(*mcfg["depth_mm_rel_neg_R"])))
    else:
        depth_mm = float(rng.uniform(*mcfg["depth_mm"]))

    if "height_frac_of_H" in mcfg:
        dz_mm = float(rng.uniform(*mcfg["height_frac_of_H"])) * H_mm - h_grasp
    else:
        dz_mm = float(rng.uniform(*mcfg["dz_mm"]))

    test_lift_mm = float(mcfg.get("test_lift_mm", registry.get("default_test_lift_mm", 40.0)))
    params = dict(
        lat_mm=round(lat_mm, 2), depth_mm=round(depth_mm, 2),
        dz_mm=round(dz_mm, 2), test_lift_mm=round(test_lift_mm, 1),
    )
    cli_args = [
        "--recovery-mode", mode,
        "--recovery-obj-idx", str(obj_i),
        "--recovery-lat-mm", f"{lat_mm:.2f}",
        "--recovery-depth-mm", f"{depth_mm:.2f}",
        "--recovery-dz-mm", f"{dz_mm:.2f}",
        "--recovery-test-lift-mm", f"{test_lift_mm:.1f}",
    ]
    return params, cli_args


@register_family('adc_external_force')
@register_family('midflight_retarget')
def _lateral_target(mode, mcfg, registry, sc, pl, obj_i, seed):
    rng = np.random.default_rng(int(seed) + 991)
    mm = _away_lateral_sign(sc, pl['objects'][obj_i], obj_i) * rng.uniform(*mcfg['offset_mm'])
    return {'lat_mm':round(mm,2)}, ['--recovery-mode',mode,'--recovery-obj-idx',
                                    str(obj_i),'--recovery-lat-mm',f'{mm:.2f}']


def _weighted_schedule(modes: list, modes_cfg: dict) -> list:
    weights = [float(modes_cfg[m].get("weight", 1.0)) for m in modes]
    if any(w <= 0.0 or not math.isfinite(w) for w in weights):
        raise ValueError(f"Mode weights must be positive finite numbers: {dict(zip(modes, weights))}")
    if all(abs(w - weights[0]) < 1e-9 for w in weights):
        return list(modes)
    min_w = min(weights)
    schedule = []
    for m, w in zip(modes, weights):
        schedule.extend([m] * max(1, int(round(w / min_w))))
    return schedule


def select_recovery_spec(index: int, attempt: int, scene_json: dict, plan_json: dict, seed: int,
                         modes=None, config_path=None, obj_idx=None) -> dict:
    """Select one deterministic Recovery mode, target object, and sampled CLI arguments."""
    registry = load_registry(config_path)
    active = resolve_modes(registry, modes)
    schedule = _weighted_schedule(active, registry["modes"])
    mode = schedule[(int(index) + int(attempt)) % len(schedule)]
    mcfg = registry["modes"][mode]
    family = mcfg.get("family", "noisy_pose_3d")
    if family not in FAMILY_SAMPLERS:
        raise ValueError(f"Unregistered recovery family {family!r} for mode {mode!r}; known: {sorted(FAMILY_SAMPLERS)}")
    n_objs = len(scene_json["objects"])
    oi = (int(index) + int(attempt)) % n_objs if obj_idx is None else int(obj_idx)
    if not (0 <= oi < n_objs):
        raise ValueError(f"obj_idx={oi} out of range for {n_objs} objects")
    params, cli_args = FAMILY_SAMPLERS[family](mode, mcfg, registry, scene_json, plan_json, oi, seed)
    return dict(mode=mode, family=family, obj_idx=oi, params=params, cli_args=cli_args)
