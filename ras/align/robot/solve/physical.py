"""Frozen historical PhysX layer B and simulator handoff, without simulation.

Contract extracted from replay_alignment/ablation_isaac.py::AblationDrive and
configure_ablation. Numeric A/D3 fitting never identifies these parameters.
"""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
from ._numeric import Serializable, array


@dataclass(frozen=True)
class PhysicalDriveConfig(Serializable):
    """Explicit caller-supplied frozen B; no hidden recommended defaults.

    stiffness/damping are native USD angular-drive attribute values, preserved
    verbatim (not silently reinterpreted as SI rotational gains). friction is
    native PhysX joint friction. armature is kg*m², force effort is Nm, velocity
    limit rad/s. With acceleration drives max-force follows USD semantics.
    wrist_mass_kg is ADDITIONAL mass relative to the model, not measured mass.
    """
    stiffness: object
    damping: object
    armature: object
    friction: object
    velocity_limit_rad_s: object
    effort_limit_nm: object
    wrist_mass_kg: float
    drive_type: str
    physics_hz: int
    position_iterations: int
    velocity_iterations: int
    velocity_targets: bool = True
    source_baseline: bool = False
    wrist_com_m: object = None
    provenance: str = ""

    def __post_init__(self):
        lengths = []
        for name in ("stiffness", "damping", "armature", "friction", "velocity_limit_rad_s", "effort_limit_nm"):
            v = array(getattr(self, name))
            if v.ndim > 1 or v.size == 0 or np.any(v < 0):
                raise ValueError(f"Invalid physical B {name}")
            if name in ("stiffness", "damping", "velocity_limit_rad_s", "effort_limit_nm") and np.any(v <= 0):
                raise ValueError(f"Nonpositive physical B {name}")
            if v.ndim:
                lengths.append(len(v))
                # Tuple snapshots isolate the frozen contract from input mutation.
                object.__setattr__(self, name, tuple(float(x) for x in v))
            else:
                object.__setattr__(self, name, float(v))
        if len(set(lengths)) > 1:
            raise ValueError("Physical B joint arrays must have the same length")
        if self.drive_type not in ("force", "acceleration"):
            raise ValueError("Invalid angular drive type")
        mass = array(self.wrist_mass_kg, ())
        if mass < 0:
            raise ValueError("Additional wrist mass must be finite and nonnegative")
        object.__setattr__(self, "wrist_mass_kg", float(mass))
        if self.wrist_com_m is not None:
            object.__setattr__(self, "wrist_com_m", tuple(array(self.wrist_com_m, (3,))))
        for name in ("physics_hz", "position_iterations", "velocity_iterations"):
            value = array(getattr(self, name), ())
            if not np.isfinite(value) or int(value) != value or value < (1 if name == "physics_hz" else 0):
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, int(value))
        for name in ("velocity_targets", "source_baseline"):
            value = getattr(self, name)
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"Expected explicit boolean {name}")
            object.__setattr__(self, name, bool(value))
        if not isinstance(self.provenance, str):
            raise ValueError("Provenance must be text")

    def fingerprint(self):
        """Stable fingerprint for comparing a frozen B before/after A fitting."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()

    def usd_recipe(self, joint_names):
        """Return explicit authored attributes, with rad/s -> USD deg/s only.

        Apply to an isolated session layer; zero solver iteration values mean
        inherit existing authored values. source_baseline means inherit ALL B.
        No USD stage is opened or modified here.
        """
        joint_names = list(joint_names)
        if not joint_names or len(set(joint_names)) != len(joint_names):
            raise ValueError("Unique joint names required")
        if self.source_baseline:
            return {"inherit_all_B": True, "joint_attributes": {}, "B_fingerprint": self.fingerprint()}
        names = ("stiffness", "damping", "armature", "friction", "velocity_limit_rad_s", "effort_limit_nm")
        values = {name: np.broadcast_to(array(getattr(self, name)), (len(joint_names),)) for name in names}
        joints = {}
        for j, name in enumerate(joint_names):
            joints[name] = {
                "drive:angular:physics:stiffness": float(values["stiffness"][j]),
                "drive:angular:physics:damping": float(values["damping"][j]),
                "drive:angular:physics:maxForce": float(values["effort_limit_nm"][j]),
                "drive:angular:physics:type": self.drive_type,
                "physxJoint:armature": float(values["armature"][j]),
                "physxJoint:jointFriction": float(values["friction"][j]),
                "physxJoint:maxJointVelocity": float(np.rad2deg(values["velocity_limit_rad_s"][j])),
            }
        return {"joint_attributes": joints, "additional_wrist_mass_kg": self.wrist_mass_kg,
                "wrist_com_m": self.wrist_com_m,
                "mass_application": "runtime uses source link mass/COM/inertia plus parallel-axis correction",
                "physics_hz": self.physics_hz,
                "solver_position_iterations": self.position_iterations or None,
                "solver_velocity_iterations": self.velocity_iterations or None,
                "velocity_targets": bool(self.velocity_targets),
                "authoring_layer": "isolated USD session layer",
                "B_fingerprint": self.fingerprint()}


PhysicalB = PhysicalDriveConfig


def to_physx_targets(targets, *, velocity_targets=True):
    """Copy A/D3 targets for articulation runtime: radians and rad/s only.

    This does not call a runtime API or author USD degree-valued attributes.
    When velocity_targets=False, provide zero velocity feed-forward, as in the
    source position-only ablation, while retaining physical drive damping.
    """
    q, v = array(targets.position), array(targets.velocity)
    if q.ndim != 2 or v.shape != q.shape:
        raise ValueError("Expected matching samples x joints position and velocity")
    return {"position_rad": q.copy(),
            "velocity_rad_s": v.copy() if velocity_targets else np.zeros_like(v)}


@dataclass
class ABHandoff(Serializable):
    time_s: np.ndarray
    position_rad: np.ndarray
    velocity_rad_s: np.ndarray
    physical_B: PhysicalB
    usd_recipe: dict
    diagnostics: dict


def prepare_ab_handoff(driver, physical_B, command_t, command_q, grid, initial, *,
                        joint_names=None, residual=None):
    """Replay A, optionally source D3, and hand targets + unchanged B to simulator.

    Targets for an articulation runtime use radians/rad/s. Authoring USD angular
    targetPosition/targetVelocity attributes instead requires degree conversion.
    Simulator must perform complete physical replay and independent readback.
    """
    if not isinstance(physical_B, PhysicalB):
        raise ValueError("A frozen PhysicalB contract is required")
    before = physical_B.fingerprint()
    targets = driver.replay(command_t, command_q, grid, initial)
    if residual is not None:
        targets = residual.replay(targets, command_t, command_q, grid, initial)
    runtime = to_physx_targets(targets, velocity_targets=physical_B.velocity_targets)
    n = len(initial)
    names = [f"J{i+1}" for i in range(n)] if joint_names is None else list(joint_names)
    if len(names) != n:
        raise ValueError("Joint names must match controller dimensions")
    recipe = physical_B.usd_recipe(names)
    return ABHandoff(array(grid).copy(), runtime["position_rad"], runtime["velocity_rad_s"],
                      physical_B, recipe,
                      {"B_fingerprint": before, "B_unchanged": before == physical_B.fingerprint(),
                       "simulator_executed": False, "PhysX_parameters_identified": False,
                       "velocity_targets_enabled": bool(physical_B.velocity_targets),
                       "D3_applied": residual is not None})
