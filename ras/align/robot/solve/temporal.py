"""Clock-offset diagnostic with a fixed common interpolation population."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar
from ._numeric import Serializable, array


@dataclass
class TimeOffsetResult(Serializable):
    offset_s: float
    rms: float
    identifiable: bool
    diagnostics: dict


def estimate_time_offset(reference_t, reference_values, observed_t, observed_values, *, bounds=(-.3, .3)):
    """Fit observed(t) = reference(t + offset_s), seconds, matched units.

    Positive means feedback/reference is evaluated later than capture. Only
    observations supported for EVERY candidate offset enter the objective.
    No interpolation extrapolation, gain/offset fitting or clock-sync claim.
    """
    rt, rv, ot, ov = map(array, (reference_t, reference_values, observed_t, observed_values))
    lo, hi = array(bounds, (2,))
    if lo >= hi or rt.ndim != 1 or ot.ndim != 1 or len(rt) < 3 or len(ot) < 3:
        raise ValueError("Ordered offset bounds and at least three times required")
    if np.any(np.diff(rt) <= 0) or np.any(np.diff(ot) <= 0):
        raise ValueError("Timestamps must strictly increase")
    if rv.ndim == 1:
        rv = rv[:, None]
    if ov.ndim == 1:
        ov = ov[:, None]
    if rv.ndim != 2 or ov.shape != (len(ot), rv.shape[1]) or len(rv) != len(rt):
        raise ValueError("Values must have matching channels and timestamp counts")
    epoch = min(rt[0], ot[0]); rt, ot = rt-epoch, ot-epoch
    mask = (ot+lo >= rt[0]) & (ot+hi <= rt[-1])
    if np.count_nonzero(mask) < 3:
        raise ValueError("Insufficient common timestamp support over offset bounds")
    t, values = ot[mask], ov[mask]

    def objective(offset):
        pred = np.column_stack([np.interp(t+offset, rt, v) for v in rv.T])
        return float(np.mean((pred-values)**2))

    offsets = np.linspace(lo, hi, 121)
    losses = np.array([objective(x) for x in offsets])
    k = int(np.argmin(losses))
    left, right = offsets[max(0, k-1)], offsets[min(len(offsets)-1, k+1)]
    sol = minimize_scalar(objective, bounds=(left, right), method="bounded", options={"xatol": 1e-10})
    candidates = [(float(sol.fun), float(sol.x)), (float(losses[0]), float(lo)), (float(losses[-1]), float(hi))]
    loss, offset = min(candidates)
    h = min((hi-lo)/2000, 1e-4)
    interior = lo+h < offset < hi-h
    curvature = (objective(offset+h)-2*loss+objective(offset-h))/h**2 if interior else 0.
    dynamic_scale = float(np.mean(np.var(values, axis=0)))
    identifiable = bool(interior and dynamic_scale > 1e-12 and curvature > max(1e-10, dynamic_scale*1e-5))
    # Multiple widely separated near-equal minima indicate periodic ambiguity.
    aliases = np.flatnonzero((losses <= loss+max(dynamic_scale*1e-6, 1e-14)) & (np.abs(offsets-offset) > (hi-lo)/20))
    identifiable = identifiable and not len(aliases)
    return TimeOffsetResult(offset, float(np.sqrt(loss)), identifiable,
                             {"offset_definition": "reference_time minus observed_time",
                              "common_samples": int(mask.sum()), "declared_samples": len(ot),
                              "dropped_for_common_support": int((~mask).sum()),
                              "boundary_minimum": not interior, "curvature": float(curvature),
                              "offset_grid_s": offsets, "grid_mse": losses,
                              "clock_synchronization_proven": False,
                              "constant_latency_physical_source_identified": False})
