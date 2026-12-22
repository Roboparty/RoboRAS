"""Weighted monotone command/readback to physical gripper opening mapping."""
from dataclasses import dataclass
import numpy as np
from ._numeric import Serializable, array


@dataclass
class MonotoneMapping(Serializable):
    command_m: np.ndarray
    measured_m: np.ndarray
    increasing: bool
    rms_m: float

    def __call__(self, command_m):
        """Piecewise linear interpolation, saturating at the measured domain."""
        return np.interp(array(command_m), self.command_m, self.measured_m)

    def inverse(self, measured_m):
        """Monotone inverse; flat sections select their first command knot.

        Values outside the physical output range saturate at endpoint knots.
        A plateau does not contain enough information to recover its command.
        """
        sign = 1 if self.increasing else -1
        y, ids = np.unique(sign * self.measured_m, return_index=True)
        return np.interp(sign * array(measured_m), y, self.command_m[ids])


def fit_gripper_mapping(command_m, measured_m, *, weights=None, increasing=True):
    """Weighted isotonic least squares (PAVA), then linear interpolation.

    Both axes are metres, including command/readback stroke (convert legacy
    millimetres explicitly). Fit opening and closing branches separately for
    hysteresis, and fit each finger separately to preserve asymmetry.
    """
    x, y = array(command_m), array(measured_m)
    if x.ndim != 1 or y.shape != x.shape or len(x) < 2:
        raise ValueError("At least two paired scalar gripper samples required")
    w = np.ones(len(x)) if weights is None else array(weights, x.shape)
    if np.any(w <= 0):
        raise ValueError("Weights must be positive")
    knots, ids = np.unique(x, return_inverse=True)
    if len(knots) < 2:
        raise ValueError("At least two distinct stroke levels required")
    sign = 1 if increasing else -1
    sw = np.bincount(ids, weights=w)
    sy = np.bincount(ids, weights=w * y * sign)
    blocks = []
    for i in range(len(knots)):
        blocks.append([i, i+1, sw[i], sy[i]])
        while len(blocks) > 1 and blocks[-2][3] / blocks[-2][2] > blocks[-1][3] / blocks[-1][2]:
            right = blocks.pop(); left = blocks.pop()
            blocks.append([left[0], right[1], left[2]+right[2], left[3]+right[3]])
    fitted = np.empty(len(knots))
    for lo, hi, weight, total in blocks:
        fitted[lo:hi] = sign * total / weight
    rms = float(np.sqrt(np.average((fitted[ids] - y)**2, weights=w)))
    return MonotoneMapping(knots, fitted, bool(increasing), rms)
