"""Startup-only exposure selection and highlight-preserving RGB trim."""
from dataclasses import dataclass, fields
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class AdaptiveExposure:
    enabled: bool = True
    exposure_min: int = 40
    exposure_max: int = 120
    target_metric: str = "roi_median"
    target_value: float = 215.
    tolerance: float = 6.
    dim_hold_threshold: float = 175.
    max_clip253_pct: float = 2.
    max_post_lock_clip253_pct: float = 5.
    settle_frames: int = 8
    max_steps: int = 7

    def __post_init__(self):
        validate_types(self)
        if not (20 <= self.exposure_min <= self.exposure_max <= 125
                and self.target_metric in ("roi_median", "full_luma")
                and 0 <= self.target_value <= 255 and 0 <= self.tolerance <= 255
                and 0 <= self.dim_hold_threshold <= 255
                and 0 <= self.max_clip253_pct <= self.max_post_lock_clip253_pct <= 5
                and self.settle_frames >= 1 and self.max_steps >= 1):
            raise ValueError("Invalid adaptive_exposure bounds or target")


@dataclass(frozen=True)
class SoftwareWB:
    enabled: bool = True
    mode: str = "roi_neutral"
    deadband: float = .02
    min_gain: float = .92
    max_gain: float = 1.08
    max_input_deviation: float = .15
    soft_shoulder_start: float = 230.

    def __post_init__(self):
        validate_types(self)
        if not (self.mode in ("roi_neutral", "bright_neutral")
                and .92 <= self.min_gain <= 1 <= self.max_gain <= 1.08
                and 0 <= self.deadband <= self.max_input_deviation <= .15
                and 0 <= self.soft_shoulder_start < 255):
            raise ValueError("Invalid software_wb trim bounds or mode")


def validate_types(config):
    for f in fields(config):
        v = getattr(config, f.name)
        if f.type is float:
            valid = type(v) in (int, float) and math.isfinite(v)
        else:
            valid = type(v) is f.type
        if not valid:
            raise ValueError(f"Invalid {f.name}: {v!r}")


def roi(frame, bounds):
    h, w = frame.shape[1:]
    x, y, r, b = bounds
    return frame[:, int(y*h):math.ceil(b*h), int(x*w):math.ceil(r*w)]


def metrics(frame, bounds):
    # BT.601 luma, in model RGB order.
    luma = np.array([.299, .587, .114])
    return dict(full_luma=float(luma @ frame.mean(axis=(1, 2))),
                roi_median=float(np.median(np.einsum('c,chw->hw', luma, roi(frame, bounds)))),
                clip253_pct=float(100 * np.mean(frame.max(axis=0) >= 253)))


def select_exposure(cfg, seed, probe):
    audit = []

    def measure(exposure):
        sample = dict(exposure=exposure, **probe(exposure))
        audit.append(sample)
        return sample[cfg.target_metric], sample['clip253_pct']

    value, clip = measure(seed)
    chosen, regime = seed, 'adaptive'
    if value < cfg.dim_hold_threshold and clip <= .5 and clip <= cfg.max_clip253_pct:
        regime = 'dim_hold'
    elif cfg.enabled and (abs(value-cfg.target_value) > cfg.tolerance or clip > cfg.max_clip253_pct):
        bright = clip > cfg.max_clip253_pct or value > cfg.target_value
        lo, hi = ((cfg.exposure_min, seed-1) if bright else (seed+1, cfg.exposure_max))
        for _ in range(cfg.max_steps):
            if lo > hi:
                break
            mid = (lo+hi)//2
            value, clip = measure(mid)
            if clip > cfg.max_clip253_pct or value > cfg.target_value:
                hi = mid-1
            else:
                lo = mid+1
        safe = [s for s in audit if s['clip253_pct'] <= cfg.max_clip253_pct]
        chosen = min(safe, key=lambda s: (abs(s[cfg.target_metric]-cfg.target_value),
                                          s['clip253_pct']))['exposure'] if safe else cfg.exposure_min
    return dict(chosen_exposure=chosen, regime=regime, exposure_search_audit=audit)


def calibrate(frame, bounds, cfg):
    gains = (1., 1., 1.)
    deviation = None
    if cfg.enabled:
        if cfg.mode == 'roi_neutral':
            pixels = roi(frame, bounds).reshape(3, -1)
        else:
            lo, hi = frame.min(axis=0), frame.max(axis=0)
            mask = (lo >= np.percentile(lo, 60)) & (hi <= 245) & (hi-lo <= 30)
            pixels = frame[:, mask] if mask.mean() >= .05 else None
        if pixels is not None:
            r, g, b = np.median(pixels, axis=1)
            deviation = float(max(abs(r/g-1), abs(b/g-1))) if g else math.inf
            if deviation > cfg.max_input_deviation:
                raise RuntimeError(f"Abnormal lighting color cast or blocked white ROI: {deviation:.3f}")
            if deviation > cfg.deadband:
                gains = (float(np.clip(g/r, cfg.min_gain, cfg.max_gain)), 1.,
                         float(np.clip(g/b, cfg.min_gain, cfg.max_gain)))
    lut = None
    if gains != (1., 1., 1.):
        v = np.arange(256)
        shoulder = np.minimum(1., (255-v)/(255-cfg.soft_shoulder_start))
        lut = np.rint(v * (1 + (np.array(gains)[:, None]-1)*shoulder)).clip(0, 255).astype('uint8')
        lut[:, :255] = np.minimum(lut[:, :255], 254)
    return gains, deviation, lut


def apply_trim(frame, lut):
    # Model CHW is a view of packed RGB. One native multi-channel LUT pass.
    return cv2.LUT(frame.transpose(1, 2, 0), lut.T.reshape(256, 1, 3)).transpose(2, 0, 1)
