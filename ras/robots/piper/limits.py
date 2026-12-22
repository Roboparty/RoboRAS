"""Piper specification limits intersected with explicit firmware/caller bounds."""
import numpy as np

SPEC_DEG = ((-150.,150.),(0.,180.),(-170.,0.),(-100.,100.),(-70.,70.),(-120.,120.))


def intersect(lower, upper):
    lower, upper = np.asarray(lower,float), np.asarray(upper,float)
    if lower.shape != (6,) or upper.shape != (6,) or not np.isfinite([lower,upper]).all():
        raise ValueError('Piper limits require six finite bounds')
    spec=np.deg2rad(SPEC_DEG)
    lo,hi=np.maximum(lower,spec[:,0]),np.minimum(upper,spec[:,1])
    if np.any(lo>hi):
        raise ValueError('Piper specification/firmware limits have empty intersection')
    return lo,hi


def validate(q, lower=None, upper=None):
    spec=np.deg2rad(SPEC_DEG)
    lo,hi=intersect(spec[:,0] if lower is None else lower,spec[:,1] if upper is None else upper)
    q=np.asarray(q,float)
    if q.shape!=(6,) or not np.isfinite(q).all() or np.any(q<lo) or np.any(q>hi):
        raise ValueError('Piper关节限位：target outside specification/firmware intersection')
    return q
