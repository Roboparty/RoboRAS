"""Explicit Piper measurement model; old serialized tasks remain reproducible."""
import math
from copy import deepcopy

DEFAULTS = dict(requested_q=True, backlash=True, joint_board=True,
                session_mount=True, corner_weights=True, repeat_sessions=True,
                sigma_q_rad=0.0, learn_joint_sigma=False, learn_corner_sigma=False,
                em_iterations=3, em_initial_sigma_rad=.001,
                corner_sigma_px={'left': {'A': .45, 'B': 1.2},
                                 'right': {'A': .6, 'B': .6}},
                backlash_sigma_rad=.002, board_rotation_sigma_rad=.02,
                board_translation_sigma_m=.05, session_mount_sigma=.01,
                intrinsics=False, intrinsic_sigma=[.05, .05, 30., 30., .5, .5, .5])


def options(value=None):
    if value is False:
        value = dict.fromkeys(('requested_q', 'backlash', 'joint_board',
                              'session_mount', 'corner_weights', 'repeat_sessions', 'intrinsics'), False)
        value['sigma_q_rad'] = 0.0
        value.update(learn_joint_sigma=False, learn_corner_sigma=False)
    if value is not None and not isinstance(value, dict):
        raise ValueError('layered_error_model must be an object or false')
    unknown = set(value or {}) - DEFAULTS.keys()
    if unknown:
        raise ValueError('unknown layered_error_model options: ' + str(sorted(unknown)))
    out = dict(deepcopy(DEFAULTS), **deepcopy(value or {}))
    for key in ('requested_q', 'backlash', 'joint_board', 'session_mount', 'corner_weights', 'repeat_sessions',
                'learn_joint_sigma', 'learn_corner_sigma', 'intrinsics'):
        if not isinstance(out[key], bool):
            raise ValueError(key + ' must be boolean')
    sigma = out['sigma_q_rad']
    if isinstance(sigma, (list, tuple)):
        if len(sigma) != 6:
            raise ValueError('sigma_q_rad requires a scalar or six joint standard deviations')
        sigma_values = sigma
    else:
        sigma_values = [sigma]
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or
           not math.isfinite(x) or x < 0 for x in sigma_values):
        raise ValueError('sigma_q_rad must be finite and nonnegative')
    if isinstance(out['em_iterations'], bool) or not isinstance(out['em_iterations'], int) or out['em_iterations'] not in (3, 4, 5):
        raise ValueError('em_iterations must be 3, 4 or 5')
    for key in ('backlash_sigma_rad', 'board_rotation_sigma_rad',
                'board_translation_sigma_m', 'session_mount_sigma', 'em_initial_sigma_rad'):
        if not math.isfinite(out[key]) or out[key] < 0 or (key != 'sigma_q_rad' and out[key] == 0):
            raise ValueError(key + ' must be finite and positive (sigma_q_rad may be zero)')
    intr_sigma = out['intrinsic_sigma']
    if not isinstance(intr_sigma, (list, tuple)) or len(intr_sigma) != 7 or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
            for x in intr_sigma):
        raise ValueError('intrinsic_sigma requires seven finite positive values')
    out['intrinsic_sigma'] = list(intr_sigma)
    noise = out['corner_sigma_px']
    if not isinstance(noise, dict) or set(noise) != {'left', 'right'}:
        raise ValueError('corner_sigma_px requires left and right arm objects')
    for values in noise.values():
        if not isinstance(values, dict) or set(values) != {'A', 'B'}:
            raise ValueError('corner_sigma_px requires A and B for each arm')
        for x in values.values():
            if not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
                raise ValueError('corner sigma must be finite and positive')
    return out


def active(cfg):
    sigma = cfg.get('sigma_q_rad', 0)
    return (any(cfg.get(k, False) for k in ('requested_q', 'backlash', 'joint_board', 'session_mount',
                                         'corner_weights', 'learn_joint_sigma', 'learn_corner_sigma', 'intrinsics'))
            or any(x > 0 for x in (sigma if isinstance(sigma, (list, tuple)) else [sigma])))
