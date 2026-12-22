"""Shared numeric collection limits; no task goals or path generation."""
from copy import deepcopy

import numpy as np

IDENTITY = 'ras_bottle_smooth_ik_dense250_ab_v1'
LIMITS = dict(velocity_rad_s=3., acceleration_rad_s2=15., jerk_rad_s3=500.)
ARM_COLUMNS = np.r_[0:6, 7:13]


def effective_a_parameters(calibrated):
    parameters = deepcopy(calibrated)
    parameters['max_velocity'] = [3.] * 6
    parameters['max_acceleration'] = [15.] * 6
    return parameters


class CommandLimits:
    """Check the actual 4ms command sequence before a command is issued.

    Derivatives are finite differences of commanded encoder angles, not
    measurements and not a claim about a continuous-time planner spline.
    """
    def __init__(self, home):
        home = np.asarray(home, dtype=float)
        if home.shape != (14,) or not np.isfinite(home).all():
            raise ValueError('Invalid physical-home command')
        self.history = [home[ARM_COLUMNS].copy() for _ in range(3)]
        self.count = 0
        self.peaks = np.zeros(3)

    def check(self, command):
        command = np.asarray(command, dtype=float)
        if command.shape != (14,) or not np.isfinite(command).all():
            raise ValueError('Expected finite 14-dimensional command')
        path = np.vstack([*self.history, command[ARM_COLUMNS]])
        peaks = np.array([np.abs(np.diff(path, n=k, axis=0)[-1]).max() / .004**k
                          for k in (1, 2, 3)])
        for value, (name, limit) in zip(peaks, LIMITS.items()):
            if value > limit + 1e-6:
                raise ValueError(f'Actual command {name} {value} exceeds {limit}')
        self.history = [row.copy() for row in path[-3:]]
        self.peaks = np.maximum(self.peaks, peaks)
        self.count += 1

    def report(self):
        return dict(schema='ras-common-command-limits/1', commands=self.count,
                    command_period_s=.004, limits=dict(LIMITS),
                    peaks=dict(zip(LIMITS, self.peaks.tolist())),
                    method='finite differences of actual 4ms encoder commands',
                    continuous_planner_bound_claim=False)


def validate_dense_commands(dense, times, indices, home):
    dense, times, indices = (np.asarray(value) for value in (dense, times, indices))
    if (dense.ndim != 2 or dense.shape[1] != 14 or len(dense) == 0
            or len(dense) % 15 or not np.isfinite(dense).all()):
        raise ValueError('Invalid dense 15-tick command trace')
    n = len(dense) // 15
    if (times.shape != (len(dense),) or not np.isfinite(times).all()
            or not np.allclose(times, np.arange(len(dense)) * .004, atol=1e-9, rtol=0)
            or not np.array_equal(indices, np.arange(n) * 15)):
        raise ValueError('Actual 250Hz/60ms clock mismatch')
    commands = dense
    monitor = CommandLimits(home)
    for command in commands:
        monitor.check(command)
    return dict(monitor.report(), physics_ticks=len(dense), physics_period_s=.004)


def physical_reference(encoder, actual_usd):
    encoder, actual_usd = np.asarray(encoder), np.asarray(actual_usd)
    if (encoder.ndim != 2 or encoder.shape[1] != 14
            or actual_usd.shape != (len(encoder), 12)
            or not np.isfinite(encoder).all() or not np.isfinite(actual_usd).all()):
        raise ValueError('Invalid actual physical reference trace')
    result = encoder.copy()
    result[:, ARM_COLUMNS] = actual_usd
    return result
