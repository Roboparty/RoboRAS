"""Keep render readback and the observed physical state on the same frame."""
from numbers import Integral

import numpy as np


CV_TO_GL = np.diag([1., -1., -1., 1.])
POSE_ATOL = 5e-5
MAX_CAPTURE_ATTEMPTS = 5


class CaptureSyncError(RuntimeError):
    pass


def pose_error(world_from_cv, rtx_view):
    expected = np.linalg.inv(np.asarray(world_from_cv, dtype=float) @ CV_TO_GL).T
    view = np.asarray(rtx_view, dtype=float).reshape(4, 4)
    if not np.isfinite(expected).all() or not np.isfinite(view).all():
        return float('inf')
    return float(np.max(np.abs(view - expected)))


def take_matching_frames(expected, prior, render, max_attempts=MAX_CAPTURE_ATTEMPTS):
    for attempt in range(1, max_attempts + 1):
        frames = render()
        failures = []
        for name, world in expected.items():
            frame_number, view, _ = frames[name]
            if not isinstance(frame_number, Integral) or frame_number <= prior[name]:
                failures.append(f'{name} render did not advance ({frame_number} <= {prior[name]})')
            error = pose_error(world, view)
            if error > POSE_ATOL:
                failures.append(f'{name} pose error {error:.6g}')
        if not failures:
            return frames, attempt
    raise CaptureSyncError(f'{max_attempts} attempts: ' + '; '.join(failures))


def audit_calibration(rows, cameras):
    prior = dict.fromkeys(cameras, -1)
    retry_observations, peak_error = 0, 0.
    for row in rows:
        attempts = row.get('capture_attempts')
        if type(attempts) is not int or not 1 <= attempts <= MAX_CAPTURE_ATTEMPTS:
            raise CaptureSyncError('Missing or invalid render attempt readback')
        retry_observations += attempts > 1
        for name in cameras:
            record = row['cameras'][name]
            frame_number = record.get('render_frame_number')
            if type(frame_number) is not int or frame_number <= prior[name]:
                raise CaptureSyncError(f'{row["time_s"]:.3f}s {name}: render did not advance')
            error = pose_error(record['world_from_cv'], record['rtx_view'])
            if error > POSE_ATOL:
                raise CaptureSyncError(f'{row["time_s"]:.3f}s {name}: render pose error {error:.6g}')
            prior[name] = frame_number
            peak_error = max(peak_error, error)
    return dict(views_verified=len(rows) * len(prior), retry_observations=retry_observations,
                peak_pose_matrix_error=peak_error)
