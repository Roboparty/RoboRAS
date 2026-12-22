"""Immutable acquisition identities and chronological approach metadata."""
from copy import deepcopy
from hashlib import sha256
import numpy as np


def timestamp(record):
    times = [f['monotonic_s'] for f in record.get('frames', [])
             if f.get('monotonic_s') is not None]
    times += [f['monotonic_s'] for f in record.get('feedback', [])
              if f.get('monotonic_s') is not None]
    if times:
        return min(times)
    ns = record.get('timestamp_ns', record.get('monotonic_ns'))
    return None if ns is None else ns * 1e-9


def namespace(root, record):
    # Session names alone need not be globally unique across archived roots.
    return str(record.get('session_id', 'capture')) + ':' + sha256(str(root).encode()).hexdigest()[:12]


def annotate(records, *, namespace_cases=False):
    """Return copies; directions use acquisition history, never image residuals.

    Repeated poses retain their physical pose_id and split across sessions.
    A duplicate within a single session remains an error.
    """
    result, sessions, seen = [], {}, set()
    for root, original in records:
        r = deepcopy(original)
        ns = namespace(root, r)
        identity = (ns if namespace_cases else '', r['case_id'])
        if identity in seen:
            raise ValueError('duplicate capture case identity across roots: ' + r['case_id'])
        seen.add(identity)
        r['source_case_id'] = r['case_id']
        r['capture_namespace'] = ns
        r['source_root'] = str(root)
        if namespace_cases:
            r['case_id'] = ns + '/' + r['case_id']
        r['timestamp_s'] = timestamp(r)
        # Installation is shared by train and holdout in an acquisition run.
        r['camera_session'] = ns
        sessions.setdefault((ns, r.get('side')), []).append(r)
        result.append((root, r))
    for rows in sessions.values():
        rows.sort(key=lambda r: (r['timestamp_s'] is None, r['timestamp_s'] or 0))
        previous = None
        for r in rows:
            feedback = [f['q_rad'] for f in r.get('feedback', [])
                        if f.get('q_rad') is not None and f.get('side', r.get('side')) == r.get('side')]
            q = np.mean(feedback, axis=0) if feedback else None
            r['feedback_mean_q_rad'] = None if q is None else q.tolist()
            r['motion_direction'] = (np.sign(q - previous).astype(int).tolist()
                                      if q is not None and previous is not None else [0]*6)
            r['motion_direction_source'] = 'chronological_same_acquisition_feedback; first=unknown_zero'
            if q is not None:
                previous = q
    return result


def row_metadata(record):
    keys = ('source_case_id', 'source_root', 'capture_namespace', 'camera_session',
            'timestamp_s', 'timestamp_ns', 'monotonic_ns', 'requested_q_rad',
            'feedback', 'feedback_mean_q_rad', 'independent_final_readback',
            'motion_direction', 'motion_direction_source')
    return {k: deepcopy(record[k]) for k in keys if k in record}
