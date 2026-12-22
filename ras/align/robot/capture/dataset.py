"""Offline consumers for opt-in live capture; historical acceptance is unchanged."""
from ras.core.compat import schema_id as _schema_id
from pathlib import Path

import cv2
import numpy as np

from ..detect import detect_board, detect_markers
from ..io import write
from .protocol import validate_capture


def readback_contract(row):
    return {k: row[k] for k in ('side', 'q_rad', 'gripper_mm', 'monotonic_s', 'source', 'independent')}


def enrich_capture(record, folder, spec=None):
    for frame in record['frames']:
        image = cv2.imread(str(folder / frame['image']))
        if image is None:
            raise OSError('采集 RGB 不可读')
        camera = frame['camera']
        gates = dict(min_charuco_corners=12, max_rms_px=1.5,
                     allow_board_marker_fallback=False, require_pose=True)
        boards = {name: detect_board(image, name, spec, K=camera['K'], D=camera['D'], gates=gates)
                  for name in ('A', 'B')}
        markers = detect_markers(image, spec, K=camera['K'], D=camera['D'], gates=gates)
        frame['detection'] = dict(boards=boards, markers=markers.get('markers', {}),
                                  duplicate_ids=markers.get('duplicate_ids', []))
        # Detection quality is a diagnostic; never a capture admission gate.


def export_solver_inputs(records, cases, output, freeze_sha256, plan):
    points, pixels, camera = [], [], None
    transforms = plan.get('boards', {'A': {'T_world_board': np.eye(4).tolist()}})
    head_role = plan.get('camera_roles', {}).get('head', 'head')
    for record in records:
        if record['split'] not in ('train', 'fit'):
            continue
        head = next((frame for frame in record['frames'] if frame['role'] == head_role), None)
        if head is None:
            continue
        for name, board in head['detection']['boards'].items():
            if name not in transforms or board.get('T_camera_board') is None:
                continue
            obj = np.asarray(board['object_points_m'])
            if len(obj) < 6:
                continue
            T = np.asarray(transforms[name]['T_world_board'])
            world = obj @ T[:3, :3].T + T[:3, 3]
            points.extend(world.tolist())
            pixels.extend(board['image_points_px'])
            camera = head['camera']
    if camera is not None:
        write(output / 'head_pnp.json', dict(mode='head_pnp', points_world_m=points,
            image_points_px=pixels, K=camera['K'], D=camera['D'], resolution=camera['resolution'],
            freeze_sha256=freeze_sha256, source='capture.json', fitted_split='train',
            world_frame='plan.boards transforms; default board A printed pattern origin'))
    else:
        write(output / 'head_pnp_unavailable.json', dict(reason='训练头部帧没有可求解的已注册板，保留全部原图'))
    write(output / 'evaluation.json', dict(policy='capture_readability', freeze_sha256=freeze_sha256,
        source_capture='capture.json', expected_cases=[dict(case_id=c['id'], arm=c['side'], split=c['split']) for c in cases],
        cases=[dict(case_id=r['case_id'], arm=r['side'], split=r['split'], status='completed',
                    record=f"snapshots/{r['case_id']}/record.json") for r in records]))


def check_dataset(data, base_dir):
    """Actually decode files; check sampled finite feedback and frozen scope.

    This is data-chain validation, not calibration adoption/accuracy evidence.
    Existing strict validate_capture diagnostics remain warnings in this policy.
    """
    base = Path(base_dir).resolve()
    records = data.get('records', [])
    expected = data.get('expected_cases', [])
    identifiers = [str(c['id']) for c in expected]
    actual_ids = [str(r['case_id']) for r in records]
    errors, diagnostics = [], []
    if not identifiers or len(identifiers) != len(set(identifiers)) or sorted(identifiers) != sorted(actual_ids):
        errors.append('原定案例范围不完整或重复')
    required_roles = tuple(data.get('required_roles', ('head', 'left', 'right')))
    if not required_roles or len(required_roles) != len(set(required_roles)):
        raise ValueError('required_roles 必须非空且唯一')
    expected_by_id = {str(c['id']): c for c in expected}
    for record in records:
        cid = str(record['case_id'])
        contract = expected_by_id.get(cid, {})
        if record.get('split') != contract.get('split') or record.get('side') != contract.get('side'):
            errors.append(cid + ':冻结身份不一致')
        folder = (base / record.get('directory', f'snapshots/{cid}')).resolve()
        if not folder.is_relative_to(base):
            errors.append(cid + ':记录路径越界')
            continue
        if len(record.get('frames', [])) != len(required_roles) or {f['role'] for f in record.get('frames', [])} != set(required_roles):
            errors.append(cid + (':三路图像缺失或重复' if required_roles == ('head', 'left', 'right') else ':配置图像缺失或重复'))
        for frame in record.get('frames', []):
            path = (folder / frame['image']).resolve()
            if not path.is_relative_to(folder) or cv2.imread(str(path)) is None:
                errors.append(cid + ':RGB 不可读')
            if frame.get('depth'):
                path = (folder / frame['depth']).resolve()
                if not path.is_relative_to(folder) or cv2.imread(str(path), cv2.IMREAD_UNCHANGED) is None:
                    errors.append(cid + ':深度不可读')
            if not np.isfinite([frame['monotonic_s'], frame['camera_timestamp_ms']]).all():
                errors.append(cid + ':帧时标无效')
        feedback = record.get('feedback', [])
        if len(feedback) < 2 or any(len(r['q_rad']) != len(contract.get('q_rad', [0.] * 6)) or not np.isfinite(r['q_rad'] + [r['gripper_mm'], r['monotonic_s']]).all() for r in feedback):
            errors.append(cid + ':实际读回不可读')
        try:
            report = validate_capture(record, gates={'required_roles': required_roles})
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(cid + ':采集记录结构无效')
            report = {'reasons': ['invalid_capture:' + str(exc)]}
        diagnostics.append(dict(case_id=cid, warnings=report['reasons']))
    return dict(schema='ras/capture-check/1', policy='capture_readability',
                accepted=not errors, chain_accepted=not errors, calibration_accepted=False,
                deployed=False, hardware_executed=bool(data.get('hardware_executed')),
                expected_case_count=len(expected), observed_case_count=len(records),
                errors=errors, diagnostics=diagnostics,
                acceptance_scope='原定范围的数据完整可读；不代表标定精度或采纳')
