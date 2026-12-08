"""Apply predeclared optical geometry gates after a fresh frozen-model capture."""
import json
import importlib.util
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from check_board_relocation import ROOT, CHECKER, sha


def main():
    base=ROOT/'full-calibration-01';solve=base/'solve1';validation=base/'validation2'
    contract=json.loads((base/'contract.json').read_text())
    frozen=json.loads((solve/'freeze.json').read_text())
    if frozen['calibration_sha256']!=sha(solve/'calibration.json'):raise ValueError('Frozen calibration changed')
    run=json.loads((validation/'result.json').read_text())
    score=json.loads((validation/'frozen-score.json').read_text())
    sp=importlib.util.spec_from_file_location('checker',CHECKER);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    sol=m.Solve(solve);gates=contract['acceptance'];arms={};fail=[]
    if not frozen.get('success') or not sol.cal.get('success'):fail.append('solver unsuccessful')
    if score['source_calibration_sha256']!=frozen['calibration_sha256']:fail.append('scoring model differs from freeze')
    if run['status']!='completed':fail.append('fresh validation capture incomplete')
    for side in ('left','right'):
        reference=sol.reference(side)
        coverage={split:len({r['case_group'] for r in rows if r['role']==side})
                  for split,rows in [('train',sol.task['wrist']),('holdout',sol.task['holdout']['wrist'])]}
        if coverage['train']<gates['min_train_poses_per_arm']:fail.append(side+':training coverage')
        if coverage['holdout']<gates['min_holdout_poses_per_arm']:fail.append(side+':holdout coverage')
        if not np.isfinite(reference['rms']) or reference['rms']>gates['holdout_export_rms_px']:fail.append(side+':original holdout RMS')
        if not np.isfinite(reference['worst']) or reference['worst']>gates['holdout_worst_pose_px']:fail.append(side+':original holdout worst pose')
        views=[v for v in score['views'] if v['side']==side]
        rows=[];ss=0.;n=0;pe=[];te=[];re=[]
        for v in views:
            if abs(v['feedback_frame_offset_ms'])>100:fail.append(v['id']+':stale image feedback pairing')
            for name,digest in v['source_hashes'].items():
                if sha(Path(name))!=digest:fail.append(v['id']+':changed scoring source')
            camera_meta=json.loads((validation/v['id']/'result.json').read_text())['cameras']
            if any(c['capture_time_ns']<=frozen['frozen_at_unix_s']*1e9 for c in camera_meta.values()):
                fail.append(v['id']+': capture predates model freeze')
            pred=sol.camera(side,v['measured_q_rad'])
            if set(v['comparison']['boards'])!={'A','B'}:fail.append(v['id']+': two accepted boards required')
            for b,d in v['comparison']['boards'].items():
                ss+=d['corners']*d['board_fixed_px']**2;n+=d['corners'];pe.append(d['board_fixed_px'])
                obs=v['wrist_detections'][b]
                measured=sol.boards[b]@np.linalg.inv(np.array(obs['T_camera_board']))
                t=float(np.linalg.norm(measured[:3,3]-pred[:3,3])*1000)
                r=float(np.degrees(Rotation.from_matrix(pred[:3,:3].T@measured[:3,:3]).magnitude()))
                te.append(t);re.append(r)
                rows.append(dict(id=v['id'],board=b,rms_px=d['board_fixed_px'],corners=d['corners'],
                                 head_anchored_px=d['head_anchored_px'],translation_mm=t,rotation_deg=r))
        metrics=dict(poses=len(views),corners=n,rms_px=float(np.sqrt(ss/n)) if n else None,
                     worst_board_pose_px=max(pe) if pe else None,
                     translation_rms_mm=float(np.sqrt(np.mean(np.square(te)))) if te else None,
                     rotation_rms_deg=float(np.sqrt(np.mean(np.square(re)))) if re else None)
        checks=dict(six_poses=len(views)==6,
                    rms=bool(n and metrics['rms_px']<=gates['holdout_export_rms_px']),
                    worst=bool(pe and max(pe)<=gates['holdout_worst_pose_px']),
                    translation=bool(te and metrics['translation_rms_mm']<=gates['holdout_translation_mm']),
                    rotation=bool(re and metrics['rotation_rms_deg']<=gates['holdout_rotation_deg']))
        fail += [side+':'+k for k,v in checks.items() if not v]
        arms[side]=dict(metrics=metrics,checks=checks,observations=rows,original_holdout=reference,coverage=coverage)
    if sol.head['solver_result']['rms_px']>gates['head_rms_px']:fail.append('head reprojection gate')
    report=dict(accepted=not fail,scope='optical geometric calibration only; no physical task success claim',
                calibration_sha256=frozen['calibration_sha256'],validation_sha256=sha(validation/'frozen-score.json'),
                thresholds=gates,arms=arms,failures=fail,
                limitations=['head intrinsics are factory values, not refitted',
                             'PnP translation/rotation use known board dimensions; independent metrology not performed',
                             'motor firmware zero offsets and controller dynamics unchanged',
                             'no independent tool-marker/nonregression test',
                             'no model inference or task-success validation'])
    with (base/'acceptance.json').open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if fail:raise SystemExit(2)


if __name__=='__main__':main()
