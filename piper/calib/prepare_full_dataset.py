"""Offline detection/archive preparation. No robot access; measured q only."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import cv2
import numpy as np
from ras.align.robot.detect import detect_board
from ras.align.robot.solve import solve_task
from ras.align.robot.capture.prepare_layered import prepare_layered
from check_board_relocation import ROOT, SOLVE, CHECKER, sha

BASE=ROOT/'full-calibration-01'
PLAN=ROOT/'full-plan-03/plan.json'


def write(path,data):
    with path.open('x') as f:json.dump(data,f,ensure_ascii=False,indent=1)


def checker():
    sp=importlib.util.spec_from_file_location('frozen_checker',CHECKER)
    m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    return m.Solve(SOLVE)


def prepare_round(name):
    mapping=BASE/'session-map.json'
    source=BASE/(json.loads(mapping.read_text()).get(name,name) if mapping.exists() else name)
    out=BASE/('dataset-'+name);out.mkdir(exist_ok=True)
    plan=json.loads(PLAN.read_text());sol=checker()
    gates=dict(min_charuco_corners=12,max_rms_px=1.5,require_pose=True,allow_board_marker_fallback=False)
    records=[];missing=[]
    for side in ('left','right'):
        for row in plan['arms'][side]['selected']:
            p=source/row['id'];cached=out/(row['id']+'.json')
            if not (p/'synchronized_feedback.json').is_file():
                missing.append(dict(id=row['id'],reason='capture incomplete'));continue
            if cached.exists():
                records.append(json.loads(cached.read_text()));continue
            cams=json.loads((p/'result.json').read_text())['cameras']
            samples=json.loads((p/'synchronized_feedback.json').read_text())
            near=min(samples,key=lambda x:abs(x['wall_ns']-cams[side]['capture_time_ns']))
            offset=abs(near['wall_ns']-cams[side]['capture_time_ns'])/1e6
            if offset>100:raise ValueError('Missing adjacent feedback '+row['id'])
            q=near['feedback'][side]['q_rad'];predicted=sol.camera(side,q)
            images={s:cv2.imread(str(p/cams[s]['image'])) for s in ('head',side)}
            for role in images:
                if sha(p/cams[role]['image'])!=cams[role]['image_sha256']:raise ValueError('Image hash mismatch')
            head={b:detect_board(images['head'],b,None,K=cams['head']['K'],D=cams['head']['D'],
                                gates=gates,prior=dict(rule='lower_group_is_first')) for b in ('A','B')}
            boards={b:dict(T_world_board=(sol.T_world_head@np.array(d['T_camera_board'])).tolist())
                    for b,d in head.items() if d.get('accepted') and d.get('T_camera_board') is not None}
            wrist={b:detect_board(images[side],b,None,K=cams[side]['K'],D=cams[side]['D'],gates=gates,
                                 prior=dict(boards=boards,T_world_camera=predicted.tolist())) for b in boards}
            frames=[]
            for role,detections in (('head',head),(side,wrist)):
                c=cams[role];n=min(samples,key=lambda x:abs(x['wall_ns']-c['capture_time_ns']))
                mono=n['feedback'][side]['read_monotonic_ns']/1e9+(c['capture_time_ns']-n['wall_ns'])/1e9
                frames.append(dict(role=role,image=str((p/c['image']).resolve()),image_sha256=c['image_sha256'],
                                   camera=dict(K=c['K'],D=c['D'],resolution=c['resolution'],usb_serial=c['usb_serial'],sdk_serial=c['sdk_serial']),
                                   monotonic_s=mono,capture_time_ns=c['capture_time_ns'],detection=dict(boards=detections)))
            rec=dict(case_id=row['id'],pose_id=row['id'],side=side,split=row['split'],session_id=name,
                     board_B_session=name,requested_q_rad=row['q_rad'],
                     feedback=[dict(side=side,q_rad=q,independent=True,source='independent_socketcan',
                                    monotonic_s=near['feedback'][side]['read_monotonic_ns']/1e9)],
                     feedback_image_offset_ms=offset,frames=frames,
                     raw_sources={str(f):sha(f) for f in [p/'result.json',p/'synchronized_feedback.json']})
            write(cached,rec);records.append(rec)
            print(name,row['id'],row['split'],{b:(bool(d.get('accepted')),len(d.get('image_points_px',[]))) for b,d in wrist.items()},flush=True)
    if not missing:
        run=json.loads((source/'result.json').read_text())
        if run['status']!='completed':raise ValueError('Cannot finalize failed acquisition')
        if not (out/'capture.json').exists():
            write(out/'capture.json',dict(schema='intact/ras-capture-adapter/1',records=records,
                                         raw_run=str(source),raw_result_sha256=sha(source/'result.json')))
            write(out/'plan.json',dict(plan,source_plan_sha256=sha(PLAN)))
    print(json.dumps(dict(round=name,prepared=len(records),missing=len(missing)),ensure_ascii=False),flush=True)
    return out,records,missing


def finalize():
    roots=[];records=[]
    for name in ('round1','round2'):
        root,rows,missing=prepare_round(name)
        if missing:raise ValueError('Capture is incomplete '+name)
        roots.append(root);records+=rows
    folder=BASE/'solve1';folder.mkdir(exist_ok=False)
    pts=[];uv=[];K=None;D=None;head_sources=[]
    for r in records:
        if r['split']!='train':continue
        f=next(f for f in r['frames'] if f['role']=='head');a=f['detection']['boards']['A']
        if not a.get('accepted'):continue
        if K is not None and K!=f['camera']['K']:raise ValueError('Head intrinsics changed')
        K,D=f['camera']['K'],f['camera']['D'];pts+=a['object_points_m'];uv+=a['image_points_px']
        head_sources.append(dict(session=r['session_id'],pose_id=r['pose_id']))
    inp=dict(mode='head_pnp',points_world_m=pts,image_points_px=uv,K=K,D=D,
             world_frame='current board A pattern',source_split='train',sources=head_sources)
    write(folder/'head-input.json',inp)
    head=solve_task(inp)
    write(folder/'head.json',dict(schema='ras/calibration/1',mode='head_pnp',accepted=False,deployed=False,
                                 solver_result=head,source_sha256=sha(folder/'head-input.json'),cameras=dict(head=dict(K=K,D=D))))
    baseline=json.loads((SOLVE/'nominal-baseline.json').read_text())
    oldhead=np.array(json.loads((SOLVE/'head.json').read_text())['solver_result']['T_world_camera'])
    newhead=np.array(head['T_world_camera']);M=newhead@np.linalg.inv(oldhead)
    for side,arm in baseline['baseline']['arms'].items():arm['base']=(M@np.array(arm['base'])).tolist()
    baseline['boards']={b:(M@np.array(v['T_world_board'])).tolist() for b,v in json.loads(PLAN.read_text())['boards'].items()}
    write(folder/'nominal-baseline.json',baseline)
    write(folder/'baseline-initialization.json',dict(source=str(SOLVE/'nominal-baseline.json'),T_new_old=M.tolist(),
                                                    note='Initialization only. Base/mount/kinematic corrections are selected and refitted on fresh training data.'))
    cfg=json.loads(Path('/home/piper/xhy/recal-paper-map-20261125/scripts/paper-error-model.json').read_text())
    cfg['requested_q']=False
    write(folder/'error-model.json',cfg)
    task=prepare_layered(roots,[],folder/'nominal-baseline.json',folder/'task.json',head_calibration=folder/'head.json',error_model=cfg)
    coverage={}
    for side in ('left','right'):
        coverage[side]={split:len({r['case_group'] for r in rows if r['role']==side})
                        for split,rows in [('train',task['wrist']),('holdout',task['holdout']['wrist'])]}
    write(folder/'coverage.json',dict(poses=coverage,observations=task['wrist_observation_coverage'],missing=task['missing']))
    if task['missing'] or any(v['train']<36 or v['holdout']<12 for v in coverage.values()):
        raise ValueError('Insufficient detection coverage; retain all failures and supplement before solving')
    print(json.dumps(dict(ready=True,head_rms_px=head['rms_px'],coverage=coverage,task=str(folder/'task.json')),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--round',choices=('round1','round2'));ap.add_argument('--finalize',action='store_true');a=ap.parse_args()
    if a.finalize:finalize()
    elif a.round:prepare_round(a.round)
    else:ap.error('Select --round or --finalize')
