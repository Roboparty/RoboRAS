"""Score new stationary captures using frozen geometry and measured joint feedback."""
import argparse
import importlib.util
import json
from pathlib import Path
import cv2
import numpy as np
from ras.align.robot.detect import detect_board
from check_board_relocation import ROOT, CHECKER, sha
SOLVE=ROOT/'full-calibration-01/solve1'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('capture',type=Path);args=ap.parse_args()
    spec=importlib.util.spec_from_file_location('checker',CHECKER)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);sol=m.Solve(SOLVE)
    run=json.loads((args.capture/'result.json').read_text())
    result=dict(accepted=False,robot_parameters_fitted=False,
                source_calibration_sha256=sha(SOLVE/'calibration.json'),
                run_status=run['status'],attempted_captures=run['completed_captures'],views=[])
    gates=dict(min_charuco_corners=12,max_rms_px=1.5,require_pose=True,allow_board_marker_fallback=False)
    for row in run['completed_captures']:
        p=args.capture/row['id'];side=row['side']
        cams=json.loads((p/'result.json').read_text())['cameras']
        feedback=json.loads((p/'synchronized_feedback.json').read_text())
        near=min(feedback,key=lambda r:abs(r['wall_ns']-cams[side]['capture_time_ns']))
        q=near['feedback'][side]['q_rad']
        h=cv2.imread(str(p/cams['head']['image']));w=cv2.imread(str(p/cams[side]['image']))
        hd={b:detect_board(h,b,None,K=cams['head']['K'],D=cams['head']['D'],gates=gates,
                           prior=dict(rule='lower_group_is_first')) for b in ('A','B')}
        hb={b:d['T_camera_board'] for b,d in hd.items() if d.get('accepted') and d.get('T_camera_board') is not None}
        boards={b:dict(T_world_board=(sol.T_world_head@np.array(T)).tolist()) for b,T in hb.items()}
        C=sol.camera(side,q);K,D=sol.intrinsics(side,cams[side]['K'])
        ds={b:detect_board(w,b,None,K=K,D=D,gates=gates,prior=dict(boards=boards,T_world_camera=C.tolist())) for b in hb}
        obs={b:(d['object_points_m'],d['image_points_px']) for b,d in ds.items() if d.get('accepted')}
        ev=m.evaluate_view(sol,side,q,dict(K=cams[side]['K'],boards=obs),hb,m.DEFAULT_LIMITS)
        result['views'].append(dict(id=row['id'],side=side,measured_q_rad=q,
                                  feedback_frame_offset_ms=(near['wall_ns']-cams[side]['capture_time_ns'])/1e6,
                                  head_detections=hd,wrist_detections=ds,comparison=ev,
                                  source_hashes={str(f):sha(f) for f in [p/'result.json',p/'synchronized_feedback.json',
                                                                    p/cams['head']['image'],p/cams[side]['image']]}))
        for b,(obj,uv) in obs.items():
            predicted=m.project(np.linalg.inv(C)@np.array(boards[b]['T_world_board']),obj,K,D)
            for a,z in zip(uv,predicted):
                if not np.isfinite(z).all():continue
                a,z=tuple(np.rint(a).astype(int)),tuple(np.rint(z).astype(int))
                cv2.circle(w,a,3,(255,255,0),1);cv2.drawMarker(w,z,(255,0,255),cv2.MARKER_CROSS,7,1)
                cv2.line(w,a,z,(100,100,100),1)
        cv2.imwrite(str(p/'frozen-projection.jpg'),w)
    destination=args.capture/'frozen-score.json'
    with destination.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps([dict(id=r['id'],side=r['side'],comparison=r['comparison']) for r in result['views']],indent=2))


if __name__=='__main__':main()
