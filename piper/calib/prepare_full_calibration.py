"""Offline full-calibration pose planning; historical geometry is planning initialization only."""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
from ras.align.robot.detect import detect_board
from ras.align.robot.capture.autoplan import AutoPlanConfig, SphereClearance, VisibilityModel
from ras.align.robot.capture.planning import PlanningGates, check_path
from robot.controller.piper.joint_limits import sdk_joint_bounds

from check_board_relocation import ROOT, SOLVE, CHECKER, sha


def main():
    out = ROOT / 'full-plan-03'
    out.mkdir(exist_ok=False)
    modspec = importlib.util.spec_from_file_location('checker', CHECKER)
    m = importlib.util.module_from_spec(modspec)
    modspec.loader.exec_module(m)
    sol = m.Solve(SOLVE)
    source = Path('/home/piper/xhy/geom-recal-20261127/plan.json')
    old = json.loads(source.read_text())
    cp = ROOT / 'full-preflight-01'
    cams = json.loads((cp / 'result.json').read_text())['cameras']
    head = cv2.imread(str(cp / cams['head']['image']))
    gates = PlanningGates(**old['gates'])
    cfg = AutoPlanConfig(**old['config'])
    det = {b: detect_board(head, b, None, K=cams['head']['K'], D=cams['head']['D'],
                         gates=dict(min_charuco_corners=12, max_rms_px=1.5, require_pose=True,
                                    allow_board_marker_fallback=False),
                         prior=dict(rule='lower_group_is_first')) for b in ('A', 'B')}
    if not all(d.get('accepted') and d.get('T_camera_board') is not None for d in det.values()):
        raise RuntimeError('Both head board detections required')
    boards = {b: dict(T_world_board=(sol.T_world_head @ np.array(d['T_camera_board'])).tolist())
              for b, d in det.items()}
    lower, upper = map(np.array, sdk_joint_bounds())
    zero = np.zeros(6)
    # Geometry FK incorporates the frozen joint/base/link corrections. Collision
    # spheres still approximate link shape; their approximations remain explicit.
    class Model:
        n = 6
        def __init__(self, side):
            self.side = side
            self.geom = sol.geometry[side]
            self.origins = self.geom.origins
            self.base = self.geom.predict([zero], sol.params[side])[1][0, 0]
            self.mount = self.geom.predict([zero], sol.params[side])[2] @ sol.session_offset[side]
        def frames(self, q):
            links = self.geom.predict(np.atleast_2d(q), sol.params[self.side])[1]
            return np.linalg.inv(self.base) @ links
    models = {s: Model(s) for s in ('left', 'right')}
    table = dict(normal=[0., 0., -1.], offset_m=0.)
    p = sol.T_world_head[:3, 3]
    obstacles = [dict(name='head_camera', lower_m=(p - [.06, .06, .06]).tolist(),
                      upper_m=(p + [.06, .06, .06]).tolist()),
                 dict(name='head_column', lower_m=(p - [.05, .05, .15]).tolist(),
                      upper_m=[float(p[0]+.05), float(p[1]+.05), 0.])]
    # Include the full 280 x 180 mm printed-board footprint, not only inner corners.
    for b, item in boards.items():
        T = np.array(item['T_world_board'])
        corners = np.array([[0, 0, 0], [.28, 0, 0], [0, .18, 0], [.28, .18, 0]])
        world = corners @ T[:3, :3].T + T[:3, 3]
        lo, hi = world.min(0)-.03, world.max(0)+.03
        hi[2] = max(hi[2], 0.)
        obstacles.append(dict(name='board_'+b+'_support', lower_m=lo.tolist(), upper_m=hi.tolist()))
    homes = {}
    for s, model in models.items():
        cl = SphereClearance(model, model.base, model.mount, table, [], cfg, gates)
        homes[s] = (cl.world_spheres(zero)[0], cl.radii)
    result = dict(schema='intact-full-calibration-plan/1', accepted=False,
                  hardware_executed=False, motion_sends=0, robot_parameters_fitted=False, planning_only_old_geometry=True,
                  source_hashes={str(f): sha(f) for f in [source, SOLVE/'task.json', SOLVE/'calibration.json',
                                                        SOLVE/'head.json', cp/'result.json', cp/'head.png']},
                  boards=boards, head_detections=det, obstacles=obstacles, table=table, required=dict(train_per_arm=36,holdout_per_arm=12,rounds=2),
                  safety=dict(lower_rad=lower.tolist(), upper_rad=upper.tolist()),
                  assumptions=['Head camera and bases unchanged; board positions updated from fresh head image',
                               'Table plane retained from old world; unseen obstacles require operator inspection',
                               'Sampled spheres, not continuous collision proof',
                               'Original planner ignores always-overlapping self pairs and retains home-distance gates; listed per arm',
                               'One arm moves at a time; other arm remains at measured zero'],
                  arms={})
    for side, model in models.items():
        cam = dict(K=cams[side]['K'], D=cams[side]['D'], image_size=cams[side]['resolution'])
        cam['K'], cam['D'] = sol.intrinsics(side, cam['K'])
        vis = VisibilityModel(cam, boards, old.get('targets'), cfg)
        cl = SphereClearance(model, model.base, model.mount, table, obstacles, cfg, gates,
                             home=zero, other=homes['right' if side=='left' else 'left'], bounds=(lower, upper))
        held = {r['source_case_id'] for r in sol.task['holdout']['wrist'] if r.get('side') == side}
        if not held:
            held = {r['source_case_id'] for r in sol.task['holdout']['wrist'] if '/'+side+'/' in r['key']}
        rows = [r for r in old['accepted'] if r['side']==side]
        known={r['id'] for r in rows}
        rows += [dict(r,split='historically_rejected') for r in old['rejected']
                 if r['side']==side and r['id'] not in known and r.get('q_rad')]
        rows.sort(key=lambda r: np.linalg.norm(r['q_rad']))
        evaluated = []
        for r in rows:
            q = np.array(r['q_rad'])
            legal = bool(np.isfinite(q).all() and np.all(q>=lower) and np.all(q<=upper))
            path = check_path(zero, q, cl.clearance, step_rad=gates.collision_step_rad) if legal else None
            count = vis.corners(np.array([sol.camera(side, q)]))[0].tolist()
            evaluated.append(dict(id=r['id'], q_rad=q.tolist(), source_split=r['split'],
                                  legal=legal, from_zero_path=path, to_zero_path=path,
                                  predicted_corners=dict(zip(('A','B'),count)),
                                  eligible=legal and path['safe'] and min(count)>=12))
        eligible = [r for r in evaluated if r['eligible']]
        rng=np.random.default_rng(20261204)
        seeds=[np.array(r['q_rad']) for r in eligible]
        for index in range(300):
            if len(eligible)>=52:break
            seed=seeds[index%len(seeds)]
            q=seed+rng.normal(0,.12,6)
            if np.any(q<lower+.01) or np.any(q>upper-.01):continue
            if min(np.linalg.norm(q-r['q_rad']) for r in eligible)<.20:continue
            count=vis.corners(np.array([sol.camera(side,q)]))[0].tolist()
            path=check_path(zero,q,cl.clearance,step_rad=gates.collision_step_rad)
            row=dict(id=f'{side}_new_{index:04d}',q_rad=q.tolist(),source_split='new_perturbation',
                     legal=True,from_zero_path=path,to_zero_path=path,
                     predicted_corners=dict(zip(('A','B'),count)),
                     eligible=path['safe'] and min(count)>=12)
            evaluated.append(row)
            if row['eligible']:eligible.append(row)
        # Reserve entire poses before collecting any new images. All replicates
        # retain this split. New holdout never enters fit or model selection.
        selected = []
        remaining = list(eligible)
        last = zero
        while remaining and len(selected)<48:
            remaining.sort(key=lambda r: np.linalg.norm(np.array(r['q_rad'])-last))
            chosen = None
            for r in remaining:
                edge = check_path(last, r['q_rad'], cl.clearance, step_rad=gates.collision_step_rad)
                if edge['safe']:
                    chosen = dict(r, previous_q_rad=last.tolist(), from_previous_path=edge, via_home=False)
                    break
            if chosen is None:
                r=remaining[0]
                chosen=dict(r, previous_q_rad=last.tolist(), from_previous_path=r['from_zero_path'], via_home=True)
            remaining=[r for r in remaining if r['id']!=chosen['id']]
            selected.append(chosen)
            last=np.array(chosen['q_rad'])
        # Distribute 12 unseen validation poses across the path, deterministic.
        test_indices=set(np.linspace(2,len(selected)-1,12).astype(int))
        for i,r in enumerate(selected):
            r['split']='holdout' if i in test_indices else 'train'
        result['arms'][side] = dict(evaluated=evaluated, selected=selected,
                                   ignored_self_pairs=sorted(cl.ignored),
                                   home_distance_gates=[dict(pair=list(k),required_m=v) for k,v in cl.relaxed.items()])
    result['selection_complete'] = all(len(a['selected'])==48 for a in result['arms'].values())
    (out/'plan.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({s: dict(total=len(a['evaluated']),selected=[r['id'] for r in a['selected']],
                            cases=[dict(id=r['id'],visible=r['predicted_corners'],safe=r['from_zero_path']['safe'],
                                        failures=r['from_zero_path']['failures'][:1]) for r in a['evaluated']])
                      for s,a in result['arms'].items()}, ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
