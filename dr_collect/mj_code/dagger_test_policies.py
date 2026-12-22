"""Prepare test-only policy commands from a clean train reference; never move a simulator actor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np
from eval_protocol import physical_to_semantic

def build(pair):
    src,out=map(Path,pair)
    from run_r6_mujoco import install_reach_planner
    install_reach_planner()
    from pxr import Usd
    from recovery_mvp import LivePlanner
    from package_runtime import PackageRuntime
    from joint_coordinates import JointCoordinates
    from spec_physics import PKG
    from eval_protocol import clone_case_for_work
    meta=json.loads((src/'case.json').read_text())
    assert meta['split']=='train' and json.loads((src/'episode/task_success.json').read_text())['succeeded']
    seed=meta['seed']
    case=out/f'build-{seed}'/'case'
    if case.exists(): raise FileExistsError(case)
    clone_case_for_work(src,case,PKG)
    (case/'episode').mkdir()
    with np.load(src/'episode/raw_physics.npz') as z,np.load(src/'episode/poses.npz') as poses:
        cmd=z['action_qpos_target']
        raw_idx=int(np.flatnonzero(z['object_index']==1)[0])
        idx=(raw_idx+14)//15*15
        start=cmd[idx-1].copy()
        pose=poses['bottle_mats'][idx//15,1].copy()
        prefix=cmd[14:idx:15].copy()
        # A 60-ms held waypoint near the wrist pitch limit can produce a small
        # speed100 servo overshoot, even when the clean 4-ms source stays legal.
        coord=json.loads((src/'episode/joint_coordinates.json').read_text())
        for col,arm in ((4,'left'),(11,'right')):
            lo,hi=coord[arm]['semantic_limits_rad'][4]
            prefix[:,col]=np.clip(prefix[:,col],lo+.008,hi-.008)
        labels=list(prefix)
    scene=json.loads((case/'scene.json').read_text())
    p=json.loads((case/'plan.json').read_text())['objects'][1]
    side=p['arm']
    ai=0 if side=='left' else 1
    axis=np.asarray(p['planned_approach_direction_world'])
    lat=np.cross([0.,0.,1.],axis)
    delta=.035*lat/np.linalg.norm(lat)
    stage=Usd.Stage.Open(str(case/'scene.usda'))
    stage.SetEditTarget(stage.GetSessionLayer())
    runtime=PackageRuntime(stage,PKG/'scene',allow_unaccepted=True)
    from calib_dr16_r6 import CalibDR16
    rec=json.loads((case/'calibration_dr16.json').read_text())
    dr=CalibDR16(PKG/'config/dr_main5_config.json',rec['group'])
    if dr.config_sha256!=rec['config_sha256']: raise ValueError('G5 calibration changed')
    dr.apply_model(runtime,rec)
    dr.verify(stage,runtime,rec)
    coordinates=JointCoordinates.from_runtime(stage,runtime,side)
    planner=LivePlanner(case,scene['objects'][1],p,coordinates)
    _,segs=planner.replan_from_state(start,pose,'partial_oracle_bias',delta)
    cmd=start.copy()
    suffix=[]
    sl=slice(ai*7,ai*7+6)
    for seg in segs:
        if seg['kind']=='fixed':
            for q in seg['qs']:
                # At MOVEJ60, spread the biased approach over twice as many ticks.
                # A wrist camera can then observe gradual deflection before the next 60 ms action.
                mid=cmd.copy()
                mid[sl]=(q+cmd[sl])*.5
                suffix.append(mid)
                cmd[sl]=q
                cmd[ai*7+6]=seg['w']
                suffix.append(cmd.copy())
        elif seg['phase']=='close':
            cmd[sl]=seg['target_q6']
            for width in np.linspace(cmd[ai*7+6],0.0,76)[1:]:
                cmd[ai*7+6]=width
                suffix.append(cmd.copy())
            suffix.extend(cmd.copy() for _ in range(150))
            break
        else: raise ValueError('unexpected biased entry '+seg['phase'])
    labels.extend(suffix[14::15])
    labels=np.stack([physical_to_semantic(x) for x in labels])
    path=out/f'{seed}.npz'
    np.savez(path,commands=labels,seed=seed,start_frame=idx//15,offset_world_m=delta)
    return dict(seed=seed,source=str(src),commands=str(path),start_frame=idx//15,offset_m=delta.tolist())

class PartialOracle:
    def __init__(self,weights): self.root=Path(weights)
    def reset(self,req):
        with np.load(self.root/f"{req['seed']}.npz") as z:
            assert int(z['seed'])==req['seed']
            self.commands=z['commands'].copy()
            return dict(mode='partial_oracle',seed=req['seed'],offset_m=z['offset_world_m'].tolist())
    def predict(self,obs):
        k=int(obs['control_tick'])
        return self.commands[min(k,len(self.commands)-1):min(k,len(self.commands)-1)+1]

def factory(weights,device=None): return PartialOracle(weights)

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(a.workers) as ex:
        rows=list(ex.map(build,[(s,str(a.out)) for s in json.loads(a.cases.read_text())]))
    (a.out/'oracle_index.json').write_text(json.dumps(rows,indent=2))
    print('references:',len(rows),'index:',a.out/'oracle_index.json')

