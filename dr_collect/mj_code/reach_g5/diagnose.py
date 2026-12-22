"""Replay failed TCP targets using each saved G5 USD and the calibrated encoder map."""
import concurrent.futures as cf
import json
from pathlib import Path
import re
import os
import numpy as np
from pxr import Usd
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from sampled_plan import joint_frame
import compose_r6_case as comp
from package_runtime import PackageRuntime
from joint_coordinates import JointCoordinates
from collections import Counter, defaultdict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ATT = ROOT / 'spec_G5/attempts'
def read(p): return json.loads(p.read_text())

def probe(path):
    row = read(path)
    case = path.parent/'case'
    point=np.fromstring(re.search(r'Unreachable \[([^\]]+)\]', row['reason'])[1],sep=' ')
    applied=read(case/'domain_randomization.json')['plan']['objects']
    st=Usd.Stage.Open(str(case/'scene.usda'))
    runtime=PackageRuntime(st, comp.R6_SCENE_DIR, allow_unaccepted=True)
    cd=comp.CDR.CalibDR16.from_env()
    cd.apply_model(runtime, cd.sample(row['seed']))
    best_arm=None
    for name,obj in applied.items():
        side=obj['arm']
        def frame(n):
            j=st.GetPrimAtPath(f'/World/Robots/{side}/Joints/{n}')
            return joint_frame(j,0)@np.linalg.inv(joint_frame(j,1))
        base=frame('fixed_base')
        xy=np.array(obj['xy_m'])
        u=xy-base[:2,3]; u/=np.linalg.norm(u)
        dist=np.linalg.norm(xy-u*.069-point[:2])
        if best_arm is None or dist<best_arm[0]: best_arm=(dist,side,name,base,u)
    dist,side,name,base,u=best_arm
    assert dist<.001,(dist,row)
    coord=JointCoordinates.from_runtime(st,runtime,side)
    lo,hi=coord.limits.T
    joints=[st.GetPrimAtPath(f'/World/Robots/{side}/Joints/joint{i}') for i in range(1,7)]
    t0=[joint_frame(j,0) for j in joints]; ti=[np.linalg.inv(joint_frame(j,1)) for j in joints]
    native=np.deg2rad([[j.GetAttribute(f'physics:{k}Limit').Get() for j in joints] for k in ('lower','upper')])
    tool=frame('joint6_to_gripper_base'); tip=np.eye(4);tip[2,3]=.1358;tool=tool@tip
    direction=np.r_[u,0.]; y=np.cross([0,0,1],direction); rot=np.column_stack((np.cross(y,direction),y,direction))
    rng=np.random.default_rng(row['seed']); seeds=[np.zeros(6),np.deg2rad([0,50,-65,0,25,0]),np.deg2rad([0,80,-50,0,55,0]), *rng.uniform(lo,hi,(12,6))]
    runs=[]
    yaw_probe=os.environ.get("YAW_PROBE")=="1"
    for length,yaw in ([(.046,y) for y in (15,-15,30,-30,45,-45,60,-60)] if yaw_probe else [(.069,0),(.045,0),(.035,0)]):
        spin=R.from_euler("z",yaw,degrees=True).as_matrix()
        aim=spin@rot
        goal=point+.069*direction-length*aim[:,2]
        def err(q):
            t=base.copy()
            for a,f,g in zip(coord.forward(q),t0,ti):
                z=np.eye(4);c,s=np.cos(a),np.sin(a);z[:2,:2]=[[c,-s],[s,c]];t=t@f@z@g
            t=t@tool
            return np.r_[8*(t[:3,3]-goal),R.from_matrix(aim@t[:3,:3].T).as_rotvec()]
        best=None; passed=False
        for num,q in enumerate(seeds):
            fit=least_squares(err,np.clip(q,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=120)
            p=np.linalg.norm(fit.fun[:3])/8; a=np.linalg.norm(fit.fun[3:]); q=fit.x
            ok=p<=.003 and a<=.035 and np.all(coord.forward(q)>=native[0]-1e-7) and np.all(coord.forward(q)<=native[1]+1e-7)
            if ok or best is None or fit.cost<best[0]:
                best=[fit.cost,p,a,np.flatnonzero(np.minimum(q-lo,hi-q)<1e-3).tolist(),num]
            if ok: passed=True;break
        runs.append(dict(length=length,yaw=yaw,passed=bool(passed),best=best))
    return dict(seed=row['seed'],slot=path.parent.name,arm=side,bottle=name,pregrasp=point.tolist(),runs=runs)

def main():
    groups=defaultdict(list); physics=[]; runtimes=Counter()
    for p in sorted(ATT.glob('*/outcome.json')):
        r=read(p); reason=r.get('reason','')
        if reason.startswith('ValueError: pregrasp: Unreachable'): groups[8 in r['skus']].append(p)
        if 8 in r['skus'] and r.get('stage')=='physics':
            audit=p.parent/'case/episode/task_success.json'
            if audit.exists():
                a=next(o for o in read(audit)['per_object'] if o['model_id']==8)
                physics.append(dict(seed=r['seed'],**a))
            else:runtimes[reason.split(':',1)[-1].split(' in ')[0].split('shift')[0]]+=1
    sel=[pool[i] for pool in groups.values() for i in np.linspace(0,len(pool)-1,8,dtype=int)]
    with cf.ProcessPoolExecutor(12) as pool: ik=list(pool.map(probe,sel))
    (HERE/('yaw_probe.json' if os.environ.get("YAW_PROBE")=="1" else 'diagnosis.json')).write_text(json.dumps(dict(ik=ik,physics=physics,runtime=runtimes),indent=2))
    print('IK by distance:',[sum(x['runs'][i]['passed'] for x in ik) for i in range(3)],'/',len(ik))
    print('SKU8 failed checks', Counter(k for a in physics for k,v in a['checks'].items() if not v),len(physics))
    print('lift quantiles mm:',np.percentile([x['observed_lift_m']*1000 for x in physics],[0,25,50,75,100]))
if __name__=='__main__':main()
