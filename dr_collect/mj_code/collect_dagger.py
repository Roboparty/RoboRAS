"""Collect closed-loop Piper corrections. Input is a JSON array of immutable train case paths."""
from run_r6_mujoco import install_reach_planner, run_mujoco_episode, TakeoverSpec
install_reach_planner()

import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager, ExitStack
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import traceback
import cv2
import numpy as np

from collect_spec import export, manifests
from dagger_guard import Trigger
from eval_policy import _LanePolicyBridge
from eval_protocol import (CAMERAS, JsonlTcpPolicy, clone_case_for_work, recv_npz, send_npz,
                           semantic_to_physical, physical_to_semantic, clip_semantic_action)
from spec_physics import CODE, ROOT, PKG, dump
from spec_render import admit, apps, boards

def request(stream, cmd, **fields):
    send_npz(stream, cmd=np.asarray(cmd), **fields)
    ack=recv_npz(stream)
    if ack is None or int(ack.get('ok',0))!=1:
        raise RuntimeError(f'{cmd}: {ack.get("error") if ack else "renderer EOF"}')
    return ack

@contextmanager
def renderer(folder, gpu, uuid):
    folder.mkdir()
    portable=folder/'portable'
    if (ROOT/'bench/prewarmed').is_dir():
        shutil.copytree(ROOT/'bench/prewarmed',portable)
    else:
        portable.mkdir()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,RP_PHYSICS_GPU='0',RP_PORTABLE_ROOT=str(portable))
    with socket.socket() as listener,(folder/'render.log').open('w') as log:
        listener.bind(('127.0.0.1',0))
        listener.listen(1)
        listener.settimeout(420)
        argv=[sys.executable,'-u',str(CODE/'render_isaac_r6_61.py'),'--gpu',str(gpu),
              '--pkg',str(PKG),'--serve',str(listener.getsockname()[1])]
        proc=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,env=env)
        dump(folder/'renderer.json',dict(argv=argv,pid=proc.pid,uuid=uuid))
        try:
            conn,_=listener.accept()
            with conn,conn.makefile('rwb') as rf:
                conn.settimeout(1200)
                if apps().get(proc.pid,uuid)!=uuid:
                    raise RuntimeError('renderer GPU placement mismatch')
                try: yield rf
                finally:
                    try: send_npz(rf,cmd=np.asarray('quit'))
                    except OSError: pass
        finally:
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

def compare_k(ep,k,online):
    result={}
    with np.load(ep/'rgb_snapshots.npz',allow_pickle=False) as z:
        for cam,payload in online.items():
            a,b=z[cam+'_offsets'][k:k+2]
            batch=z[cam+'_bytes'][a:b].tobytes()
            x,y=[cv2.imdecode(np.frombuffer(v,np.uint8),cv2.IMREAD_COLOR) for v in (payload,batch)]
            if x is None or y is None or x.shape!=y.shape: raise ValueError('invalid JPEG pair '+cam)
            result[cam]=dict(online=hashlib.sha256(payload).hexdigest(),batch=hashlib.sha256(batch).hexdigest(),
                            sha_match=payload==batch,changed_pixel_fraction=float(np.any(x!=y,axis=-1).mean()),
                            pixel_mae=float(np.mean(np.abs(x.astype(np.float32)-y.astype(np.float32)))),
                            pixel_max_err=int(np.max(np.abs(x.astype(np.int32)-y.astype(np.int32)))))
    return result

def episode(src,out,opts,policy,rf):
    meta=json.loads((src/'case.json').read_text())
    if meta['split']!='train': raise ValueError(f'not train: {src}')
    case=out/'attempts'/f"{meta['slot']}-{meta['seed']}"/'case'
    if case.exists(): raise FileExistsError(case)
    clone_case_for_work(src,case,PKG)
    row=dict(source=str(src),case=str(case),seed=meta['seed'],split='train',kind='recovery',
             status='incomplete',trigger=None,expert_success=False,audited=False)
    frame={}
    ep=case/'episode'
    def loop(observe,move,home,score,ctx):
        last=physical_to_semantic(home)
        trigger=Trigger()
        policy.reset(case_sha256=ctx['initial_state_sha256'],slot=meta['slot'],skus=meta['skus'],
                     instruction=meta['instruction'],seed=meta['seed'],initial_command=last.tolist(),
                     joint_bounds=ctx['joint_bounds'])
        for k in range(opts.max_steps+1):
            s=score()
            if s['goal_satisfied']:
                row['status']='policy_success'
                return
            placed,rem,args=ctx['live_inputs'](s)
            reason=trigger.update(k,**args,at_limit=k==opts.max_steps) if rem else None
            if reason and reason.startswith('discarded_'):
                row['status']=reason
                return
            poses,q=observe()
            images=request(rf,'jpeg',case_dir=np.asarray(str(case)),**poses)
            jpeg={cam:images[cam].tobytes() for cam in CAMERAS}
            if reason and k:
                frame.update(jpeg)
                row.update(trigger=reason,k=k,policy_placed=placed,remaining_objects=rem)
                policy.actions.clear()
                return TakeoverSpec(15*k,opts.ckpt_hash,opts.round_id,reason,placed,rem,
                       [dict(start_tick=0,model='speed100'),dict(start_tick=15*k,vmax=3.,amax=15.)])
            if k==opts.max_steps:
                row['status']='policy_timeout'
                return
            payload=dict(time_s=float(poses['time_s']),control_tick=k,qpos=physical_to_semantic(q).tolist(),
                         last_executed_action=last.tolist(),image_encoding='jpeg/base64',
                         color_space='RGB after JPEG decoding',gripper_semantics='measured_width_m / 0.070',
                         images={c.split('_')[0]:base64.b64encode(v).decode() for c,v in jpeg.items()})
            command,_=policy.action(payload)
            act,_=clip_semantic_action(command)
            last=physical_to_semantic(move(semantic_to_physical(act)))
    loop.dagger=True
    try:
        request(rf,'episode',case_dir=np.asarray(str(case)))
        status=run_mujoco_episode(case,PKG,ROOT/'mjcf_cache',policy_loop=loop,speed_profile='medium')
        if row['trigger']:
            if status!=0: raise RuntimeError(f'expert physics exit {status}')
            row['expert_success']=True
            rec=json.loads((ep/'dagger_takeover.json').read_text())
            row['recovery_end_index']=rec['recovery_end_index']
            with np.load(ep/'raw_physics.npz') as z:
                cols=[*range(6),*range(7,13)]
                prefix=z['action_qpos_target'][:15*row['k'],cols]
                row['prefix_peaks']={f'd{j}':float(np.abs(np.diff(prefix,axis=0,n=j)).max()/.004**j)
                                     for j in (1,2,3)}
            request(rf,'render_batch',case_dir=np.asarray(str(case)),skip_video=np.int32(0))
            row['frame_k']=compare_k(ep,row['k'],frame)
            train=export(dict(case=str(case),seed=meta['seed'],kind='recovery',split='train'),out)
            dest=out/train['relative']
            if not (dest/'review.mp4').is_file(): raise FileNotFoundError(dest/'review.mp4')
            cmd=[sys.executable,str(CODE/'recovery_export.py'),'audit','--dest',str(dest),
                 '--release-manifest',str(PKG/'release-manifest.json')]
            with (case.parent/'audit.log').open('w') as f:
                rc=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT)
            row.update(audit_command=cmd,audit_exit=rc)
            if rc: raise RuntimeError(f'audit exit {rc}')
            row.update(status='accepted',audited=True,train=train)
    except Exception as exc:
        row.update(status='export_or_render_failure' if row['expert_success'] else
                   'expert_failure' if row['trigger'] else 'policy_or_infrastructure_failure',
                   error=str(exc),traceback=traceback.format_exc())
    finally:
        policy.end_episode()
        dump(case.parent/'dagger_result.json',row)
    return row

def lane(gpu,uuid,opts,queue,events):
    folder=opts.out/f'lane-{gpu}'
    folder.mkdir()
    with ExitStack() as render_session:
        rf=None
        session_index=served=0
        bridge=_LanePolicyBridge(shlex.split(opts.policy_cmd),folder/'policy.log',240) if opts.policy_cmd else None
        try:
            addr=f'127.0.0.1:{bridge.port}' if bridge else opts.policy_tcp
            host,port=addr.rsplit(':',1)
            while True:
                item=queue.get()
                if item is None: return
                # Bound the number of stage rebuilds per RTX process. Keep each
                # online roll-out and its batch replay on one unchanged socket.
                if rf is None or served>=3:
                    render_session.close()
                    rf=render_session.enter_context(renderer(folder/f'session-{session_index:03d}',gpu,uuid))
                    session_index+=1
                    served=0
                client=JsonlTcpPolicy(host,int(port))
                try: row=episode(Path(item),opts.out,opts,client,rf)
                finally: client.close()
                served+=1
                if row['status'] in ('policy_or_infrastructure_failure','export_or_render_failure'):
                    render_session.close()
                    rf=None
                events.put((gpu,row))
        finally:
            if bridge: bridge.close()

def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ('cases','out'): p.add_argument('--'+name,type=Path,required=True)
    x=p.add_mutually_exclusive_group(required=True)
    x.add_argument('--policy-cmd')
    x.add_argument('--policy-tcp')
    p.add_argument('--gpus',type=int,nargs='+',required=True)
    p.add_argument('--round-id',required=True)
    p.add_argument('--ckpt-hash',required=True)
    p.add_argument('--max-episodes',type=int,default=50)
    p.add_argument('--target-accepted',type=int)
    p.add_argument('--max-steps',type=int,default=400)
    p.add_argument('--max-dagger-fraction',type=float,default=.25)
    p.add_argument('--base-train-manifest',type=Path)
    p.add_argument('--skip-gpu-admit',action='store_true')
    opts=p.parse_args()
    opts.out=opts.out.resolve()
    if not 0<opts.max_dagger_fraction<=.25 or min(opts.max_episodes,opts.max_steps,opts.target_accepted or 1)<=0:
        p.error('invalid episode/fraction bounds')
    cases=[str(Path(x).resolve()) for x in json.loads(opts.cases.read_text())[:opts.max_episodes]]
    if not cases or len(set(cases))!=len(cases) or len(set(opts.gpus))!=len(opts.gpus):
        p.error('expected unique train cases and GPU indices')
    opts.out.mkdir(parents=True,exist_ok=False)
    uuids={g:boards()[g][0] for g in opts.gpus} if opts.skip_gpu_admit else admit(opts.gpus,opts.out/'admit.json')
    rows=[]
    from queue import Empty
    ctx=multiprocessing.get_context('spawn')
    with ctx.Manager() as mgr,ProcessPoolExecutor(len(uuids),mp_context=ctx) as pool:
        results=mgr.Queue()
        queues={g:mgr.Queue() for g in uuids}
        workers={g:pool.submit(lane,g,u,opts,queues[g],results) for g,u in uuids.items()}
        pending=set()
        offset=accepted=0
        try:
            with (opts.out/'dagger_records.jsonl').open('x',buffering=1) as f:
                while True:
                    for g,q in queues.items():
                        if g in pending or offset==len(cases): continue
                        if opts.target_accepted and accepted+len(pending)>=opts.target_accepted: break
                        q.put(cases[offset])
                        offset+=1
                        pending.add(g)
                    if not pending: break
                    try: g,row=results.get(timeout=1)
                    except Empty:
                        for fut in workers.values():
                            if fut.done(): fut.result()
                        continue
                    pending.remove(g)
                    rows.append(row)
                    accepted+=int(row['audited'])
                    f.write(json.dumps(row)+'\n')
        finally:
            for q in queues.values(): q.put(None)
        for f in workers.values(): f.result()
    counts=Counter(r['status'] for r in rows)
    correction=[r for r in rows if r['trigger']]
    successes=sum(r['expert_success'] for r in correction)
    trained=[r['train'] for r in rows if r['audited']]
    from dagger_train_mix import pack, rows_from
    base=list(rows_from(opts.out,opts.base_train_manifest)) if opts.base_train_manifest else []
    mix=pack(opts.out,base,trained,opts.max_dagger_fraction)
    n,denom,fraction=(mix[k] for k in ('supervised_dagger_frames','total_supervised_frames','dagger_fraction'))
    eligible=bool(mix['selected'])
    summary=dict(episodes=len(rows),counts=dict(counts),rates={k:v/len(rows) for k,v in counts.items()},
                 triggers=dict(Counter(r['trigger'] for r in correction)),expert_successes=successes,
                 expert_success_rate=successes/len(correction) if correction else None,
                 policy_success_rate=counts['policy_success']/len(rows),
                 audit_rate=len(trained)/successes if successes else None,
                 discarded_midair_hold_rate=counts['discarded_midair_hold']/len(rows),
                 by_trigger={k:dict(Counter(r['status'] for r in correction if r['trigger']==k))
                             for k in set(r['trigger'] for r in correction)},
                 recovery_end_index=[r['recovery_end_index'] for r in rows if 'recovery_end_index' in r],
                 prefix_peaks=[r['prefix_peaks'] for r in rows if 'prefix_peaks' in r],
                 frame_k=[r['frame_k'] for r in rows if 'frame_k' in r],
                 supervised_dagger_frames=n,total_supervised_frames=denom,dagger_fraction=fraction,
                 train_pack_eligible=eligible,max_dagger_fraction=opts.max_dagger_fraction)
    dump(opts.out/'dagger_summary.json',summary)
    # All audited corrections stay in dagger_records; training has its own admission ledger.
    return 0 if eligible and (not opts.target_accepted or len(trained)>=opts.target_accepted) else 1

if __name__=='__main__':
    sys.exit(main())
