"""One fixed-horizon episode: fresh MuJoCo -> Isaac RGB -> Policy -> MOVEJ60 -> MuJoCo."""
import argparse,json,os,shutil,socket,subprocess,sys,time
from pathlib import Path
import numpy as np
from spec_physics import CODE,ROOT,PKG,dump
from spec_render import admit,apps
from eval_r6_mj_isaac61 import CAMERAS,_send_npz,_recv_npz
from run_r6_mujoco import run_mujoco_episode

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--gpu',required=True,type=int)
    ap.add_argument('--case',required=True,type=Path)
    ap.add_argument('--weights',required=True,type=Path)
    ap.add_argument('--source',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--steps',required=True,type=int)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    case=a.case.parent/('live-'+a.out.name)
    case.mkdir(exist_ok=True)
    for p in a.case.iterdir():
        if p.is_file() and p.suffix in ('.json','.usda'):
            shutil.copy2(p,case/p.name)
    sys.path.insert(0,str(a.source))
    import torch
    from command_contract import postprocess_command
    from policy import Policy
    torch.set_num_threads(2)
    pol=Policy(a.weights,device='cpu');cfg=pol.cfg
    assert cfg['embodiment']=='Piper' and cfg['action_period_s']==.06 and cfg['label_field']=='ctx_end'
    assert cfg['mirror'] is False and tuple(cfg['cameras'])==CAMERAS and cfg['execution_steps']==16
    portroot=a.out/'portable'
    prewarmed=Path(os.environ.get('RP_PREWARMED_PORTABLE',str(ROOT/'bench/prewarmed')))
    if not portroot.exists():
        if prewarmed.is_dir(): shutil.copytree(prewarmed,portroot)
        else: portroot.mkdir(parents=True,exist_ok=True)
    from gpu_lease import acquire
    lease=acquire(a.gpu)
    uuid=admit([a.gpu],a.out/'admission.json')[a.gpu]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,RP_PHYSICS_GPU='0',RP_PORTABLE_ROOT=str(portroot))
    poses=[];measured=[];sent_rows=[];histories=[];sync=[];clipped=0;seen=[]
    with socket.socket() as srv, (a.out/'serve.log').open('w') as log:
        srv.bind(('127.0.0.1',0));srv.listen();srv.settimeout(2)
        p=subprocess.Popen([sys.executable,'-B','-u',CODE/'render_isaac_r6_61.py','--gpu',str(a.gpu),
                           '--pkg',PKG,'--serve',str(srv.getsockname()[1])],env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+360
            while True:
                try:conn,_=srv.accept();break
                except socket.timeout:
                    if p.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Isaac startup: '+str(a.out/'serve.log'))
            conn.settimeout(180)
            with conn,conn.makefile('rwb') as fh:
                _send_npz(fh,cmd=np.asarray('episode'),case_dir=np.asarray(str(case)))
                assert int(_recv_npz(fh)['ok'])==1 and apps().get(p.pid)==uuid
                def rollout(observe,step,home):
                    nonlocal clipped
                    sem=home.astype('float32');sem[[6,13]]/=.07
                    pol.reset_history(sem,sem)
                    for index in range(0,a.steps,16):
                        packet,q=observe()
                        assert abs(float(packet['time_s'])-.06*index)<1e-8
                        _send_npz(fh,cmd=np.asarray('frame'),**packet)
                        rgb=_recv_npz(fh)
                        imgs={cam:rgb[cam] for cam in CAMERAS}
                        assert all(im.dtype==np.uint8 and im.ndim==3 and im.shape[-1]==3 for im in imgs.values())
                        sync.append(int(rgb['attempts']));poses.append(packet['link_mats'].copy());seen.append(index)
                        pred=pol.predict(imgs,sem)
                        assert pred.shape==(32,14) and np.isfinite(pred).all()
                        for raw in pred[:min(16,a.steps-index)]:
                            sent,sem,hit=postprocess_command(raw,pol.stats['clip_low'],pol.stats['clip_high'])
                            step(sent);pol.observe_transition(sem,sem)
                            sent_rows.append(sent);histories.append(sem);measured.append(observe()[1])
                            clipped+=int(hit)
                    final,_=observe()
                    assert abs(float(final['time_s'])-.06*a.steps)<1e-8
                    return final['bottle_mats'][:,:3,3].tolist()
                final_xyz,end_checks=run_mujoco_episode(case,PKG,ROOT/'mjcf_cache',policy_loop=rollout)
                _send_npz(fh,cmd=np.asarray('quit'))
            if p.wait(timeout=70)!=0:raise RuntimeError('serve process failed')
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(20)
                except subprocess.TimeoutExpired:p.kill();p.wait()
            os.close(lease)
    trace=a.out/'live_trace.npz'
    np.savez_compressed(trace,command_m=sent_rows,command_sem=histories,measured=measured,chunk_pose=poses,chunk_indices=seen)
    motion=float(np.max(np.abs(np.diff(poses,axis=0))))
    if not motion>1e-7:raise RuntimeError('Live robot geometry did not change')
    dump(a.out/'result.json',dict(status='passed',case=str(a.case),checkpoint=str(a.weights),
        command_contract=str(a.source/'command_contract.py'),steps=len(sent_rows),ticks=a.steps*15,
        closed_loop_chunks=len(sync),synced_camera_views=len(sync)*3,peak_capture_attempts=max(sync),
        simulated_seconds=a.steps*.06,clipped_commands=clipped,trace=str(trace),gpu_uuid=uuid,
        max_link_pose_change_between_queries=motion,final_bottles_xyz_m=final_xyz,
        contract='raw encoder radians; float64 gripper m; causal 15-step history; execute 16 of 32; original calibrated speed100 A, native B/C',
        endpoint_checks=end_checks,task_success=False if not all(b['inside'] and b['upright'] for b in end_checks) else None,
        hardware_test=False))
if __name__=='__main__':main()
