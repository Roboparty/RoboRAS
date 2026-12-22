"""Node-sharded 500-slot collection. Dry-run by default; one fresh process/case.

Config: root, code_dir, isaac_python, acceptance, nodes [{name,gpus:[{index,uuid}]}].
Optional node_slots maps every configured node to a nonempty H001..H500 slot list.
Node-local roots may differ; every node must receive identical topology/recipes/assignment.
"""
import argparse
import ast
from collections import deque
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parent))
from collection_recovery import export_staging_path, promote_audited, recover_completed_export
from release_contract import (IDENTITY, SEED_BASE, accept_sample, is_sha256, load_release,
                              production_slot, release_metadata, sha, validate_acceptance)


def read(path):return json.loads(Path(path).read_text())
def write(path,value):
 path=Path(path);tmp=path.with_name(path.name+'.tmp')
 tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def build_slots(recipe_source):
 tree=ast.parse(Path(recipe_source).read_text())
 recipes=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='RECIPES' for t in n.targets))
 if len(recipes)!=10:raise ValueError('Expected original ten recipes')
 rows=[]
 for n in range(1,501):
  recipe=list(recipes)[(n-1)%10];split,skus=recipes[recipe]
  rows.append(dict(number=n,slot=f'H{n:03d}',recipe=recipe,split=split,skus=skus))
 if sum(r['split']=='train' for r in rows)!=400 or sum(len(r['skus'])==2 for r in rows)!=250:
  raise ValueError('Original distribution changed')
 return rows


def _assignment_require(value,message):
 if not value:raise ValueError(message)


def topology(nodes):
    _assignment_require(isinstance(nodes,list) and bool(nodes), 'Missing node topology')
    _assignment_require(all(isinstance(n,dict) and isinstance(n.get('name'),str) and n['name'] for n in nodes), 'Invalid node name')
    names=[n['name'] for n in nodes]
    _assignment_require(len(set(names))==len(names), 'Duplicate node')
    result=[];devices=[];indices=[]
    for node in nodes:
        name=node['name'];host=node.get('host',name)
        _assignment_require(isinstance(name,str) and bool(name) and isinstance(host,str) and bool(host) and ':' not in host and not any(c.isspace() for c in host), 'Invalid node host')
        _assignment_require(isinstance(node.get('gpus'),list) and bool(node['gpus']), 'Node has no lanes')
        gpus=[]
        for g in node['gpus']:
            _assignment_require(isinstance(g,dict) and type(g.get('index')) is int and g['index']>=0 and isinstance(g.get('uuid'),str) and bool(g['uuid']), 'Invalid GPU lane')
            devices.append(g['uuid']);indices.append((host,g['index']));gpus.append(dict(index=g['index'],uuid=g['uuid']))
        result.append(dict(name=name,host=host,gpus=gpus))
    _assignment_require(len(set(devices))==len(devices) and len(set(indices))==len(indices), 'Duplicate GPU lane')
    return result


def validated_assignment(slots,nodes,node_slots=None):
 """One canonical exact partition shared by collection, dry-run and sealing."""
 normalized=topology(nodes)
 expected=[f'H{i:03d}' for i in range(1,501)]
 if not isinstance(slots,list) or any(not isinstance(s,dict) for s in slots) or [s.get('slot') for s in slots]!=expected:
  raise ValueError('Assignment requires exact ordered H001..H500 slots')
 names=[n['name'] for n in normalized]
 if node_slots is None:
  lanes=[n['name'] for n in normalized for _ in n['gpus']]
  assignment={name:[] for name in names}
  for i,slot in enumerate(expected):assignment[lanes[i%len(lanes)]].append(slot)
 else:
  if not isinstance(node_slots,dict) or set(node_slots)!=set(names):
   raise ValueError('node_slots must name exactly the configured nodes')
  assignment={name:node_slots[name] for name in names}
  if any(not isinstance(rows,list) or not rows or any(not isinstance(s,str) for s in rows) for rows in assignment.values()):
   raise ValueError('Every node needs a nonempty slot list')
  allslots=[s for rows in assignment.values() for s in rows]
  if len(allslots)!=500 or len(set(allslots))!=500 or set(allslots)!=set(expected):
   raise ValueError('node_slots must cover exact500 slots without duplicate/missing/illegal slots')
  assignment={name:[s for s in expected if s in set(assignment[name])] for name in names}
 if any(not rows for rows in assignment.values()):raise ValueError('Every node needs assigned slots')
 return assignment


def assigned_slots(slots,nodes,node,node_slots=None):
 assignment=validated_assignment(slots,nodes,node_slots)
 if node not in assignment:raise ValueError('Unknown node')
 selected=set(assignment[node])
 return [s for s in slots if s['slot'] in selected]


def seed_for(slot_number,attempt):
 if not 1<=slot_number<=500 or not 1<=attempt<=999:raise ValueError('Invalid slot/attempt seed range')
 return SEED_BASE+slot_number*1000+attempt


def qualifies(export,audit):return bool(isinstance(export,dict) and export.get('actions',0)>0 and isinstance(audit,dict) and audit.get('passed') is True)
def success_slots(rows):return {r['slot'] for r in rows if r['status']=='passed'}


def validate_runtime_policy(cfg):
 if any(cfg.get(key)!=value for key,value in IDENTITY.items()):raise ValueError('Dense clocks, identity and render parameters required')
 if any(k in cfg.get('runtime_env',{}) for k in ('RP_RAS_FROZEN_SOURCE','RP_RAS_MOTIONGEN_PYTHON','RAS_CONTROL_LIMITS','HANDOVER_PILOT_VARIANT','PYTHONPATH','PYTHONHOME','PYTHONSTARTUP')):
  raise ValueError('Runtime cannot override the frozen collector or planner')


def package_context(cfg):
 validate_runtime_policy(cfg)
 code=Path(cfg['code_dir']).resolve()
 if code != Path(__file__).resolve().parents[1]/'code':raise ValueError('Tools/code must belong to the same release')
 release=load_release(code.parent)
 acceptance=Path(cfg['acceptance']).read_bytes()
 sample=validate_acceptance(json.loads(acceptance),release)
 return code,dict(release,acceptance_sha256=hashlib.sha256(acceptance).hexdigest(),sample_identity=sample)


def runtime_environment(cfg):
 env=dict(os.environ)
 for key in ('PYTHONPATH','PYTHONHOME','PYTHONSTARTUP','RP_RAS_FROZEN_SOURCE','RP_RAS_MOTIONGEN_PYTHON','RAS_CONTROL_LIMITS','HANDOVER_PILOT_VARIANT'):
  env.pop(key,None)
 env.update(cfg.get('runtime_env',{}))
 env.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 return env


def validate_root(root):
 if not root.is_absolute() or root!=root.resolve() or not root.is_relative_to(Path('/data/luohy')) or not any('dense' in p for p in root.parts) or 'ras_bottle_ras500_' not in str(root):
  raise ValueError('Collection requires its dedicated authorized dense node root')


def validate_resume_manifest(saved,fingerprint,node,node_slots=None):
 if saved.get('fingerprint')!=fingerprint or saved.get('node')!=node:
  raise ValueError('Resume configuration or node identity changed')
 if node_slots is not None and saved.get('node_slots')!=node_slots:
  raise ValueError('Resume slot assignment changed or missing')


def load_ledger(path):
 """Repair only a final interrupted append, retaining the exact original bytes."""
 path=Path(path)
 if not path.exists():return []
 original=path.read_bytes();lines=original.splitlines(keepends=True);rows=[];valid=[]
 repair=False
 for index,line in enumerate(lines):
  try:row=json.loads(line)
  except (ValueError,UnicodeDecodeError) as error:
   if index!=len(lines)-1 or line.endswith(b'\n'):
    raise ValueError('Corrupt durable ledger row; original retained') from error
   repair=True;break
  if not isinstance(row,dict):raise ValueError('Ledger row must be an object')
  rows.append(row);valid.append(line if line.endswith(b'\n') else line+b'\n')
  if not line.endswith(b'\n'):repair=True
 if repair:
  backup=path.with_name(path.name+'.recovery-'+uuid.uuid4().hex)
  with backup.open('xb') as f:f.write(original);f.flush();os.fsync(f.fileno())
  temporary=path.with_name(path.name+'.repaired-'+uuid.uuid4().hex)
  with temporary.open('xb') as f:f.write(b''.join(valid));f.flush();os.fsync(f.fileno())
  temporary.replace(path)
 return rows


def reserve_attempt(root,slot,attempt):
 directory=Path(root)/'attempts'/slot['slot']/f'attempt-{attempt:03d}'
 directory.mkdir(parents=True,exist_ok=False)
 job=dict(slot,attempt=attempt,seed=seed_for(slot['number'],attempt),directory=str(directory))
 write(directory/'attempt.json',job)
 return job


def recover_reservations(root,slots,rows):
 """Include reservations interrupted between mkdir, metadata, and ledger append."""
 by_slot={s['slot']:s for s in slots};known={(r['slot'],r['attempt']) for r in rows};recovered=[]
 for directory in sorted((Path(root)/'attempts').glob('*/attempt-*')):
  slot=directory.parent.name
  if directory.is_symlink() or not directory.is_dir() or slot not in by_slot:
   raise ValueError('Unexpected reservation directory; retaining original evidence: '+str(directory))
  suffix=directory.name.removeprefix('attempt-')
  if not suffix.isdigit() or not 1<=int(suffix)<=999:raise ValueError('Invalid reservation attempt directory')
  attempt=int(suffix)
  if (slot,attempt) in known:continue
  job=dict(by_slot[slot],attempt=attempt,seed=seed_for(by_slot[slot]['number'],attempt),directory=str(directory))
  try:metadata=read(directory/'attempt.json')
  except (FileNotFoundError,ValueError):metadata=None
  if metadata is not None and metadata!=job:
   raise ValueError('Reserved metadata identity differs; retaining original evidence: '+str(directory))
  job['reservation_issue']=('reserved before durable ledger append' if metadata is not None
                            else 'metadata missing or incomplete before ledger append')
  recovered.append(job)
 return recovered


def gpu_available(gpu,max_used_mib=128):
 query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 row=next((r.split(',') for r in query.splitlines() if int(r.split(',')[0])==gpu['index']),None)
 if row is None or row[1].strip()!=gpu['uuid'] or int(row[2])>max_used_mib or int(row[3])!=0:
  raise RuntimeError('GPU identity changed or card is occupied: '+str(gpu))
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
 if gpu['uuid'] in apps:raise RuntimeError('Existing compute process on selected GPU')


def wait_gpu_available(gpu,timeout_s=60.,poll_s=1.):
 """Wait for strict idle readback, including driver/utilization release lag."""
 if timeout_s<0 or poll_s<=0:raise ValueError('Invalid GPU idle wait')
 started=time.monotonic();deadline=started+timeout_s;checks=0
 while True:
  checks+=1
  try:gpu_available(gpu)
  except RuntimeError:
   now=time.monotonic()
   if now>=deadline:raise
   time.sleep(min(poll_s,deadline-now))
  else:return dict(checks=checks,elapsed_s=time.monotonic()-started)


def run_process(command,job,kind,env,timeout):
 directory=Path(job['directory'])
 with (directory/(kind+'.log')).open('x') as log:
  proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
  write(directory/'process.json',dict(pid=proc.pid,kind=kind,active=True))
  try:
   rc=proc.wait(timeout=timeout)
  except BaseException:
   # Only the process group created above belongs to this attempt.
   os.killpg(proc.pid,signal.SIGTERM)
   try:proc.wait(timeout=10)
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
   raise
  finally:write(directory/'process.json',dict(pid=proc.pid,kind=kind,active=False))
 if rc:raise RuntimeError(f'{kind} process exit {rc}; see {directory/(kind+".log")}')


def compose(job,cfg):
 directory=Path(job['directory']);case=directory/'case'
 if case.exists():raise FileExistsError(case)
 env=dict(runtime_environment(cfg),CUDA_VISIBLE_DEVICES='')
 run_process([cfg['isaac_python'],str(Path(cfg['code_dir'])/'compose_r6_case.py'),
  '--case',str(case),'--slot',job['slot'],'--skus',*map(str,job['skus']),
  '--seed',str(job['seed']),'--split',job['split']],job,'compose',env,cfg.get('compose_timeout_s',300))
 meta=read(case/'case.json');scene=read(case/'scene.json')
 if any(m.get(k)!=0. for m in (meta,scene) for k in ('grasp_depth_m','placement_tcp_offset_m')):
  raise ValueError('Composition retained extra depth/placement compensation')
 return job


def render(job,gpu,cfg):
 admission=wait_gpu_available(gpu,cfg.get('gpu_idle_wait_s',60.))
 root=Path(cfg['root']);directory=Path(job['directory']);case=directory/'case'
 if shutil.disk_usage(root).free<cfg.get('minimum_free_gib',100)*1024**3:raise RuntimeError('Disk capacity circuit breaker')
 runtime=root/'runtime'/gpu['uuid'];runtime.mkdir(parents=True,exist_ok=True)
 env=runtime_environment(cfg)
 env.setdefault('VK_ICD_FILENAMES','/etc/vulkan/icd.d/nvidia_icd.json')
 # Bind both APIs after applying deployment-specific paths; these cannot be overridden.
 env.update(RP_VK_GPU=str(gpu['index']),CUDA_VISIBLE_DEVICES=gpu['uuid'],RP_HAYFUNG_RUNTIME=str(runtime))
 release=cfg.get('_release')
 if release is None:
  if production_slot(job['slot']):raise ValueError('Production render requires an accepted release')
  release=load_release(Path(cfg['code_dir']).resolve().parent)
 stamp=dict(release_metadata(release),schema='ras500-dense-attempt/1',slot=job['slot'],attempt=job['attempt'],seed=job['seed'],
  grasp_depth_m=0.,placement_tcp_offset_m=0.,common_command_limits=[3.,15.,500.],
  **{key:IDENTITY[key] for key in ('collection_identity','physics_hz','command_period_s','a_internal_period_s','rt_subframes')},
  gpu_uuid=gpu['uuid'],vulkan_index=gpu['index'],cuda_visible_uuid=gpu['uuid'],
  acceptance_sha256=release.get('acceptance_sha256'),gpu_admission=admission)
 write(case/'collection_stamp.json',stamp)
 run_process([cfg['isaac_python'],'-u',str(Path(cfg['code_dir'])/'run_r6_episode.py'),
  '--case',str(case),'--rt-subframes',str(cfg.get('rt_subframes',4))],job,'collector',env,cfg.get('episode_timeout_s',1800))
 from run_batch_10 import active_gpu_readback
 binding=active_gpu_readback((directory/'collector.log').read_text(errors='replace'),gpu['uuid'],gpu['index'])
 write(case/'gpu_binding_readback.json',binding)
 shutil.copy2(directory/'collector.log',case/'collector.log')
 return job


def export_and_verify(job,cfg):
 from export_and_audit_111data import export_episode
 destination=export_staging_path(job,cfg)
 export_episode(Path(job['directory'])/'case',destination,job['split'],release_metadata(cfg['_release']))
 result=promote_audited(job,cfg)
 if not qualifies(result['export'],result['audit']):raise RuntimeError('Export and independent audit did not both pass')
 return result


def collect(cfg,node,resume=False):
 code,release=package_context(cfg);root=Path(cfg['root']);validate_root(root)
 fingerprint=hashlib.sha256(json.dumps(dict(config=cfg,release=release),sort_keys=True).encode()).hexdigest()
 cfg=dict(cfg,_release=release)
 sys.path.insert(0,str(code))
 nodes=cfg['nodes'];normalized=topology(nodes)
 selected=next((n for n in normalized if n['name']==node),None)
 if selected is None:raise ValueError('Unknown node')
 all_slots=build_slots(code/'run_batch_10.py')
 assignment=validated_assignment(all_slots,nodes,cfg.get('node_slots'))
 slots=assigned_slots(all_slots,nodes,node,assignment)
 root.mkdir(parents=True,exist_ok=True)
 lock=(root/'driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 ledger=root/'attempts.jsonl'
 manifest=root/'run-manifest.json'
 if manifest.exists():validate_resume_manifest(read(manifest),fingerprint,node,assignment)
 if ledger.exists() and ledger.stat().st_size and not resume:raise ValueError('Existing run requires --resume')
 rows=load_ledger(ledger)
 write(manifest,dict(fingerprint=fingerprint,node=node,slots=slots,node_slots=assignment,config=cfg))
 def record(job,status,**details):
  row=dict(job,status=status,time_unix=time.time(),**details)
  with ledger.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
  rows.append(row)
 latest={}
 for job in recover_reservations(root,slots,rows):
  record(job,'abandoned',reason=job['reservation_issue'])
 for row in rows:latest[(row['slot'],row['attempt'])]=row
 for row in latest.values():
  process=Path(row['directory'])/'process.json'
  if process.exists() and read(process).get('active'):
   try:os.kill(read(process)['pid'],0)
   except ProcessLookupError:pass
   else:raise RuntimeError('A previous attempt process remains alive; refusing duplicate work')
  if row['status'] not in ('failed','abandoned'):
   recovered=recover_completed_export(row,cfg)
   if recovered is not None:
    if row['status']!='passed':record(recovered,'passed',recovered_after_interruption=True)
    continue
   if row['status']=='passed':raise RuntimeError('Previously passed canonical export is missing')
  if row['status'] not in ('passed','failed','abandoned'):
   record(row,'abandoned',reason='resume never reuses interrupted/queued cases')
 successful=success_slots(rows);pending=deque(s for s in slots if s['slot'] not in successful)
 attempts={s['slot']:max([r['attempt'] for r in rows if r['slot']==s['slot']]+[0]) for s in slots}
 ready=deque();free=deque(selected['gpus']);futures={};failed=0;finished=0;consecutive=0
 queue_bound=cfg.get('prefetch',2*len(free));workers=cfg.get('compose_workers',max(1,len(free)))
 if queue_bound<1 or workers<1 or not free:raise ValueError('Invalid bounded pipeline capacity')
 with ThreadPoolExecutor(max_workers=workers) as cp,ThreadPoolExecutor(max_workers=len(free)) as rp,ThreadPoolExecutor(max_workers=cfg.get('export_workers',2)) as ep:
  while pending or ready or futures:
   while (pending and sum(kind=='compose' for kind,_,_ in futures.values())+len(ready)<queue_bound
          and len(futures)+len(ready)<queue_bound+len(selected['gpus'])+cfg.get('export_workers',2)):
    slot=pending.popleft();attempts[slot['slot']]+=1
    if attempts[slot['slot']]>cfg.get('max_attempts',144):raise RuntimeError('Slot attempt limit reached')
    job=reserve_attempt(root,slot,attempts[slot['slot']]);record(job,'composing')
    futures[cp.submit(compose,job,cfg)]=('compose',job,None)
   while ready and free:
    job=ready.popleft();gpu=free.popleft();record(job,'rendering',gpu=gpu)
    futures[rp.submit(render,job,gpu,cfg)]=('render',job,gpu)
   if not futures:break
   done,_=wait(futures,timeout=5,return_when=FIRST_COMPLETED)
   for future in done:
    kind,job,gpu=futures.pop(future)
    if gpu:free.append(gpu)
    try:
     result=future.result()
     if kind=='compose':record(job,'composed');ready.append(job)
     elif kind=='render':record(job,'exporting');futures[ep.submit(export_and_verify,job,cfg)]=('export',job,None)
     else:
      record(result,'passed');successful.add(job['slot']);finished+=1;consecutive=0
      print(json.dumps(dict(node=node,passed=len(successful),assigned=len(slots),slot=job['slot'])),flush=True)
    except Exception as error:
     record(job,'failed',stage=kind,error=repr(error));failed+=1;finished+=1;consecutive+=1
     pending.append(next(s for s in slots if s['slot']==job['slot']))
     infrastructure=('GPU','Disk capacity','binding','device','CUDA','Vulkan')
     if any(t in str(error) for t in infrastructure) or consecutive>=cfg.get('consecutive_failure_limit',10) or (finished>=20 and failed/finished>=cfg.get('failure_ratio_limit',.8)):
      write(root/'CIRCUIT_BREAKER.json',dict(reason=repr(error),failed=failed,finished=finished,time_unix=time.time()))
      raise RuntimeError('Circuit breaker: inspect evidence; no gate is relaxed') from error
 write(root/'NODE_COMPLETE.json',dict(passed=len(successful),assigned=len(slots),slots=sorted(successful)))


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--config',type=Path);parser.add_argument('--node')
 mode=parser.add_mutually_exclusive_group()
 mode.add_argument('--run',action='store_true');mode.add_argument('--dry-run',action='store_true')
 mode.add_argument('--accept-sample',type=Path)
 parser.add_argument('--sample-host');parser.add_argument('--output',type=Path);parser.add_argument('--resume',action='store_true')
 args=parser.parse_args()
 if args.accept_sample:
  if not args.sample_host or not args.output or args.config or args.node or args.resume:
   parser.error('--accept-sample requires --sample-host and --output')
  from seal_500 import write_new
  receipt=accept_sample(Path(__file__).resolve().parents[1],args.accept_sample,args.sample_host)
  write_new(args.output,receipt)
  print(json.dumps(dict(accepted=True,receipt=str(args.output),receipt_sha256=sha(args.output))))
  return
 if not args.config or not args.node or args.sample_host or args.output or (args.resume and not args.run):
  parser.error('Collection requires --config and --node; use --resume with --run')
 cfg=read(args.config)
 if not args.run:
  code,release=package_context(cfg)
  validate_root(Path(cfg['root']))
  if not Path(cfg['isaac_python']).is_file() or not os.access(cfg['isaac_python'],os.X_OK):
   raise ValueError('Isaac Python is missing or cannot be executed')
  slots=build_slots(code/'run_batch_10.py')
  assignment=validated_assignment(slots,cfg['nodes'],cfg.get('node_slots'))
  selected=assigned_slots(slots,cfg['nodes'],args.node,assignment)
  print(json.dumps(dict(mode='dry-run',total=500,train=400,evaluation=100,pair=250,triple=250,
   node=args.node,assigned=len(selected),node_slots=assignment,
   process_policy='one fresh case per renderer process; no physics-only screening',
   **release_metadata(release),acceptance_sha256=release['acceptance_sha256'],
   accepted_sample=release['sample_identity']),indent=2));return
 collect(cfg,args.node,args.resume)


if __name__=='__main__':main()
