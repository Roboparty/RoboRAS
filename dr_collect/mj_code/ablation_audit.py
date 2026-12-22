"""Seal accepted native exports into contiguous train/eval/val directories."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
from pathlib import Path
import shutil

import h5py
import numpy as np
from pxr import Sdf
from collect_spec import manifests
from spec_physics import PKG, dump
from export_and_audit_111data import audit_episode, release_metadata_from_manifest, sha

GROUPS = dict(A=('off','default'), B=('on','default'), C=('on','2a_tight'), D=('on','2b_wide'))
NATIVE = {'train':'train','evaluation':'eval','validation':'val'}
TARGET = {'train':500,'eval':100,'val':50}

def read(p):
    return json.loads(p.read_text())

def check(ok, message):
    if not ok: raise ValueError(message)

def evidence(ep, group, row, release, speed):
    meta=read(ep/'COMPLETE.json')
    case=read(ep/'case.json')
    raw=ep/'raw'
    scene=read(raw/'scene.json')
    applied=read(raw/'episode/domain_randomization.json')
    c=applied['changes']
    vis,preset=GROUPS[group]
    seed=case['seed']
    for obj in (case,scene):
        check((obj['visual_dr'],obj['space_preset'],obj['table_height_dr'])==(vis,preset,'off'),ep)
    check(row['seed']==meta['scene_seed']==scene['seed']==seed and row['split']==case['split']==meta['split'],ep)
    check(row['passed'] and row['kind']!='recovery' and row['speed_profile']==speed and
          case['calibration_dr']['group']==read(raw/'episode/calibration_dr16.json')['group']=='G5',ep)
    check(meta['replay_verified'] and meta['physical_execution_verified'] and meta['goal']['recorded_success'],ep)
    check(len(c['table_height_readback'])==2 and case['table_height_delta_m']==c['table_height_delta_m']==applied['plan']['table_height_delta_m']==0,ep)
    for rb in c['table_height_readback'].values():
        check(rb['translation_z_after_m']==rb['translation_z_before_m'],ep)
    check(applied['plan']['lighting']['enabled']==(vis=='on') and ('lighting' in c)==(vis=='on'),ep)
    if vis=='off':
        check(c['table_texture'] is c['background_texture'] is None and c['clutter']['actual']==0 and
              not applied['plan']['lighting']['dynamic'],ep)
    layer=Sdf.Layer.FindOrOpen(str(raw/'scene.usda'))
    def pose(prim):
        t=layer.GetAttributeAtPath(prim+'.xformOp:translate').default
        return [float(t[0]),float(t[1])],float(layer.GetAttributeAtPath(prim+'.xformOp:rotateZ').default)
    box,byaw=pose(scene['bin_prim'])
    np.testing.assert_allclose(box,scene['bin_xy'],rtol=0,atol=1e-7)
    check(abs(byaw-scene['bin_yaw_deg'])<1e-4,ep)
    wide=preset=='2b_wide'
    check(abs(box[0])<=(.08 if wide else .055) and (-.26 if wide else -.225)<=box[1]<=(-.12 if wide else -.16)
          and abs(byaw)<=(30 if wide else 15),ep)
    bottles=[]
    for o in scene['objects']:
        xy,yaw=pose(o['prim'])
        np.testing.assert_allclose(xy,o['initial_xy'],rtol=0,atol=1e-7)
        check(abs(yaw-o['yaw'])<1e-4 and abs(o['yaw_jitter_deg'])<=(45 if wide else 5),ep)
        xmin,xmax,ymin,ymax=(.20,.36,-.12,.05) if preset=='2a_tight' else (.15,.365,-.195,.055)
        check(xmin<=abs(xy[0])<=xmax and ymin<=xy[1]<=ymax,ep)
        bottles.append(dict(xy_m=xy,yaw_world_deg=yaw,yaw_jitter_deg=o['yaw_jitter_deg']))
    check((ep/'review.mp4').stat().st_size>0,ep)
    audit=audit_episode(ep,expected_release=release)
    check(audit['passed'],ep)
    with h5py.File(ep/'episode.hdf5') as f:
        check(f.attrs['scene_seed']==seed and f['signals/label'].shape==(meta['actions'],14),ep)
    return dict(seed=seed,slot=row['index'],visual_dr=vis,space_preset=preset,calibration_dr16='G5',
        table_height_delta_m=0.,table_height_readback=c['table_height_readback'],basket_xy_m=box,
        basket_yaw_deg=byaw,bottles=bottles,clutter=c['clutter']['actual'],table_texture=c['table_texture'] is not None,
        background_texture=c['background_texture'] is not None,random_lighting='lighting' in c,
        observations=meta['observations'],complete=True,hdf5=True,relative=meta['relative'])

def seal(group, sources, out, smoke=False, speed='medium'):
    release=release_metadata_from_manifest(PKG/'release-manifest.json')
    work=[]
    counters=Counter()
    for src in sources:
        rows=read(src/'physics.json')
        check(read(src/'render/render_result.json')['episodes']==len(rows),src)
        for row in rows:
            split=NATIVE[row['split']]
            src_ep=src/row['split']/Path(row['case']).parent.name
            idx=counters[split]
            counters[split]+=1
            work.append((src_ep,row,split,idx))
    check((sum(counters.values())==1 if smoke else counters==TARGET),str(counters))
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
    def one(item):
        src_ep,row,split,i=item
        ep=src_ep
        if not smoke:
            ep=out/split/f'{i:06d}'
            ep.parent.mkdir(exist_ok=True)
            if not ep.exists():
                tmp=ep.with_name('.'+ep.name+'.assembling')
                check(not tmp.exists(),f'incomplete transfer: {tmp}')
                linker=os.link if src_ep.stat().st_dev==ep.parent.stat().st_dev else shutil.copy2
                shutil.copytree(src_ep,tmp,copy_function=linker)
                m=read(tmp/'COMPLETE.json')
                rel=str(ep.relative_to(out))
                m.update(id=ep.name,relative=rel,storage_split=split,dataset_slot=i,visual_dr=GROUPS[group][0],
                         space_preset=GROUPS[group][1],table_height_dr='off')
                dump(tmp/'metadata.json',{k:v for k,v in m.items() if k!='artifact_sha256'})
                m['artifact_sha256']['metadata.json']=sha(tmp/'metadata.json')
                domain=read(tmp/'raw/episode/domain_randomization.json')
                domain.update(visual_dr_enabled=GROUPS[group][0]=='on',table_height_dr_enabled=False,
                              layout_preset=GROUPS[group][1])
                dump(tmp/'domain_randomization.json',domain)
                os.link(tmp/'raw/episode/task_success.json',tmp/'task_success.json')
                for name in ('domain_randomization.json','task_success.json'):
                    m['artifact_sha256'][name]=sha(tmp/name)
                for sidecar in (tmp/'raw').glob('*.json'):
                    if sidecar.name!='inventory.json':
                        os.link(sidecar,tmp/'replay'/sidecar.name)
                dump(tmp/'COMPLETE.json',m)
                tmp.rename(ep)
        ev=evidence(ep,group,row,release,speed)
        if not smoke:
            ev['slot']=i
            if split!='train':
                case_dir=out/f'{split}_cases_{TARGET[split]}'
                case_dir.mkdir(exist_ok=True)
                dump(case_dir/f'slot_{i:03d}_seed_{ev["seed"]}.json',dict(read(ep/'case.json'),**{'dataset_slot':i,'episode':ev['relative'],'placement':ev}))
        m=read(ep/'COMPLETE.json')
        return ev,dict(row,source_case=row['case'],case_rel=m['relative']+'/replay',slot=m['slot'],
                       scene_usda_sha256=m['replay_scene_sha256'],relative=m['relative'],train_start_index=0,actions=m['actions'],
                       physical_episode_id=m['physical_episode_id'],initial_state_sha256=m['initial_state_sha256'])
    with ThreadPoolExecutor(max_workers=6) as pool:
        results=list(pool.map(one,work))
    if smoke:
        dump(sources[0]/'SMOKE_AUDIT.json',dict(group=group,speed_profile=speed,passed=True,**results[0][0]))
        print(json.dumps(results[0][0]),flush=True)
        return
    evs,rows=map(list,zip(*results))
    manifests(out,rows)
    summary=dict(group=group,speed_profile=speed,total=len(rows),passed=len(rows),pass_rate=1.,splits={},cross_split={},errors=[])
    sets={}
    for split,n in TARGET.items():
        entries=[r for r in evs if Path(r['relative']).parts[0]==split]
        check({p.name for p in (out/split).iterdir()}=={f'{i:06d}' for i in range(n)},split)
        sets[split]={r['seed'] for r in entries}
        check(len(sets[split])==n,split)
        summary['splits'][split]=dict(episode_count=len(entries),unique_seeds=n,audit_files_ok=n,hdf5_ok=n,slots_exact_match=True)
        if split!='train':
            files=list((out/f'{split}_cases_{n}').iterdir())
            check(len(files)==n and all(read(out/f'{split}_cases_{n}'/f'slot_{e["slot"]:03d}_seed_{e["seed"]}.json')['seed']==e['seed'] for e in entries),split)
            summary['cross_split'][f'{split}_cases_{n}_count']=len(files)
    for a,b in itertools.combinations(TARGET,2):
        overlap=len(sets[a]&sets[b])
        check(not overlap,(a,b,overlap))
        summary['cross_split'][f'{a}_{b}_seed_overlap']=overlap
    dump(out/'episode_audits.json',evs)
    summary['episode_audits_sha256']=sha(out/'episode_audits.json')
    dump(out/'AUDIT_SUMMARY.json',summary)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=GROUPS);p.add_argument('out',type=Path)
    p.add_argument('sources',nargs='+',type=Path);p.add_argument('--smoke',action='store_true')
    p.add_argument('--speed-profile',choices=['medium','fast'],default='medium')
    a=p.parse_args()
    seal(a.group,a.sources,a.out,a.smoke,a.speed_profile)
