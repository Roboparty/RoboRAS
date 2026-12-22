"""Pack audited, whole correction episodes against real non-DAgger training frames."""
import argparse
import json
import os
from pathlib import Path
from collect_spec import manifests
from spec_physics import dump

def rows_from(out, manifest):
    src = Path(manifest).resolve()
    for r in json.loads(src.read_text())['records']:
        if r['split'] != 'train' or r.get('fault_type') == 'dagger_takeover':
            raise ValueError('expected non-DAgger train manifest: '+str(src))
        yield dict(r, relative=os.path.relpath(src.parent/r['relative'], out))

def pack(out, base, corrections, limit):
    frames = lambda r: r['actions']-r['train_start_index']
    ids = ('initial_state_sha256','physical_episode_id','seed')
    used = {key: {r[key] for r in base} for key in ids}
    if any(len(v)!=len(base) for v in used.values()):
        raise ValueError('duplicate base training records')
    b = sum(map(frames, base))
    admitted, deferred, n = [], [], 0
    for r in sorted(corrections,key=lambda r:(r['seed'],r['relative'])):
        size = frames(r)
        if size <= 0 or r['split']!='train' or r['fault_type']!='dagger_takeover':
            raise ValueError('invalid correction '+r['relative'])
        why = ('duplicate' if any(r[key] in used[key] for key in ids) else
               'frame_cap' if (n+size)/(b+n+size)>limit else None)
        if why:
            deferred.append(dict(relative=r['relative'],frames=size,reason=why))
        else:
            admitted.append(r); n+=size
            for key in ids: used[key].add(r[key])
    mix = dict(base_frames=b,supervised_dagger_frames=n,total_supervised_frames=b+n,
               dagger_fraction=n/(n+b) if n+b else None,max_dagger_fraction=limit,
               selected=[r['relative'] for r in admitted],deferred=deferred)
    if admitted: manifests(out,base+admitted)
    dump(out/'training_mix.json',mix)
    return mix

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--base',type=Path,nargs='+',required=True)
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--max-dagger-fraction',type=float,default=.25)
    a=p.parse_args()
    if not 0<a.max_dagger_fraction<=.25: p.error('invalid supervision cap')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    base=[r for m in a.base for r in rows_from(out,m)]
    corrections=[]
    for run in a.runs:
        for line in (run/'dagger_records.jsonl').read_text().splitlines():
            row=json.loads(line)
            if row['audited'] and row.get('audit_exit')==0:
                r=row['train']
                corrections.append(dict(r,relative=os.path.relpath(run.resolve()/r['relative'],out)))
    mix=pack(out,base,corrections,a.max_dagger_fraction)
    print(json.dumps(mix))
    return int(not mix['selected'])

if __name__=='__main__': raise SystemExit(main())

