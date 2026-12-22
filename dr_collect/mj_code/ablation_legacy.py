"""Bind the original Zengxiang receipts to a hardlinked, read-only-data import."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import hashlib
import json
import os
import shutil
import h5py

TOP=Path('/data/roboras/ablation_20261204')
SRC=Path('/data/roboras/zengxiang-dual-bottle-20261202/dataset')
DST=TOP/'15_roboras_zengxiang_legacy'
STAGE=TOP/'_meta/legacy_import'
COUNTS={'train':500,'eval':100,'val':50}

def read(p): return json.loads(p.read_bytes())
def write(p, data):
    tmp=p.with_suffix('.w1tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(p)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def check(valid, path):
    if not valid: raise ValueError(str(path))

def episode(ep):
    rel=ep.relative_to(SRC)
    cert=read(ep/'COLLECTED.json')
    audit=read(ep/'independent-audit.json')
    seed=cert['seed']
    check(cert['split']==audit['split']==rel.parts[0] and seed==audit['seed']==read(ep/'case.json')['seed'],ep)
    check(audit['physical_success'] and audit['formal_quota_eligible'] and read(ep/'task_success.json')['succeeded'],ep)
    check(sha(ep/'independent-audit.json')==cert['audit_sha256'] and
          sha(ep/'TRANSFER_MANIFEST.json')==cert['transfer_manifest_sha256'],ep)
    digest=sha(ep/'episode.hdf5')
    check(digest==audit['dataset_hdf5_sha256']==audit['export']['sha256'],ep)
    with h5py.File(ep/'episode.hdf5') as f:
        check(len(f['timestamp/observation'])==audit['export']['frames'] and 'observation' in f,ep)
    dst=STAGE/rel
    shutil.copytree(ep,dst,copy_function=os.link,dirs_exist_ok=False)
    check((dst/'episode.hdf5').samefile(ep/'episode.hdf5'),dst)
    write(dst/'COMPLETE.json',dict(export_contract='zengxiang-legacy-import/v1',passed=True,
          scene_seed=seed,split=cert['split'],slot=cert['slot'],episode_sha256=digest,
          source_complete='COLLECTED.json',source_audit_sha256=cert['audit_sha256'],source_path=str(ep)))
    return dict(split=cert['split'],seed=seed,slot=cert['slot'],relative=str(rel),episode_sha256=digest)

def main():
    if DST.is_dir() and not DST.is_symlink():
        check(read(DST/'AUDIT_SUMMARY.json').get('import_verified')==650,DST)
        return
    check(DST.is_symlink() and DST.resolve()==SRC,DST)
    STAGE.mkdir(exist_ok=True)
    check(not any(STAGE.iterdir()),STAGE)
    jobs=[p for split in COUNTS for p in sorted((SRC/split).iterdir())]
    with ThreadPoolExecutor(4) as pool: rows=list(pool.map(episode,jobs))
    summary=read(SRC/'AUDIT_SUMMARY.json')
    seeds={}
    for split,n in COUNTS.items():
        rs=[r for r in rows if r['split']==split]
        seeds[split]={r['seed'] for r in rs}
        check(len(rs)==len(seeds[split])==n and {r['slot'] for r in rs}==set(range(n)),split)
        if split!='train':
            name=f'{split}_cases_{n}'
            files=list((SRC/name).glob('*.json'))
            check(len(files)==n and {read(p)['seed'] for p in files}==seeds[split],name)
            shutil.copytree(SRC/name,STAGE/name,copy_function=os.link)
    check(not any(seeds[a]&seeds[b] for a,b in combinations(COUNTS,2)),SRC)
    write(STAGE/'episode_audits.json',rows)
    write(STAGE/'AUDIT_SUMMARY.json',dict(summary,total=650,passed=650,pass_rate=1.,
          import_verified=650,complete_ok=650,hdf5_ok=650,original=str(SRC),
          original_audit_sha256=sha(SRC/'AUDIT_SUMMARY.json'),episode_audits_sha256=sha(STAGE/'episode_audits.json')))
    # Only the temporary index symlink is moved; its target is never renamed.
    DST.rename(TOP/'_meta/legacy_initial_index')
    try: STAGE.rename(DST)
    except BaseException:
        (TOP/'_meta/legacy_initial_index').rename(DST)
        raise
    print(json.dumps(read(DST/'AUDIT_SUMMARY.json')),flush=True)
if __name__=='__main__': main()
