"""Audit actual central bytes as each finished release arrives; never acquires GPUs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import h5py
from ablation_publish import BAKES,META,RAW,TOP,audit,oldseeds,read,sha,dump,stamp

SPLITS=('train','eval','val')
def verify(p,src=None):
    summary=read(p/'AUDIT_SUMMARY.json')
    legacy=p.name.startswith('15_')
    rows=[ep for split in SPLITS for ep in (p/split).iterdir()]
    def check(ep):
        complete=read(ep/'COMPLETE.json')
        hd=ep/'episode.hdf5'
        digest=sha(hd)
        assert digest==complete['episode_sha256'],ep
        with h5py.File(hd) as f:
            if legacy:
                assert len(f['timestamp/observation'])==read(ep/'independent-audit.json')['export']['frames']
            else:
                assert f.attrs['scene_seed']==complete['scene_seed'] and len(f['signals/state'])==complete['observations']
                assert digest==complete['artifact_sha256']['episode.hdf5'] and complete['goal']['recorded_success']
                assert read(ep/'metadata.json')=={k:v for k,v in complete.items() if k!='artifact_sha256'}
        if src:
            parent=src/ep.parent.name/ep.name
            if ep.parent.name=='train':
                assert complete['parent_complete_sha256']==sha(parent/'COMPLETE.json')
                assert complete['artifact_sha256']['aug_2d_meta.json']==sha(ep/'aug_2d_meta.json')
            else: assert hd.samefile(parent/'episode.hdf5') and (ep/'COMPLETE.json').samefile(parent/'COMPLETE.json')
        return True
    with ThreadPoolExecutor(4) as pool: assert sum(pool.map(check,rows))==650
    if src:
        for sub in ('eval_cases_100','val_cases_50'):
            assert all(f.samefile(src/sub/f.name) for f in (p/sub).iterdir())
    return dict(central_hdf5_hash_and_schema_ok=650,source_bound=bool(src),source=str(src) if src else None,
                receipts_sha256=summary['episode_audits_sha256'])

def main():
    todo={RAW[n]:None for n in RAW}
    todo.update({s:RAW[n] for n,s in BAKES.items()});todo['15_roboras_zengxiang_legacy']=None
    out=META/'central_receipts';out.mkdir(exist_ok=True)
    forbidden=oldseeds()
    while todo:
        for name,src in list(todo.items()):
            p=TOP/name
            if not (p/'AUDIT_SUMMARY.json').is_file():continue
            record=out/(p.name+'.json')
            if not record.exists():
                proof=audit(p,forbidden)
                proof.update(verify(p,TOP/src if src else None),verified_at=stamp())
                dump(record,proof)
                print(stamp(),p.name,'verified',flush=True)
            del todo[name]
        if todo:time.sleep(30)
if __name__=='__main__':main()
