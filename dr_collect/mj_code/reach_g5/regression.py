import argparse, json, random
from collections import defaultdict
from batch import ATT,H,read,batch
DEV={'clean-00001-700000081','clean-00004-700000004','clean-00005-700000685'}
def manifest():
    path=H/'manifest.json'
    if path.exists():return read(path)
    pools=defaultdict(list)
    for p in sorted(ATT.glob('*/outcome.json')):
        if p.parent.name in DEV: continue
        r=read(p)
        pools[tuple(r['skus']),r['kind']].append(p.parent.name)
    rng=random.Random(1203); slots=[]
    for pair in sorted({k[0] for k in pools}):
        group=[]
        for kind,n in [('recovery',7),('eval',5),('clean',14)]:
            names=pools[pair,kind].copy();rng.shuffle(names);group.extend(names[:n])
        more=sorted(set(sum([pools[pair,k] for k in ('clean','eval','recovery')],[]))-set(group))
        group+=rng.sample(more,26-len(group)); slots+=group
    rng.shuffle(slots)
    assert len(slots)==len(set(slots))==208
    path.write_text(json.dumps(slots,indent=2));return slots
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('version');p.add_argument('h',type=int);p.add_argument('d',type=int);p.add_argument('workers',type=int)
    a=p.parse_args()
    batch([(n,a.h,a.d,a.version) for n in manifest()],'paired',a.workers)

