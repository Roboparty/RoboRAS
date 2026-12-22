from batch import ATT,H,read,batch
import json,random
from regression import manifest,DEV
if __name__=='__main__':
    exclude=set(manifest())|DEV
    pool=sorted(p.parent.name for p in ATT.glob('*/outcome.json') if p.parent.name not in exclude and read(p)['skus']==[8,16])
    slots=random.Random(480321).sample(pool,32)
    (H/'holdout_manifest.json').write_text(json.dumps(slots,indent=2))
    stats={}
    for version in ['partner','baseline']:
        rows=batch([(s,105 if version=='partner' else 115,12 if version=='partner' else 0,version) for s in slots],'holdout',24)
        stats[version]=dict(n=len(rows),compose=sum(r['compose'] for r in rows),passed=sum(r['passed'] for r in rows),slots=[r['slot'] for r in rows if r['passed']])
    (H/'holdout_results.json').write_text(json.dumps(stats,indent=2))

