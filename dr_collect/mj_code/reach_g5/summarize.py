"""Summarize the paired experiment and select ten passing scenes for render."""
import json,sys
from collections import Counter,defaultdict
from batch import H,read
import numpy as np
from scipy.stats import binomtest
def dump(name,value): (H/name).write_text(json.dumps(value,indent=2))
def grid(xys):
    out={}
    for arm in ('left','right'):
        pts=np.array([v[arm] for v in xys]).reshape((-1,2))
        g=np.histogram2d(abs(pts[:,0]),pts[:,1],bins=[[.15,.22,.28,.365],[-.195,-.13,-.06,.055]])[0].astype(int)
        out[arm]=dict(n=len(pts),y_min_m=float(pts[:,1].min()) if len(pts) else None,y_max_m=float(pts[:,1].max()) if len(pts) else None,
                      near=int(sum(pts[:,1]<-.13)),front=int(sum(pts[:,1]>0)),x_by_y=g.tolist())
    return out
def run():
    partner='--partner' in sys.argv
    slots=read(H/'manifest.json')
    versions={}
    for v in ('baseline','candidate'):
        rows={}
        for n in slots:
            root=H/'runs/paired'/v/n
            if partner and v=='candidate' and read(root/'outcome.json')['skus']==[8,16]:
                root=H/'runs/paired/partner'/n
            r=read(root/'outcome.json')
            path=root/'case'
            objs=read(path/'domain_randomization.json')['plan']['objects']
            r['layout']={k:[o['arm'],o['xy_m'],o['yaw_deg']] for k,o in objs.items()}
            if r['compose']:
                r['xy']={o['arm']:o['initial_xy'] for o in read(path/'scene.json')['objects']}
            if r['passed']:
                r['max_dq_level']=max(np.max(abs(np.subtract(a['q'],b['q']))) for p in read(path/'episode/plan.json')['objects'] for a,b in zip(p['phases'],p['phases'][1:]) if b['phase'] in ('approach','close') or (b['phase']=='pregrasp' and a['phase']=='ready'))
            rows[n]=r
        versions[v]=rows
    assert all(versions['candidate'][s]['layout']==versions['baseline'][s]['layout'] for s in slots)
    result={}
    for group in ('all','non8','sku8','8,16','12,8','0,8','sku8_recovery','non8_recovery'):
        idx=[s for s in slots if (lambda r:group=='all' or group=='non8' and 8 not in r['skus'] or group=='sku8' and 8 in r['skus'] or group==','.join(map(str,r['skus'])) or group=='sku8_recovery' and r['kind']=='recovery' and 8 in r['skus'] or group=='non8_recovery' and r['kind']=='recovery' and 8 not in r['skus'])(versions['candidate'][s])]
        st=result[group]={}
        for v,rows in versions.items():
            pop=[rows[s] for s in idx];yes=[r for r in pop if r['passed']]
            st[v]=dict(n=len(pop),compose=sum(r['compose'] for r in pop),physics=len(yes),
             kind_counts=dict(Counter(r['kind'] for r in pop)),pass_kinds=dict(Counter(r['kind'] for r in yes)),
             accepted=grid([r['xy'] for r in yes]),max_dq_level=max((r['max_dq_level'] for r in yes),default=None))
        gains=sum(versions['candidate'][s]['passed'] and not versions['baseline'][s]['passed'] for s in idx)
        losses=sum(not versions['candidate'][s]['passed'] and versions['baseline'][s]['passed'] for s in idx)
        st['paired']=dict(gained=gains,lost=losses,delta_pp=(gains-losses)*100/len(idx),p_exact_mcnemar=binomtest(gains,gains+losses).pvalue if gains+losses else 1.0)
    dump('comparison_final.json' if partner else 'comparison.json',result)
    candidates=[r for r in versions['candidate'].values() if r['passed']]
    seen=set();pick=[]
    def tag(r):
        f={','.join(map(str,r['skus'])),r['kind']}
        for side,(_,y) in r['xy'].items():
            if y<-.13: f.add(side+' near')
            if y>0: f.add(side+' front')
        if 8 in r['skus'] and r['kind']=='recovery':f.add('8 recovery')
        return f
    while len(pick)<min(10,len(candidates)):
        r=max((r for r in candidates if r not in pick),key=lambda r:len(tag(r)-seen))
        seen.update(tag(r));pick.append(r)
    dump('render_final.json' if partner else 'render_selection.json',pick)
    print(json.dumps({g:{v:[s[v]['n'],s[v]['compose'],s[v]['physics']] for v in versions} for g,s in result.items()}))
    print('render tags',sorted(seen))
if __name__=='__main__':run()

