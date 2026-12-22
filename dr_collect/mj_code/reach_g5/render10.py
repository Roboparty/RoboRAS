"""Render the final ten on a lease-locked and twice-probed idle 4090."""
import sys,fcntl
from pathlib import Path
from datetime import datetime
from batch import read,H
sys.path.insert(0,str(H.parent))
from collect_spec import export
from spec_render import boards,apps,query,render
from spec_physics import dump
def main():
    out=H/'acceptance'
    out.mkdir(exist_ok=True)
    rows=read(H/'render_final.json')
    assert len(rows)==10 and all(r['passed'] for r in rows)
    remaining=[r for r in rows if not (out/r['split']/r['slot']/'COMPLETE.json').exists()]
    if remaining:
        b=boards(); a=apps(); names={int(i):n for i,n in query(['--query-gpu=index,name'])}
        for g,(u,m,v) in b.items():
            if 'RTX 4090' not in names[g] or m>=100 or v!=0 or u in a.values():continue
            with (Path('/data/roboras/run/rpwam-gpu-leases')/f'gpu-{g}.lock').open('a') as fp:
                try:fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                sub=out/('render-'+datetime.now().strftime('%Y%m%d_%H%M%S'))
                render(remaining,[g],1,sub)
                break
        else:
            dump(out/'waiting.json',dict(time=datetime.now().isoformat(),boards=b,apps=a,names=names))
            print('NO_IDLE_4090');return 75
    for r in rows:
        e=export(r,out)
        assert e['camera_sync']['peak_pose_matrix_error']<=5e-5
    dump(out/'complete_paths.json',[str(out/r['split']/r['slot']/'COMPLETE.json') for r in rows])
    return 0
if __name__=='__main__':sys.exit(main())

