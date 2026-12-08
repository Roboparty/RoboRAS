"""Native RoboRAS layered fit, with progress and immutable output hashes."""
import json
import time
from pathlib import Path
from ras.robots.piper.calibration.selection import solve_layered
from check_board_relocation import ROOT, sha


def main():
    folder=ROOT/'full-calibration-01/solve1'
    taskfile=folder/'task.json'
    out=folder/'calibration.json'
    if out.exists():raise FileExistsError(out)
    data=json.loads(taskfile.read_text())
    contract=json.loads((ROOT/'full-calibration-01/contract.json').read_text())
    for name,digest in contract['source_sha256'].items():
        if '/recal-paper-map-20261125/code/' in name and sha(Path(name))!=digest:
            raise RuntimeError('Solver source changed after freeze: '+name)
    started=time.time()
    with (folder/'fit-progress.jsonl').open('x',buffering=1) as log:
        def progress(row):
            f=row['fold'];p=f.get('parameters',{});s=f.get('candidate',{}).get('wrist') or {}
            item=dict(elapsed_s=time.time()-started,side=row['side'],candidate=row['candidate'],
                      kind=row['kind'],fold=f.get('split'),rms_px=s.get('corner_rms_px'),
                      converged=p.get('optimizer',{}).get('success'),error=f.get('error'))
            log.write(json.dumps(item)+'\n');print(json.dumps(item),flush=True)
        result=solve_layered(data,progress=progress)
    wrapper=dict(schema='ras/calibration/1',mode='layered',accepted=False,deployed=False,
                 units=dict(length='m',angle='rad'),source_sha256=sha(taskfile),
                 solver_result=result,cameras={},rigs={},robot=dict(model='piper-dual',arms=['left','right']))
    with out.open('x') as f:json.dump(wrapper,f,ensure_ascii=False,indent=1)
    receipt=dict(calibration_sha256=sha(out),task_sha256=sha(taskfile),head_sha256=sha(folder/'head.json'),
                 frozen_at_unix_s=time.time(),elapsed_s=time.time()-started,success=result['success'],
                 selected={s:a['selected'] for s,a in result['arms'].items()},
                 next_step='Fresh independent validation; do not refit on its observations')
    with (folder/'freeze.json').open('x') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt,indent=2),flush=True)
    if not result['success']:raise SystemExit(2)


if __name__=='__main__':main()
