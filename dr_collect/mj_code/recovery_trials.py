"""Run a fixed grid of fault offsets against paired H021 calibration cases."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent


def trial(job):
    run, group, i, offset = job
    template = ROOT / 'work-gate14-2220' / f'fast-{group}-H021' / 'case'
    case = run / 'trials' / f'{group}-{i:02d}' / 'case'
    case.mkdir(parents=True)
    for p in [template/'scene.usda', *template.glob('*.json')]:
        if p.name not in ('gpu_binding_readback.json', 'model.map.json'):
            shutil.copy2(p, case/p.name)
    start = time.monotonic()
    with (case.parent/'cpu.log').open('w') as log:
        rc = subprocess.run([sys.executable, str(CODE/'run_r6_mujoco.py'), '--case', str(case),
                             '--recovery-offset-m', str(offset)], stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES='')).returncode
    lines = (case.parent/'cpu.log').read_text().strip().splitlines()
    branch = case/'episode/branch_start.json'
    branch_s = time.monotonic()-json.loads(branch.read_text())['monotonic_s'] if branch.exists() else None
    result = json.loads(lines[-1]) if lines and lines[-1].startswith('{') else {}
    row = dict(group=group, offset_m=offset, passed=rc==0, case=str(case), elapsed_s=time.monotonic()-start,
               branch_s=branch_s, result=result, reason=None if rc==0 else lines[-1] if lines else f'exit {rc}')
    (case.parent/'outcome.json').write_text(json.dumps(row, indent=2))
    return row


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path)
    ap.add_argument('--groups', nargs='+', default=['G1','G4','G5'])
    ap.add_argument('--offsets', nargs='+', type=float, required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    run = a.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    (run/'packages').symlink_to(ROOT/'packages', target_is_directory=True)
    jobs = [(run,g,i,v) for g in a.groups for i,v in enumerate(a.offsets)]
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(trial,jobs))
    (run/'trials.json').write_text(json.dumps(rows,indent=2))
    print(f'{sum(r["passed"] for r in rows)}/{len(rows)} passed')
