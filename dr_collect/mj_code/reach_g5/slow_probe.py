"""Diagnostic only: run SKU 8 lift at a lower cruise cap, keeping all dense gates."""
import os,sys,runpy
from pathlib import Path
import dense_motion as dm
base=dm.sample_dense_commands
def slow(p,q,w):
    rows=base(p,q,w)
    if p.get('v3_sku')==8:
        start=next(r['q'] for r in p['phases'] if r['phase']=='close')
        old=dm.CRUISE_RAD_S
        try:
            dm.CRUISE_RAD_S=.45
            replacement=dm._sample_group(start,[r for r in p['phases'] if r['phase']=='lift'],False)[0]
        finally:dm.CRUISE_RAD_S=old
        for row in rows:
            if row['phase']=='lift':row.update(replacement)
    return rows
dm.sample_dense_commands=slow
path=Path(__file__).resolve().parents[1]/'run_r6_mujoco.py'
sys.path.insert(0,str(path.parent))
runpy.run_path(str(path),run_name='__main__')

