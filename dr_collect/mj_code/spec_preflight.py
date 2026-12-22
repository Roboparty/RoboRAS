"""Preflight recovery boundaries on committed episodes while the remaining renders wait."""
import json
from pathlib import Path
from collect_spec import export,manifests
from verify_training import DATA,TMPL,TV,check
from spec_physics import dump

def main():
    test=TV/'preflight_committed'/'h5view'
    test.mkdir(exist_ok=True,parents=True)
    rows=json.loads((DATA/'physics.json').read_text())
    committed=[export(r,DATA) for r in rows if (DATA/r['split']/Path(r['case']).parent.name/'COMPLETE.json').exists()]
    for r in committed:
        rel=Path(r['relative'])/'episode.hdf5'
        (test/rel).parent.mkdir(parents=True,exist_ok=True)
        if not (test/rel).exists():(test/rel).hardlink_to(DATA/rel)
    manifests(test,committed)
    cfg=json.loads((TMPL/'td_lnvc003_config.json').read_text())
    expected=sum(r['kind']=='recovery' for r in committed)
    dump(test/'unit.json',check(test,TMPL/'td_lnvc003_source',cfg,expected))

if __name__=='__main__':main()
