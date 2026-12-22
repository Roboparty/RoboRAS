import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

CODE = Path('/data/roboras/ras_mj_isaac61_1325/mj_code')
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / 'reach_g5'))

from spec_render import render
from collect_spec import export
from spec_physics import dump

OUT = CODE / 'reach_g5/acceptance_recovery_v2_pilot'
if OUT.exists():
    # fix any chmod 000 screenshots dir if present before removing
    subprocess.run(['chmod', '-R', 'u+rwx', str(OUT)], stderr=subprocess.DEVNULL)
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)

sel = json.loads((CODE / 'reach_g5/runs/recovery_v2_pilot/render_selection.json').read_text())
rows = []
for s in sel:
    slot = f"rec-{s['slot_id']:02d}-{s['mode'][:7]}-sku{s['sku']}"
    rows.append(dict(kind='recovery', split='train', slot=slot, sku=s['sku'], arm=s['arm'],
                     mode=s['mode'], obj_i=s['obj_i'], case=s['case']))

res = render(rows, [4], 4, OUT / 'render_run')
print("RENDER_RESULT:", json.dumps(res, indent=2), flush=True)

exported = []
for r in rows:
    e = export(r, OUT)
    assert e['camera_sync']['peak_pose_matrix_error'] <= 5e-5
    ep_dir = OUT / r['split'] / r['slot']
    fo = json.loads((Path(r['case']) / 'episode/fault_observation.json').read_text())
    gc = json.loads((Path(r['case']) / 'episode/gripper_constraints.json').read_text())
    exported.append(dict(
        slot=r['slot'], mode=r['mode'], arm=r['arm'], sku=r['sku'], obj_i=r['obj_i'],
        ep_dir=str(ep_dir), k=e['train_start_index'], actions=e['actions'],
        camera_sync_err=e['camera_sync']['peak_pose_matrix_error'],
        max_finger_center_shift_mm=gc['max_finger_center_shift_mm'],
        w_before_lift_mm=round(fo['w_before_lift_mm'], 2),
        w_at_k_mm=round(fo['measured_w_at_k_m'] * 1000.0, 2),
        slipped_during_lift=fo['slipped_during_lift'],
        contact_N=round(fo['peak_contact_N'], 1),
        shift_mm=round(fo['displacement_m'] * 1000.0, 2),
        tilt_deg=round(fo['tilt_deg'], 2),
        review_mp4=str(ep_dir / 'review.mp4'),
    ))
summary = dict(render=res, episodes=exported)
dump(OUT / 'pilot_render_summary.json', summary)
print("EXPORT_OK:", len(exported), flush=True)
