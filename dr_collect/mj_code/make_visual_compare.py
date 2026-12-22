"""Generate side-by-side visual parity grids comparing MuJoCo->Isaac 6.1 vs 1325 PhysX references."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

CAMERAS = ('head_camera', 'left_camera', 'right_camera')


def decode_snap(npz_path: Path, cam: str, idx: int) -> np.ndarray:
    with np.load(npz_path, allow_pickle=False) as z:
        offs = z[f'{cam}_offsets']
        raw = z[f'{cam}_bytes'][int(offs[idx]):int(offs[idx + 1])]
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keys', nargs='+', default=[
        'fast-G1-H021', 'fast-G3-H021', 'fast-G5-H021', 'fast-G5-H173',
        'mid-G3-H021', 'mid-G5-H021', 'mid-G5-H173',
    ])
    ap.add_argument('--work', type=Path, default=Path('/data/roboras/ras_mj_isaac61_1325/work'))
    ap.add_argument('--ref', type=Path, default=Path('/data/roboras/ras_mj_isaac61_1325/ref_physx'))
    ap.add_argument('--out', type=Path, default=Path('/data/roboras/ras_mj_isaac61_1325/visual_compare'))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    summary = {}
    for key in args.keys:
        mj_snap = args.work / key / 'case/episode/rgb_snapshots.npz'
        px_snap = args.ref / key / 'attempt/case/episode/rgb_snapshots.npz'
        if not mj_snap.exists() or not px_snap.exists():
            continue
        with np.load(mj_snap, allow_pickle=False) as z1, np.load(px_snap, allow_pickle=False) as z2:
            n_m = len(z1['head_camera_offsets']) - 1
            n_p = len(z2['head_camera_offsets']) - 1
        n = min(n_m, n_p)
        diffs_all = {c: [] for c in CAMERAS}
        for fi in range(n):
            for c in CAMERAS:
                im_m = decode_snap(mj_snap, c, fi).astype(np.float32)
                im_p = decode_snap(px_snap, c, fi).astype(np.float32)
                diffs_all[c].append(float(np.mean(np.abs(im_m - im_p))))

        pick = [0, min(45, n - 1), min(110, n - 1), n - 1]
        rows = []
        for fi in pick:
            mj_strip = np.hstack([decode_snap(mj_snap, c, fi) for c in CAMERAS])
            px_strip = np.hstack([decode_snap(px_snap, c, fi) for c in CAMERAS])
            diff_strip = np.clip(np.abs(mj_strip.astype(np.int16) - px_strip.astype(np.int16)) * 3, 0, 255).astype(np.uint8)
            cv2.putText(mj_strip, f'{key} f={fi} MuJoCo+Isaac6.1', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.putText(px_strip, f'{key} f={fi} PhysX 1325 Ref', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.putText(diff_strip, f'3x |Diff| f={fi}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            rows.append(np.vstack([mj_strip, px_strip, diff_strip]))

        out_png = args.out / f'{key}_parity_grid.png'
        cv2.imwrite(str(out_png), np.vstack(rows))
        summary[key] = {
            'n_mj': n_m, 'n_px': n_p,
            'frame0_mean_abs_diff': {c: round(diffs_all[c][0], 2) for c in CAMERAS},
            'median_all_frames_diff': {c: round(float(np.median(diffs_all[c])), 2) for c in CAMERAS},
            'png': str(out_png),
        }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
