"""Check first-episode head RGB for the 909000000 cold-start regression fixture.

Run after rendering the case in a new process:
    python mj_code/tests/audit_link3_rgb.py /path/to/case
For a TCP replay of the same poses, pass --left-image and --right-image
with the returned head frames. Use that case's batch camera calibration.
"""
import argparse
import contextlib
import json
from pathlib import Path

import numpy as np


# Only one arm is in view at each of these poses.
PROBES = (('left', 100), ('right', 185))


def projected_rgb(rgb, points, cv_from_mesh, intrinsics):
    xyz = points @ cv_from_mesh[:3, :3].T + cv_from_mesh[:3, 3]
    xyz = xyz[(xyz[:, 2] > 0.01) & (xyz[:, 2] < 100)]
    uvz = xyz @ intrinsics.T
    u, v = np.rint(uvz[:, :2] / uvz[:, 2:]).astype(int).T
    h, w = rgb.shape[:2]
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    values = rgb[v[inside], u[inside]]
    return {
        'in_frame': len(values),
        'sampled': len(points),
        'mean_rgb': values.mean(axis=0).round(2).tolist() if len(values) else None,
        'fraction_below_120': float((values.mean(axis=1) < 120).mean()) if len(values) else 0.,
        'frame_mean_rgb': rgb.mean(axis=(0, 1)).round(2).tolist(),
    }


def visible_black(row):
    # The fixture has joint overlap and antialiased edges even when rendered correctly.
    # Require non-zero anodized shading and non-black whole frame so dead/all-black renders fail.
    frame_rgb = row.get('frame_mean_rgb')
    non_black_frame = True if frame_rgb is None else max(frame_rgb) >= 20.0
    return (row['in_frame'] >= 500 and bool(row['mean_rgb'])
            and min(row['mean_rgb']) >= 15.0 and max(row['mean_rgb']) < 120
            and row['fraction_below_120'] > 0.8 and non_black_frame)


def audit(case, images):
    import cv2
    from pxr import Usd, UsdGeom

    if json.loads((case / 'case.json').read_text())['seed'] != 909000000:
        raise ValueError('The two poses and color limits are specific to seed 909000000')
    ep = case / 'episode'
    calibration = json.loads((ep / 'camera_calibration.json').read_text())
    stage = Usd.Stage.Open(str(case / 'scene.usda'))
    transforms = UsdGeom.XformCache()
    rows = {}
    with contextlib.ExitStack() as stack:
        poses = stack.enter_context(np.load(ep / 'poses.npz'))
        snap = stack.enter_context(np.load(ep / 'rgb_snapshots.npz')) if any(img is None for img in images) else None
        names = list(poses['link_names'])
        for (side, frame), image in zip(PROBES, images, strict=True):
            body = stage.GetPrimAtPath(f'/World/Robots/{side}/link3')
            mesh_name = 'link3' if side == 'left' else 'link3_001'
            mesh = UsdGeom.Mesh.Get(stage, body.GetPath().AppendPath('Visual/' + mesh_name))
            if image:
                bgr = cv2.imread(str(image))
            else:
                start, end = snap['head_camera_offsets'][frame:frame + 2]
                bgr = cv2.imdecode(snap['head_camera_bytes'][start:end], cv2.IMREAD_COLOR)
            cam = calibration[frame]['cameras']['head_camera']
            if bgr is None or tuple(bgr.shape[1::-1]) != tuple(cam['output_wh']):
                raise ValueError(f'Invalid {side} head image at frame {frame}')
            mesh_to_body = transforms.ComputeRelativeTransform(mesh.GetPrim(), body)[0]
            world_from_body = poses['link_mats'][frame, names.index(side + '_link3')]
            cv_from_mesh = np.linalg.solve(cam['world_from_cv'], world_from_body @ np.asarray(mesh_to_body).T)
            rows[side] = dict(frame=frame, **projected_rgb(
                bgr[:, :, ::-1], np.asarray(mesh.GetPointsAttr().Get())[::20],
                cv_from_mesh, np.asarray(cam['K'])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    parser.add_argument('--left-image', type=Path)
    parser.add_argument('--right-image', type=Path)
    args = parser.parse_args()
    if bool(args.left_image) != bool(args.right_image):
        parser.error('supply both TCP frames together')
    rows = audit(args.case.resolve(), [args.left_image, args.right_image])
    print(json.dumps(rows, indent=2))
    return int(not all(visible_black(row) for row in rows.values()))


if __name__ == '__main__':
    raise SystemExit(main())
