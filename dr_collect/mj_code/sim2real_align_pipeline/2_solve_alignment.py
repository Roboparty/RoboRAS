"""Multi-pose Sim2Real calibration solver (fits strictly on calibration split + home).

Pipeline order:
- Stage 0: Two-depth wrist camera anchoring (close-range gripper fingers + far-field home table horizon)
           & calibrated real intrinsics (`wrist_camera_delta_6dof` on `T_link6_camera`).
- Stage A: Fit `cam_high` micro-extrinsics and base / 5-DOF (`j1..j5`) + 1-DOF (`j6`) adjustments.
- Stage B: Coherently align per-side 6-DOF visual wrist brackets & D435 housing (`head_camera` targets).
"""
from __future__ import annotations

import argparse
import importlib
import os
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
import table_edge
from scipy.ndimage import binary_fill_holes
from scipy.optimize import minimize, minimize_scalar, least_squares
from scipy.spatial.transform import Rotation

guard = importlib.import_module('4_daily_recal_guard')

H, W = 360, 640
DARK_LINKS = ['base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'gripper_base', 'link7', 'link8']
FINGER_LINKS = ('gripper_base', 'link7', 'link8')


def se3_from_6dof(vec6) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_rotvec(np.asarray(vec6[3:6], dtype=np.float64)).as_matrix()
    T[:3, 3] = np.asarray(vec6[0:3], dtype=np.float64)
    return T


def vec6_from_se3(T: np.ndarray) -> np.ndarray:
    rotvec = Rotation.from_matrix(np.asarray(T[:3, :3], dtype=np.float64)).as_rotvec()
    return np.r_[np.asarray(T[:3, 3], dtype=np.float64), rotvec]


def triangulate_mesh(mesh_prim):
    m = UsdGeom.Mesh(mesh_prim)
    pts = np.asarray(m.GetPointsAttr().Get(), dtype=np.float64)
    cnts = np.asarray(m.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    idx = np.asarray(m.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    if np.all(cnts == 3):
        tris = idx.reshape(-1, 3)
    else:
        tris_l, cur = [], 0
        for c in cnts:
            for k in range(1, c - 1):
                tris_l.append([idx[cur], idx[cur + k], idx[cur + k + 1]])
            cur += c
        tris = np.asarray(tris_l, dtype=np.int32)
    return pts, tris


def load_link_meshes(stage, prim_root, exclude=(), max_tris=350):
    M_root_inv = np.linalg.inv(
        np.asarray(UsdGeom.Xformable(prim_root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64).T
    )
    fast, full = [], []
    for p in Usd.PrimRange(prim_root):
        s = str(p.GetPath())
        if not p.IsA(UsdGeom.Mesh) or 'Collision' in s or any(ex in s for ex in exclude):
            continue
        pts, tris = triangulate_mesh(p)
        if not len(pts) or not len(tris):
            continue
        M_rel = M_root_inv @ np.asarray(
            UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64
        ).T
        wpts = (M_rel[:3, :3] @ pts.T).T + M_rel[:3, 3]
        full.append((wpts, tris))
        fast.append((wpts, tris[:: max(1, len(tris) // max_tris)]))
    return fast, full


def rasterize_solid(mats_and_items, T_cw, K, z_near: float = 0.04, dist_coeffs=None) -> np.ndarray:
    mask = np.zeros((H, W), dtype=np.uint8)
    for M_wl, items in mats_and_items:
        T_cl = T_cw @ M_wl
        for pts, tris in items:
            pc = (T_cl[:3, :3] @ pts.T).T + T_cl[:3, 3]
            keep = pc[tris, 2].min(axis=1) > z_near
            if not np.any(keep):
                continue
            uv = table_edge.project_points(pc, K, dist_coeffs)
            polys = np.rint(uv[tris[keep]]).astype(np.int32)
            in_view = (
                (polys[:, :, 0].max(axis=1) >= 0)
                & (polys[:, :, 0].min(axis=1) < W)
                & (polys[:, :, 1].max(axis=1) >= 0)
                & (polys[:, :, 1].min(axis=1) < H)
            )
            polys = polys[in_view]
            if len(polys):
                cv2.polylines(mask, list(polys), True, 255, thickness=1)
    if np.any(mask):
        m = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        for col in (0, W - 1):
            ys = np.where(m[:, col] > 0)[0]
            if len(ys) > 1:
                m[ys.min() : ys.max() + 1, col] = 255
        for row in (0, H - 1):
            xs = np.where(m[row, :] > 0)[0]
            if len(xs) > 1:
                m[row, xs.min() : xs.max() + 1] = 255
        mask = cv2.erode(binary_fill_holes(m > 0).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    return mask


def outer_boundary(mask_u8: np.ndarray) -> np.ndarray:
    return (mask_u8 > 0) & (cv2.erode(mask_u8, np.ones((3, 3), np.uint8)) == 0)


def inner_boundary(mask_u8: np.ndarray) -> np.ndarray:
    bnd = outer_boundary(mask_u8)
    bnd[H - 3 :, :] = False
    bnd[:, :2] = False
    bnd[:, W - 2 :] = False
    return bnd


def largest_cc(bin_u8: np.ndarray, min_area: int = 180) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats((bin_u8 > 0).astype(np.uint8), connectivity=8)
    out = np.zeros_like(bin_u8)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def load_real_intrinsics(
    real_cap: dict,
    real_dir: Path,
    rt,
    source: str = 'roboras',
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, dict]]:
    """Load real 640x360 calibrated camera intrinsics and distortion for left/right wrist cameras."""
    wc = None
    wc_path = real_dir / 'workcell.json'
    if wc_path.is_file():
        wc = json.loads(wc_path.read_text(encoding='utf-8'))

    K_map, D_map, meta_map = {}, {}, {}
    for side in ('left', 'right'):
        rk = f'{side}_wrist'
        if source == 'roboras':
            nat = rt.cameras[rk]['native']
            iw, ih = float(nat['width']), float(nat['height'])
            Kn = np.asarray(nat['K'], dtype=np.float64)
            sx, sy = W / iw, H / ih
            fx, fy = float(Kn[0, 0]) * sx, float(Kn[1, 1]) * sy
            cx, cy = float(Kn[0, 2]) * sx, float(Kn[1, 2]) * sy
            coeffs = [float(x) for x in nat['D'][:5]]
            src_tag = 'roboras_pkg_native'
        else:
            raw = real_cap.get('intrinsics', {}).get(rk)
            if raw and all(k in raw for k in ('fx', 'fy', 'ppx', 'ppy')):
                rw = float(raw.get('width', W))
                rh = float(raw.get('height', H))
                sx, sy = W / rw, H / rh
                fx, fy = float(raw['fx']) * sx, float(raw['fy']) * sy
                cx, cy = float(raw['ppx']) * sx, float(raw['ppy']) * sy
                coeffs = [float(x) for x in raw.get('coeffs', [0.0] * 5)[:5]]
                src_tag = 'real_capture'
            elif wc and side in wc.get('cameras', {}):
                cam_wc = wc['cameras'][side]
                iw, ih = cam_wc.get('image_size', [1280, 720])
                Kw = np.asarray(cam_wc['K'], dtype=np.float64)
                sx, sy = W / float(iw), H / float(ih)
                fx, fy = float(Kw[0, 0]) * sx, float(Kw[1, 1]) * sy
                cx, cy = float(Kw[0, 2]) * sx, float(Kw[1, 2]) * sy
                coeffs = [float(x) for x in cam_wc.get('D', [0.0] * 5)[:5]]
                src_tag = 'workcell_json'
            else:
                Kp = np.asarray(rt.cameras[rk]['authored_pinhole']['pinhole_K'], dtype=np.float64) / 2.0
                fx, fy, cx, cy = float(Kp[0, 0]), float(Kp[1, 1]), float(Kp[0, 2]), float(Kp[1, 2])
                coeffs = [0.0] * 5
                src_tag = 'authored_pinhole'
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        K_map[side] = K
        D_map[side] = np.asarray(coeffs, dtype=np.float64)
        meta_map[side] = {
            'width': W,
            'height': H,
            'fx': round(fx, 4),
            'fy': round(fy, 4),
            'cx': round(cx, 4),
            'cy': round(cy, 4),
            'coeffs': coeffs,
            'source': src_tag,
        }
    return K_map, D_map, meta_map


def _filter_finger_ccs(
    bin_u8: np.ndarray,
    nom_dil: np.ndarray | None,
    min_area: int,
    bottom_rows: int,
    require_bottom: bool,
) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats((bin_u8 > 0).astype(np.uint8), connectivity=8)
    out = np.zeros_like(bin_u8)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        comp = labels == i
        touches_bottom = bool(np.any(comp[H - bottom_rows :, :]))
        if require_bottom:
            keep = touches_bottom
        else:
            overlaps_nom = bool(nom_dil is not None and np.any(comp & (nom_dil > 0)))
            keep = touches_bottom or overlaps_nom
        if keep:
            out[comp] = 255
    return out


def extract_wrist_finger_mask_single(gray: np.ndarray, nom_mask: np.ndarray) -> np.ndarray:
    """Extract bottom-anchored dark fingers from a single wrist frame, suppressing attached Charuco squares."""
    nom_dil = cv2.dilate(nom_mask, np.ones((75, 75), np.uint8)) > 0
    dark = np.zeros((H, W), dtype=np.uint8)
    dark[185:, :] = (((gray[185:, :] < 82) & nom_dil[185:, :]).astype(np.uint8)) * 255
    b_frac = cv2.boxFilter((gray > 125).astype(np.float32), -1, (19, 19))

    for ksize, er_area in ((15, 80), (9, 80)):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        er = cv2.erode(dark, ker)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(er, connectivity=8)
        core = np.zeros_like(dark)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] >= er_area:
                comp = labels == i
                if np.any(comp[342:, :]):
                    core[comp] = 255
        rec = cv2.bitwise_and(cv2.dilate(core, ker), dark)
        rec[b_frac > 0.42] = 0
        out = _filter_finger_ccs(rec, nom_dil, min_area=200, bottom_rows=10, require_bottom=True)
        if np.any(out):
            return out
    return np.zeros((H, W), dtype=np.uint8)


def extract_wrist_finger_mask_group(grays: list[np.ndarray], nom_mask: np.ndarray) -> np.ndarray:
    """Extract clean fingers across same-width poses using 90th-percentile static-finger composite."""
    if len(grays) == 1:
        return extract_wrist_finger_mask_single(grays[0], nom_mask)
    g_comp = np.percentile(np.stack(grays, axis=0), 90, axis=0).astype(np.uint8)
    nom_dil = cv2.dilate(nom_mask, np.ones((75, 75), np.uint8)) > 0
    cand = np.zeros((H, W), dtype=np.uint8)
    cand[185:, :] = (g_comp[185:, :] < 92).astype(np.uint8) * 255
    opened = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return _filter_finger_ccs(opened, nom_dil, min_area=120, bottom_rows=12, require_bottom=False)


def _symmetric_mask_dt_iou(sim_mask: np.ndarray, real_bnd: np.ndarray, dt_real: np.ndarray, real_mask: np.ndarray) -> tuple[float, float]:
    sim_bnd = inner_boundary(sim_mask)
    if not np.any(sim_bnd) or not np.any(real_bnd):
        return 25.0, 0.0
    dt_sim = np.minimum(cv2.distanceTransform(255 - (sim_bnd.astype(np.uint8) * 255), cv2.DIST_L2, 3), 25.0)
    d_sr = float(dt_real[sim_bnd].mean())
    d_rs = float(dt_sim[real_bnd].mean())
    iou = float(np.logical_and(real_mask > 0, sim_mask > 0).sum() / max(1, np.logical_or(real_mask > 0, sim_mask > 0).sum()))
    return 0.5 * (d_sr + d_rs), iou


def measure_wrist_home_horizon(gray_img: np.ndarray, x0: int, x1: int, y0: int = 170, y1: int = 310) -> dict | None:
    """Detect the clean table-back horizon line v(u) = slope*(u - W/2) + intercept in a home wrist image."""
    patch = cv2.GaussianBlur(gray_img, (5, 5), 0)[y0:y1, x0:x1].astype(np.float32)
    grad = patch[4:, :] - patch[:-4, :]
    ys_rel = np.argmax(grad, axis=0) + 2
    peak_val = np.max(grad, axis=0)
    valid_cols = peak_val >= 6.0
    if int(valid_cols.sum()) < max(30, int(0.4 * (x1 - x0))):
        return None
    xs = np.arange(x0, x1, dtype=np.float64)[valid_cols] - (W * 0.5)
    ys = y0 + ys_rel[valid_cols].astype(np.float64) + 0.5

    best_inliers = None
    best_model = None
    n = len(xs)
    step = max(1, n // 18)
    for i in range(0, n - 1, step):
        for j in range(i + step, n, step):
            if abs(xs[j] - xs[i]) < 20.0:
                continue
            slope = (ys[j] - ys[i]) / (xs[j] - xs[i])
            if abs(slope) > 0.35:
                continue
            intercept = ys[i] - slope * xs[i]
            resid = np.abs(ys - (slope * xs + intercept))
            inl = resid < 2.5
            if best_inliers is None or int(inl.sum()) > int(best_inliers.sum()):
                best_inliers = inl
                best_model = (slope, intercept)

    if best_inliers is None or best_model is None:
        return None
    inlier_ratio = float(best_inliers.sum()) / float(x1 - x0)
    if inlier_ratio < 0.65 or int(best_inliers.sum()) < 35:
        return None
    xi, yi = xs[best_inliers], ys[best_inliers]
    slope, intercept = np.polyfit(xi, yi, 1)
    resid_mean = float(np.mean(np.abs(yi - (slope * xi + intercept))))
    if resid_mean >= 2.5:
        return None
    return {
        'window_x': [x0, x1],
        'slope': float(slope),
        'v_mid': float(intercept),
        'angle_deg': float(np.rad2deg(np.arctan(slope))),
        'inlier_ratio': round(inlier_ratio, 3),
        'residual_px': round(resid_mean, 3),
    }


def measure_best_home_horizon(gray_img: np.ndarray, windows: list[tuple[int, int]]) -> dict | None:
    for x0, x1 in windows:
        res = measure_wrist_home_horizon(gray_img, x0, x1, 170, 310)
        if res is not None:
            return res
    return None


def eval_wrist_horizon_proj(wh, T_cam_w, Ku, yz, dist_coeffs=None) -> dict | None:
    if wh is None:
        return None
    T_cw_w = np.linalg.inv(T_cam_w)
    eq = table_edge.project(yz, T_cam_w, Ku, dist_coeffs=dist_coeffs)
    if abs(eq[1]) < 1e-6:
        return None
    slope_s = -eq[0]/eq[1]
    v_mid_s = slope_s * W * .5 - eq[2]/eq[1]
    ang_s = float(np.rad2deg(np.arctan(slope_s)))
    dv = float(v_mid_s - wh['v_mid'])
    dang = float(ang_s - wh['angle_deg'])
    return {
        'v_mid_sim': round(float(v_mid_s), 2),
        'angle_sim_deg': round(ang_s, 3),
        'dv_px': round(dv, 2),
        'dang_deg': round(dang, 3),
    }


def build_real_targets(real_imgs, pose_names, sim_approx):
    bg = real_imgs['home']
    g_bg = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    can_bg_dil = cv2.dilate(cv2.Canny(cv2.GaussianBlur(g_bg, (3, 3), 0), 40, 110), np.ones((5, 5), np.uint8)) > 0
    h_vals = [40 + float(np.argmax(np.diff(g_bg[40:140, x0:x1].mean(axis=1)))) + 0.5 for x0, x1 in ((20, 180), (460, 620))]
    targets = {'horizon_v': float(np.mean(h_vals)), 'home': {}}
    for side, x0, x1 in (('left', 0, 115), ('right', 525, 640)):
        m = np.zeros((H, W), dtype=np.uint8)
        m[255:360, x0:x1] = ((g_bg[255:360, x0:x1] < 95).astype(np.uint8)) * 255
        m = largest_cc(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), min_area=80)
        can = cv2.Canny(cv2.GaussianBlur(g_bg, (3, 3), 0), 35, 100)
        can[:250, :] = 0
        if side == 'left':
            can[:, x1:] = 0
        else:
            can[:, :x0] = 0
        targets['home'][side] = {'mask': m > 0, 'dt': np.minimum(cv2.distanceTransform(255 - can, cv2.DIST_L2, 3), 25.0)}

    for pname in pose_names:
        img = real_imgs[pname]
        g_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        diff = np.abs(img.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
        not_home = ~((g_bg < 95) & (np.arange(H)[:, None] >= 250))
        can_fg = np.where(can_bg_dil, 0, cv2.Canny(cv2.GaussianBlur(g_img, (3, 3), 0), 35, 100)).astype(np.uint8)
        p_dict = {'sides': {}}
        for side in ('left', 'right'):
            roi = cv2.dilate(sim_approx[pname][side], np.ones((65, 65), np.uint8)) > 0
            if side == 'left':
                roi[:, 330:] = False
            else:
                roi[:, :310] = False
            dark = (g_img < 95) & ((g_bg >= 95) | (diff > 14)) & not_home & roi
            dark_clean = largest_cc(cv2.morphologyEx(dark.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), min_area=200)
            b, g, r = img[:, :, 0].astype(np.int16), img[:, :, 1].astype(np.int16), img[:, :, 2].astype(np.int16)
            neutral = (np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)) < 42
            w_raw = (g_img > 135) & neutral & (diff > 18) & not_home & roi
            w_clean = largest_cc(cv2.morphologyEx(w_raw.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), min_area=120)
            dt_side = np.minimum(cv2.distanceTransform(255 - np.where(roi, can_fg, 0).astype(np.uint8), cv2.DIST_L2, 3), 25.0)
            p_dict['sides'][side] = {'dark_mask': dark_clean > 0, 'white_mask': w_clean > 0, 'dt_side': dt_side}
        targets[pname] = p_dict
    return targets


def run_bounded(fn, x0, lo, hi, maxfev=380):
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    res = minimize(
        lambda x: fn(np.clip(x, lo, hi)) + 5000.0 * float(np.sum((x - np.clip(x, lo, hi)) ** 2)),
        np.clip(x0, lo, hi),
        method='Powell',
        options={'maxfev': int(maxfev), 'ftol': 1e-4, 'xtol': 1e-4},
    )
    return np.clip(res.x, lo, hi)


def infer_splits(real_cap: dict) -> tuple[list[str], list[str]]:
    cal, holdout = [], []
    for pname, meta in real_cap['poses'].items():
        if pname == 'home' or meta.get('split') == 'home':
            continue
        sp = meta.get('split')
        if sp is None:
            sp = 'holdout' if pname.startswith('holdout') else 'cal'
        if pname.startswith('holdout') and sp != 'holdout':
            raise ValueError(f'Conflicting split for {pname}')
        if sp not in ('cal', 'holdout'):
            raise ValueError(f'Unknown split: {sp}')
        (holdout if sp == 'holdout' else cal).append(pname)
    return cal, holdout


def cluster_by_gripper_width(poses: list[str], real_cap: dict, side: str, tol_m: float = 0.0025) -> list[list[str]]:
    items = sorted(poses, key=lambda p: float(real_cap['poses'][p]['arms'][side]['gripper_m']))
    groups: list[list[str]] = []
    for p in items:
        gm = float(real_cap['poses'][p]['arms'][side]['gripper_m'])
        if not groups or abs(gm - float(real_cap['poses'][groups[-1][0]]['arms'][side]['gripper_m'])) > tol_m:
            groups.append([p])
        else:
            groups[-1].append(p)
    return groups


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--real-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    _bundle_root = Path(__file__).resolve().parents[2]
    ap.add_argument('--pkg', type=Path, default=Path(os.environ.get('RP_PKG_DIR', str(_bundle_root / 'packages/rp121-calib1204/fast/package'))))
    ap.add_argument('--bracket-max-mm', type=float, default=12.0)
    ap.add_argument('--bracket-max-deg', type=float, default=8.0)
    ap.add_argument('--nominal-fingers', choices=('both','left','right','none'), default=None)
    ap.add_argument('--wrist-intrinsics', choices=('roboras', 'real_capture'), default='roboras')
    ap.add_argument('--daily-visual-only', action='store_true')
    ap.add_argument('--base-profile', type=Path, default=guard.BASE)
    ap.add_argument('--solve-scope', choices=('all_visual','head_only','left_wrist_only','right_wrist_only','wrists_only'), default='all_visual')
    ap.add_argument('--refit-wrist-slide', action='store_true')
    for kind,(mm,deg) in guard.BOUNDS.items():
        ap.add_argument(f'--inc-{kind}-mm', type=float, default=mm)
        ap.add_argument(f'--inc-{kind}-deg', type=float, default=deg)
    ap.add_argument('--out-profile', type=Path)
    args = ap.parse_args()
    daily = args.daily_visual_only
    if daily:
        if args.nominal_fingers not in (None, 'none'):
            raise ValueError('Daily solve requires the baseline package and finger geometry')
        args.nominal_fingers = 'none'
    elif args.nominal_fingers is None:
        args.nominal_fingers = 'left'
    out_file = guard.safe_output(args.out_profile or args.out_dir/'sim2real_cal_profile.json',args.base_profile)
    bounds = {k:[getattr(args,'inc_'+k+'_mm'),getattr(args,'inc_'+k+'_deg')] for k in guard.BOUNDS}
    def included(part):
        if args.solve_scope == 'wrists_only':
            return part in ('left_wrist', 'right_wrist')
        return args.solve_scope in ('all_visual', part + '_only')
    def incremental(kind, objective):
        r = guard.radii(bounds,kind)
        # Optimize in normalized coordinates so angles and translations are well scaled.
        x = run_bounded(lambda u: objective(u*r), np.zeros(6), -np.ones(6), np.ones(6))
        return x*r if objective(x*r)<objective(np.zeros(6)) else np.zeros(6)
    if daily:
        raw = args.base_profile.read_bytes()
        import hashlib
        base_sha256 = hashlib.sha256(raw).hexdigest()
        base_prof = json.loads(raw)
        guard.compute_delta_vs_base(base_prof,base_prof,bounds)
        if base_prof['target_pkg_id']!=args.pkg.resolve().parents[1].name:
            raise ValueError('Daily solve requires the baseline package and finger geometry')

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pkg = args.pkg.resolve()
    mj_code = Path(__file__).resolve().parents[1]
    for p in (mj_code, pkg / 'code/v3_helpers', pkg / 'code', pkg / 'scene'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from gripper_geometry import restore_finger_assembly
    from package_runtime import CV_TO_GL, PackageRuntime, joint_frame, world
    from sim2real_visual_cal import apply_sim2real_usd_calibration, nominal_finger_transforms, set_finger_transforms
    from wrist_mount_visual import apply_shipped_wrist_mount_visuals

    cap_path = args.real_dir / 'real_capture.json'
    if not cap_path.exists():
        cap_path = args.real_dir / 'real_capture_v2.json'
    real_cap = json.loads(cap_path.read_text(encoding='utf-8'))
    cal_poses, holdout_poses = infer_splits(real_cap)
    if 'home' not in real_cap['poses'] or not cal_poses:
        raise ValueError('Solve requires home and at least one calibration pose')
    all_poses = ['home'] + cal_poses
    print(f'Split: home + {len(cal_poses)} cal + {len(holdout_poses)} holdout', flush=True)

    stage = Usd.Stage.Open(str(pkg / 'scene/scene.usdc'))
    stage.SetEditTarget(stage.GetSessionLayer())
    restore_finger_assembly(stage, pkg / 'scene')
    apply_shipped_wrist_mount_visuals(stage)
    apply_sim2real_usd_calibration(stage, mode='geometry_only', profile_path='')
    rt = PackageRuntime(stage, pkg / 'scene', allow_unaccepted=True)

    yz = table_edge.top_back_edge(stage)
    nominal_matrices, finger_offsets = {}, {}
    if daily:
        np.testing.assert_allclose(yz,base_prof['table_edge_world_m'],atol=1e-9,rtol=0)
        yz = base_prof['table_edge_world_m']
        nominal_matrices = base_prof.get('finger_mesh_local_transforms',{})
        finger_offsets = base_prof.get('finger_offsets',{})
        for matrices in nominal_matrices.values():
            set_finger_transforms(stage,matrices)
        for side,offsets in finger_offsets.items():
            rt.gripper['arms'][side]['finger_offsets'] = offsets
    for side in ('left','right'):
        if args.nominal_fingers in ('both',side):
            arm = rt.gripper['arms'][side]
            nominal_matrices[side] = nominal_finger_transforms(stage,arm,side)
            set_finger_transforms(stage,nominal_matrices[side])
            finger_offsets[side] = [dict(r,rotation_about_distal_tip_deg=[0.,0.,0.],translation_local_mm=[0.,0.,0.],scale=1.) for r in arm['finger_offsets']]
    fk_trials, offset_delta, abs_offset, mapping = {}, {}, {}, {}
    axes, ranges = {}, {}
    def symmetric(c0, c1):
        return {j: {k:[float(c0),float(c1)] for k in ('up','down')} for j in ('link7','link8')}

    for s in ('left','right'):
        b = rt.model['baseline']['arms'][s]
        orig = np.array(b['offset'])
        qs = [np.array(real_cap['poses'][p]['arms'][s]['q_rad']) for p in cal_poses]
        if not daily:
            working = np.array([rt.physical_angles(s,q) for q in qs])
        b['posture'] = [0.,0.]
        arm = rt.model['layer_frozen']['arms'][s]
        for key in ('gravity','bracket'):
            if key in arm['layout']:
                i,j = arm['layout'][key]
                arm['x'][i:j] = [0.]*(j-i)
        if daily:
            abs_offset[s] = base_prof['baseline_offset_anchored_rad'][s]
            offset_delta[s] = (np.array(abs_offset[s])-orig).tolist()
            b['offset'] = abs_offset[s]
            mapping[s] = symmetric(0., .5) if (args.refit_wrist_slide and included(s + '_wrist')) else base_prof['gripper_mapping_mm'][s]
        else:
            delta = (working - [rt.physical_angles(s,q) for q in qs]).mean(axis=0)
            trials = {}
            for key, d in [('zero_only',np.zeros(6)),('workspace_mean',delta)]:
                b['offset'] = (orig+d).tolist()
                def fk_res(dq):
                    residuals = []
                    for name in all_poses:
                        arm_data = real_cap['poses'][name]['arms'][s]
                        links = rt.predict_links(s, np.array(arm_data['q_rad'])+dq)
                        xyz = (np.linalg.inv(links[0]) @ links[-1])[:3,3]*1000.
                        residuals.extend(xyz - [arm_data['end_pose'][k+'_mm'] for k in 'xyz'])
                    return np.array(residuals)
                fit = least_squares(lambda v: np.r_[fk_res(v),np.rad2deg(v)], np.zeros(6),bounds=(-np.deg2rad(3),np.deg2rad(3)))
                trials[key] = dict(offset=(orig+d).tolist(),delta=d.tolist(),xyz_rms_mm=float(np.sqrt(np.mean(fk_res(np.zeros(6))**2))), fk_dq_deg=np.rad2deg(fit.x).tolist())
            choice = min(trials, key=lambda k: trials[k]['xyz_rms_mm'] + .25*np.linalg.norm(trials[k]['fk_dq_deg']))
            d = delta if choice == 'workspace_mean' else np.zeros(6)
            offset_delta[s], abs_offset[s] = d.tolist(), (orig+d).tolist()
            b['offset'] = abs_offset[s]
            fk_trials[s] = dict(candidates=trials,selected=choice)
            print('FK',s,fk_trials[s],flush=True)
            mapping[s] = symmetric(0.,.5)
        rt.gripper['arms'][s]['mapping_mm'] = mapping[s]
        axes[s], ranges[s] = {}, {}
        for j, sign in [(7,1),(8,-1)]:
            prim=stage.GetPrimAtPath(f'/World/Robots/{s}/Joints/joint{j}')
            joint=UsdPhysics.Joint(prim)
            T=np.linalg.inv(world(stage,f'/World/Robots/{s}/link6')) @ world(stage,str(joint.GetBody0Rel().GetTargets()[0])) @ joint_frame(joint,0)
            axes[s]['link'+str(j)] = T[:3,'XYZ'.index(prim.GetAttribute('physics:axis').Get())]*sign/1000
            ranges[s][j]=[1000*prim.GetAttribute('physics:'+k).Get() for k in ('lowerLimit','upperLimit')]

    K_head = np.asarray(rt.cameras['high']['authored_pinhole']['pinhole_K'], dtype=np.float64) / 2.0
    K_head[2, 2] = 1.0
    T_wh_cv0 = np.asarray(rt.cameras['high']['T_world_camera_gl'], dtype=np.float64) @ CV_TO_GL

    K_wrist_real, D_wrist_real, wrist_intr_meta = load_real_intrinsics(real_cap, args.real_dir, rt, source=args.wrist_intrinsics)
    K_wrist_pkg, D_wrist_pkg = {}, {}
    for side in ('left', 'right'):
        nat = rt.cameras[f'{side}_wrist']['native']
        sx, sy = W / float(nat['width']), H / float(nat['height'])
        Kp = np.asarray(nat['K'], dtype=np.float64).copy()
        Kp[0, 0] *= sx; Kp[0, 2] *= sx
        Kp[1, 1] *= sy; Kp[1, 2] *= sy
        Kp[2, 2] = 1.0
        K_wrist_pkg[side] = Kp
        D_wrist_pkg[side] = np.asarray(nat['D'][:5], dtype=np.float64)
    print('Real wrist 640x360 intrinsics:', wrist_intr_meta, flush=True)

    link_fast, link_full = {'left': {}, 'right': {}}, {'left': {}, 'right': {}}
    white_fast, white_full = {}, {}
    for side in ('left', 'right'):
        for lnk in DARK_LINKS:
            ex = ('nominal_CAD_wrist_mount', 'D435_official_body', 'optical_glass', '_lens_') if lnk == 'link6' else ()
            link_fast[side][lnk], link_full[side][lnk] = load_link_meshes(
                stage, stage.GetPrimAtPath(f'/World/Robots/{side}/{lnk}'), ex, 350
            )
        l6 = stage.GetPrimAtPath(f'/World/Robots/{side}/link6')
        M_l6_inv = np.linalg.inv(
            np.asarray(UsdGeom.Xformable(l6).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64).T
        )
        wf, wfull = [], []
        for sub in (f'{side}_nominal_CAD_wrist_mount', f'cam_{side}_wrist_D435_official_body'):
            for p in Usd.PrimRange(stage.GetPrimAtPath(f'/World/Robots/{side}/link6/{sub}')):
                if p.IsA(UsdGeom.Mesh):
                    pts, tris = triangulate_mesh(p)
                    M_rel = M_l6_inv @ np.asarray(
                        UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64
                    ).T
                    wpts = (M_rel[:3, :3] @ pts.T).T + M_rel[:3, 3]
                    wfull.append((wpts, tris))
                    wf.append((wpts, tris[:: max(1, len(tris) // 350)]))
        white_fast[side], white_full[side] = wf, wfull

    rel_grip = {}
    for pname in all_poses:
        rel_grip[pname] = {}
        for side in ('left', 'right'):
            arm = real_cap['poses'][pname]['arms'][side]
            rt.apply_feedback(side, arm['q_rad'], arm['gripper_m'] * 1000.0)
            T_l6_inv = np.linalg.inv(
                np.asarray(
                    UsdGeom.Xformable(stage.GetPrimAtPath(f'/World/Robots/{side}/link6')).ComputeLocalToWorldTransform(
                        Usd.TimeCode.Default()
                    ),
                    dtype=np.float64,
                ).T
            )
            rel_grip[pname][side] = {
                lnk: T_l6_inv
                @ np.asarray(
                    UsdGeom.Xformable(stage.GetPrimAtPath(f'/World/Robots/{side}/{lnk}')).ComputeLocalToWorldTransform(
                        Usd.TimeCode.Default()
                    ),
                    dtype=np.float64,
                ).T
                for lnk in FINGER_LINKS
            }

    # Score left offset choices on identical real head masks at the original camera and dq=0.
    if not daily:
        head_imgs = {p: cv2.imread(str(args.real_dir/f'{p}_head.png')) for p in all_poses}
        candidate_masks = {}
        for k,trial in fk_trials['left']['candidates'].items():
            rt.model['baseline']['arms']['left']['offset'] = trial['offset']
            masks = {}
            for p in cal_poses:
                links = rt.predict_links('left',real_cap['poses'][p]['arms']['left']['q_rad'])
                mats=dict(zip(DARK_LINKS[:7],links))
                mats.update({l:links[-1]@m for l,m in rel_grip[p]['left'].items()})
                dark=rasterize_solid([(mats[l],link_full['left'][l]) for l in DARK_LINKS],np.linalg.inv(T_wh_cv0),K_head)
                white=rasterize_solid([(links[-1],white_full['left'])],np.linalg.inv(T_wh_cv0),K_head)
                masks[p]=np.where(white,0,dark).astype(np.uint8)
            candidate_masks[k]=masks
        ts=build_real_targets(head_imgs,cal_poses,{p:{s:candidate_masks['zero_only'][p]|candidate_masks['workspace_mean'][p] for s in ('left','right')} for p in cal_poses})
        for k,masks in candidate_masks.items():
            trial=fk_trials['left']['candidates'][k]
            vals=[]
            for p,mask in masks.items():
                tar=ts[p]['sides']['left']; rm=tar['dark_mask']
                vals.append([tar['dt_side'][outer_boundary(mask)].mean(),np.count_nonzero((mask>0)&rm)/max(1,np.count_nonzero((mask>0)|rm))])
            dt,iou=np.mean(vals,axis=0)
            trial.update(cal_arm_dt=dt,cal_arm_iou=iou,score=dt+10*(1-iou)+.15*trial['xyz_rms_mm'])
        k=min(candidate_masks,key=lambda k:fk_trials['left']['candidates'][k]['score'])
        fk_trials['left']['selected']=k
        trial=fk_trials['left']['candidates'][k]
        abs_offset['left']=trial['offset'];offset_delta['left']=trial['delta']
        rt.model['baseline']['arms']['left']['offset']=abs_offset['left']
        print('Left cal/FK comparison',fk_trials['left'],flush=True)

    wrist_imgs = {
        side: {p: cv2.cvtColor(cv2.imread(str(args.real_dir / f'{p}_{side}_wrist.png')), cv2.COLOR_BGR2GRAY) for p in all_poses}
        for side in ('left', 'right')
    }
    wrist_home_horizon = {
        'left': measure_best_home_horizon(wrist_imgs['left']['home'], [(20, 260), (20, 180)]),
        'right': measure_best_home_horizon(wrist_imgs['right']['home'], [(480, 620), (380, 620)]),
    }
    print('Home wrist horizons:', wrist_home_horizon, flush=True)

    # =========================================================================
    # Stage 0: Two-Depth Wrist Camera Anchoring (Fingers + Home Horizon)
    # =========================================================================
    T_l6_cam_0 = {
        side: np.asarray(rt.model['layer_frozen']['arms'][side]['T_link_camera'], dtype=np.float64) for side in ('left', 'right')
    }
    pkg_anchor = T_l6_cam_0
    if daily:
        T_l6_cam_0 = {
            s: (pkg_anchor[s] if (args.refit_wrist_slide and included(s + '_wrist')) else np.asarray(base_prof['T_link_camera_anchored'][s]))
            for s in guard.SIDES
        }
        for s in guard.SIDES:
            if not included(s+'_wrist'):
                intr = wrist_intr_meta[s] = base_prof['wrist_camera_intrinsics'][s]
                K_wrist_real[s] = np.array([[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1]])
                D_wrist_real[s] = np.asarray(intr.get('coeffs', [0.0] * 5)[:5], dtype=np.float64)
    home_link6 = {
        side: rt.predict_links(side, real_cap['poses']['home']['arms'][side]['q_rad'])[-1] for side in ('left', 'right')
    }
    T_l6_cam_anchored = {}
    wrist_delta_6dof = {}
    wrist_metrics = {}
    observations = {}
    lo_w = np.array([-0.035, -0.035, -0.035, -np.deg2rad(4.5), -np.deg2rad(4.5), -np.deg2rad(4.5)])
    hi_w = np.array([0.035, 0.035, 0.035, np.deg2rad(4.5), np.deg2rad(4.5), np.deg2rad(4.5)])

    for side in ('left', 'right'):
        cal_groups_raw = cluster_by_gripper_width(['home'] + cal_poses, real_cap, side)
        T_cw_nom = np.linalg.inv(T_l6_cam_0[side])
        wh = wrist_home_horizon[side]

        def build_group_targets(groups_raw):
            out_t = []
            for grp in groups_raw:
                rep_pose = grp[0]
                nom_mask = rasterize_solid(
                    [(rel_grip[rep_pose][side][l], link_full[side][l]) for l in FINGER_LINKS],
                    T_cw_nom,
                    K_wrist_pkg[side],
                    z_near=0.025,
                    dist_coeffs=D_wrist_pkg[side],
                )
                composite=np.percentile(np.stack([wrist_imgs[side][p] for p in grp]),90,axis=0)
                dark=np.uint8((composite<82) & (np.arange(H)[:,None]>185))*255
                rm=_filter_finger_ccs(cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)),None,220,8,True)
                rbnd = inner_boundary(rm)
                dt_r = np.minimum(cv2.distanceTransform(255 - (rbnd.astype(np.uint8) * 255), cv2.DIST_L2, 3), 25.0)
                out_t.append({
                    'poses': grp,
                    'rep_pose': rep_pose,
                    'weight': 1.0,
                    'real_mask': rm,
                    'real_bnd': rbnd,
                    'dt_real': dt_r,
                })
            return out_t

        cal_group_targets = build_group_targets(cal_groups_raw)
        for gt in cal_group_targets:
            print(
                f'Stage 0 {side} cal group {gt["poses"]} (grip={real_cap["poses"][gt["rep_pose"]]["arms"][side]["gripper_m"]*1000:.1f}mm): '
                f'finger_px={int((gt["real_mask"] > 0).sum())}',
                flush=True,
            )

        edge_links = {p:rt.predict_links(side,real_cap['poses'][p]['arms'][side]['q_rad'])[-1] for p in ('home','cal_4_roll_asym') if p in all_poses}
        side_edges = {}
        for p, link in edge_links.items():
            roi = ((15,170,260,308) if side=='left' else (385,170,625,308)) if p=='home' else ((0,0,295,230) if side=='left' else (370,0,640,230))
            nominal = table_edge.project(yz, link @ T_l6_cam_0[side], K_wrist_real[side], dist_coeffs=D_wrist_real[side])
            obs = table_edge.detect(wrist_imgs[side][p], nominal, roi)
            if obs is None:
                raise ValueError(f'Missing reliable table edge: {p} {side} nominal={nominal}')
            side_edges[p] = obs
        observations[side] = side_edges
        print('Edges',side,side_edges,flush=True)
        def line_loss(obs, cam, Ku, Du=None):
            d, a = table_edge.residual(obs,table_edge.project(yz,cam,Ku,dist_coeffs=Du,ref_ends=obs['ends']))
            return .5*(d/2.5)**2 + 2.*a**2
        def adjusted(p, lnk, c0, c1):
            M = rel_grip[p][side][lnk].copy()
            if (not daily or (args.refit_wrist_slide and included(side + '_wrist'))) and lnk in axes[side]:
                width = real_cap['poses'][p]['arms'][side]['gripper_m']*1000
                M[:3,3] += axes[side][lnk]*(c0+(c1-.5)*width)
            return M
        def eval_wrist_cal(v6, full=False, use_real_K=True, c0=0., c1=.5):
            T_l6c = T_l6_cam_0[side] @ se3_from_6dof(v6)
            T_cw = np.linalg.inv(T_l6c)
            Ku = K_wrist_real[side] if use_real_K else K_wrist_pkg[side]
            Du = D_wrist_real[side] if use_real_K else D_wrist_pkg[side]
            lc = link_full[side] if full else link_fast[side]
            dts, ious, weighted_loss, w_sum = [], [], 0.0, 0.0
            for gt in cal_group_targets:
                sm = rasterize_solid([(adjusted(gt['rep_pose'],l,c0,c1), lc[l]) for l in FINGER_LINKS], T_cw, Ku, z_near=0.025, dist_coeffs=Du)
                dt_sym, iou = _symmetric_mask_dt_iou(sm, gt['real_bnd'], gt['dt_real'], gt['real_mask'])
                dts.append(dt_sym)
                ious.append(iou)
                w = gt['weight']
                weighted_loss += w * (dt_sym + 10.0 * (1.0 - iou))
                w_sum += w
            hor_loss = sum(line_loss(obs,edge_links[p] @ T_l6c,Ku,Du) for p,obs in side_edges.items())
            reg = (
                80.0 * (v6[0] ** 2 + v6[1] ** 2)
                + 30.0 * (v6[2] ** 2)
                + 12.0 * (v6[3] ** 2)
                + 35.0 * (v6[4] ** 2)
                + 6.0 * (v6[5] ** 2)
            )
            tot = weighted_loss / max(1e-6, w_sum) + hor_loss + float(reg)
            return float(tot), {'w_finger_dt': round(float(np.mean(dts)), 3), 'w_finger_iou': round(float(np.mean(ious)), 3),
                                'by_width':{gt['rep_pose']:dict(dt=d,iou=i) for gt,d,i in zip(cal_group_targets,dts,ious)}}

        if daily and not (args.refit_wrist_slide and included(side + '_wrist')):
            # rel_grip already contains the measured width under the exact frozen mapping.
            _, w0_cal = eval_wrist_cal(np.zeros(6),full=True)
            v_w = incremental('wrist',lambda d:eval_wrist_cal(d,full=True)[0]) if included(side+'_wrist') else np.zeros(6)
            _, w1_cal = eval_wrist_cal(v_w,full=True)
        else:
            _, w0_cal = eval_wrist_cal(np.zeros(6), full=True, use_real_K=False)
            # Parameterize the line by slide at 0 and 70 mm; monotone endpoint bounds certify the whole interval.
            end_max = min(ranges[side][7][1], -ranges[side][8][0]) - .05
            start_min = max(ranges[side][7][0], -ranges[side][8][1]) + .05
            scale=np.r_[[.001]*3,[np.pi/180]*3]
            lo=np.r_[lo_w/scale,max(0., start_min),29.]
            hi=np.r_[hi_w/scale,3.,min(42.,end_max)]
            def objective(v, full=False):
                slope=(v[7]-v[6])/70.
                return eval_wrist_cal(v[:6]*scale,full=full,c0=v[6],c1=slope)[0] + .05*(v[6]**2)+4*(slope-.5)**2
            x0=np.r_[np.zeros(6),.25,35.]
            # Initialize from the two observed fingertips at each width; unlike clipped
            # contour distances these correspondences still give a direction when masks are disjoint.
            tips=[]
            for gt in cal_group_targets:
                p=gt['rep_pose']
                for l,col in [('link8',slice(0,W//2)),('link7',slice(W//2,W))]:
                    yy,xx=np.where(gt['real_mask'][:,col])
                    obs=np.array([np.median(xx[yy<=yy.min()+2])+col.start,yy.min()])
                    pts=np.vstack([v for v,_ in link_full[side][l]])
                    T=T_cw_nom @ rel_grip[p][side][l]
                    xyz=pts @ T[:3,:3].T + T[:3,3]
                    pts=pts[xyz[:,2]>.025];xyz=xyz[xyz[:,2]>.025]
                    py=xyz[:,1]/xyz[:,2]*K_wrist_real[side][1,1]
                    tip=np.mean(pts[py<=py.min()+2.],axis=0)
                    tips.append((p,l,np.r_[tip,1.],obs))
            def landmark_res(v):
                cam=T_l6_cam_0[side] @ se3_from_6dof(v[:6]*scale)
                K=K_wrist_real[side]
                D=D_wrist_real[side]
                T_cw=np.linalg.inv(cam)
                errs=[]
                for p,l,pt,obs in tips:
                    xyz=T_cw @ adjusted(p,l,v[6],(v[7]-v[6])/70) @ pt
                    uv=table_edge.project_points(xyz[:3][None,:],K,D)[0]
                    errs.extend((uv-obs)/2.)
                for p,obs in side_edges.items():
                    d,a=table_edge.residual(obs,table_edge.project(yz,edge_links[p] @ cam,K,dist_coeffs=D,ref_ends=obs['ends']))
                    errs.extend([d/2.,a*1.5])
                return np.r_[errs,v[6]*.2,(v[7]-35)*.1]
            x0=least_squares(landmark_res,x0,bounds=(lo,hi)).x
            print('Fingertip initializer',side,x0,flush=True)
            steps=np.array([2.,2.,3.,1.,1.,1.,1.,2.])
            result=minimize(objective,x0,method='Nelder-Mead',bounds=list(zip(lo,hi)),options={'maxfev':450,'initial_simplex':np.vstack([x0,x0+np.diag(steps)])})
            v=run_bounded(lambda x:objective(x,True),result.x,lo,hi,280)
            v_w=v[:6]*scale
            c0,c1=v[6],(v[7]-v[6])/70.
            _, w1_cal = eval_wrist_cal(v_w,full=True,c0=c0,c1=c1)
            mapping[side]=symmetric(c0,c1)
        rt.gripper['arms'][side]['mapping_mm']=mapping[side]
        for p in all_poses:
            state=real_cap['poses'][p]['arms'][side]
            rt.apply_feedback(side,state['q_rad'],state['gripper_m']*1000)
            inv=np.linalg.inv(world(stage,f'/World/Robots/{side}/link6'))
            rel_grip[p][side]={l:inv @ world(stage,f'/World/Robots/{side}/{l}') for l in FINGER_LINKS}
        print('Slide',side,mapping[side],flush=True)
        T_delta_w = se3_from_6dof(v_w)
        assert abs(np.linalg.det(T_delta_w[:3, :3]) - 1.0) < 1e-6

        T_anch = T_l6_cam_0[side] @ T_delta_w if np.any(v_w) else T_l6_cam_0[side]
        T_l6_cam_anchored[side] = T_anch
        rt.model['layer_frozen']['arms'][side]['T_link_camera'] = T_anch.tolist()
        package_delta = vec6_from_se3(np.linalg.solve(pkg_anchor[side],T_anch)) if daily else v_w
        wrist_delta_6dof[side] = package_delta.tolist()
        wrist_metrics[side] = {
            'delta_mm_deg': np.round(np.r_[package_delta[:3] * 1000.0, np.rad2deg(package_delta[3:6])], 3).tolist(),
            'cal_before': w0_cal,
            'cal_after': w1_cal,
            'home_horizon_stage0': eval_wrist_horizon_proj(wh, home_link6[side] @ T_anch, K_wrist_real[side], yz, dist_coeffs=D_wrist_real[side]),
        }
        print(
            f'Stage 0 {side}: delta_mm_deg={wrist_metrics[side]["delta_mm_deg"]} | '
            f'Cal {w0_cal} -> {w1_cal}',
            flush=True,
        )

    # =========================================================================
    # Stage A: Proven 5D (`dq1..dq5`) + Dedicated 1D (`dq6`) with Wrist Horizon
    # =========================================================================
    def get_mats(pname, side, dq=None):
        q = np.asarray(real_cap['poses'][pname]['arms'][side]['q_rad'], dtype=np.float64) + (dq if dq is not None else 0.0)
        links = rt.predict_links(side, q)
        out = dict(zip(['base_link'] + [f'link{i}' for i in range(1, 7)], links))
        for lnk, Mrel in rel_grip[pname][side].items():
            out[lnk] = links[-1] @ Mrel
        return out

    real_imgs = {p: cv2.imread(str(args.real_dir / f'{p}_head.png')) for p in all_poses}
    H_base = se3_from_6dof(base_prof['cam_high_delta_6dof']) if daily else np.eye(4)
    B_base = {s:se3_from_6dof(base_prof['wrist_bracket_delta_6dof'][s]) if daily else np.eye(4) for s in guard.SIDES}
    T_cw0 = np.linalg.inv(T_wh_cv0 @ H_base)
    sim_approx = {
        p: {
            s: rasterize_solid(
                [(get_mats(p, s)[l], link_fast[s][l]) for l in DARK_LINKS] + [(get_mats(p, s)['link6'] @ B_base[s], white_fast[s])],
                T_cw0,
                K_head,
            )
            for s in ('left', 'right')
        }
        for p in cal_poses
    }
    targets = build_real_targets(real_imgs, cal_poses, sim_approx)

    side_reference = {}
    def eval_side(side, T_cw, base6, dq5, plist=cal_poses, inc_home=True, full=False, dq6_override=None):
        lc = link_full if full else link_fast
        wc = white_full if full else white_fast
        dq6_val = 0.0 if dq6_override is None else float(dq6_override)
        Tb, dq = se3_from_6dof(base6), np.r_[np.asarray(dq5, dtype=np.float64), dq6_val]
        h_dt, h_iou, wh_pen = 0.0, 1.0, 0.0
        if inc_home:
            x0, x1 = (0, 115) if side == 'left' else (525, 640)
            pm_h = get_mats('home', side, dq)
            sm_h = rasterize_solid([(Tb @ pm_h[l], lc[side][l]) for l in ('gripper_base', 'link7', 'link8', 'link6')], T_cw, K_head)
            sm_roi = np.zeros_like(sm_h)
            sm_roi[255:360, x0:x1] = sm_h[255:360, x0:x1]
            bnd_h = outer_boundary(sm_roi)
            h_dt = float(targets['home'][side]['dt'][bnd_h].mean()) if np.any(bnd_h) else 25.0
            h_iou = float(
                np.logical_and(targets['home'][side]['mask'], sm_roi > 0).sum()
                / max(1, np.logical_or(targets['home'][side]['mask'], sm_roi > 0).sum())
            )
            for p,obs in observations[side].items():
                cam = Tb @ get_mats(p,side,dq)['link6'] @ T_l6_cam_anchored[side]
                wh_pen += line_loss(obs,cam,K_wrist_real[side],D_wrist_real[side])
        dts, ious = [], []
        for pname in plist:
            pm = get_mats(pname, side, dq)
            sd = rasterize_solid([(Tb @ pm[l], lc[side][l]) for l in DARK_LINKS], T_cw, K_head)
            sw = rasterize_solid([(Tb @ pm['link6'] @ B_base[side], wc[side])], T_cw, K_head)
            sd_only = np.where(sw > 0, 0, sd).astype(np.uint8)
            bnd = outer_boundary(sd_only)
            dts.append(float(targets[pname]['sides'][side]['dt_side'][bnd].mean()) if np.any(bnd) else 25.0)
            rm = targets[pname]['sides'][side]['dark_mask']
            ious.append(float(np.logical_and(rm, sd_only > 0).sum() / max(1, np.logical_or(rm, sd_only > 0).sum())))
        reg = 100.0 * np.sum(base6[:3] ** 2) + 30.0 * np.sum(base6[3:6] ** 2) + 10.0 * np.sum(dq[:5] ** 2) + 6.0 * (dq[5] ** 2)
        loss = (0.5 * (h_dt + 4.0 * (1.0 - h_iou)) + wh_pen if inc_home else 0.0) + float((np.mean(dts) + 8.0 * np.mean(1.0 - np.asarray(ious))) * 2.0) + float(reg)
        if (side,full) in side_reference:
            ref=side_reference[side,full]
            loss += 5*max(0.,np.mean(dts)-ref['arm_dt']) + 65*max(0.,ref['arm_dark_iou']-np.mean(ious))
        return loss, {'home_dt': h_dt, 'home_iou': h_iou, 'arm_dt': float(np.mean(dts)), 'arm_dark_iou': float(np.mean(ious)), 'loss': loss}

    def eval_cam(cam6, b_map, q_map, plist=cal_poses, inc_home=True, full=False):
        T_cw = np.linalg.inv(T_wh_cv0 @ se3_from_6dof(cam6))
        pt_c = T_cw @ np.r_[np.mean(yz,axis=0),1.]
        uv_h = K_head[:2, :2] @ (pt_c[:2] / pt_c[2]) + K_head[:2, 2]
        hor_pen = 0.25 * max(0.0, abs(uv_h[1] - targets['horizon_v']) - 1.5) ** 2
        lL, mL = eval_side('left', T_cw, b_map['left'], q_map['left'][:5], plist, inc_home, full, dq6_override=q_map['left'][5] if len(q_map['left']) == 6 else 0.0)
        lR, mR = eval_side('right', T_cw, b_map['right'], q_map['right'][:5], plist, inc_home, full, dq6_override=q_map['right'][5] if len(q_map['right']) == 6 else 0.0)
        tot = lL + lR + hor_pen + float(120.0 * np.sum(cam6[:3] ** 2) + 40.0 * np.sum(cam6[3:6] ** 2))
        return tot, {
            'horizon_v': float(uv_h[1]),
            'home_iou': 0.5 * (mL['home_iou'] + mR['home_iou']),
            'arm_dt': 0.5 * (mL['arm_dt'] + mR['arm_dt']),
            'arm_dark_iou': 0.5 * (mL['arm_dark_iou'] + mR['arm_dark_iou']),
            'loss': tot,
        }

    zeros_b = {'left': np.zeros(6), 'right': np.zeros(6)}
    zeros_q = {'left': np.zeros(5), 'right': np.zeros(5)}
    for side in zeros_q:
        for full in (True,False):
            side_reference[side,full]=eval_side(side,T_cw0,zeros_b[side],zeros_q[side],full=full)[1]
    if daily:
        best_mode = 'daily_visual_only'
        b_best, dq_best = zeros_b, {s:np.zeros(6) for s in guard.SIDES}
        cam_best = np.asarray(base_prof['cam_high_delta_6dof'])
        _, m0_cal = eval_cam(cam_best,b_best,dq_best,full=True)
        if included('head'):
            def head_loss(d):
                return eval_cam(vec6_from_se3(H_base @ se3_from_6dof(d)),b_best,dq_best)[0]
            d_cam = incremental('head',head_loss)
            cam_best = vec6_from_se3(H_base @ se3_from_6dof(d_cam))
        T_cw_best = np.linalg.inv(T_wh_cv0 @ se3_from_6dof(cam_best))
        T_b_best = {s:np.eye(4) for s in guard.SIDES}
    else:
        _, m0_cal = eval_cam(np.zeros(6), zeros_b, zeros_q, cal_poses, True, True)

        lo_cam, hi_cam = [-0.015] * 3 + [-np.deg2rad(2.0)] * 3, [0.015] * 3 + [np.deg2rad(2.0)] * 3
        x_cam = run_bounded(lambda x: eval_cam(x, zeros_b, zeros_q, cal_poses, True, False)[0], np.zeros(6), lo_cam, hi_cam, 350)
        _, m1_cal = eval_cam(x_cam, zeros_b, zeros_q, cal_poses, True, True)

        T_cw_c = np.linalg.inv(T_wh_cv0 @ se3_from_6dof(x_cam))
        lo_q, hi_q = [-np.deg2rad(3.0)] * 5, [np.deg2rad(3.0)] * 5
        q_only = {}
        for s in ('left', 'right'):
            init_simp = np.vstack([np.zeros(5)] + [np.eye(5)[k] * np.deg2rad(1.0) for k in range(5)])
            res = minimize(
                lambda x, sd=s: eval_side(sd, T_cw_c, np.zeros(6), np.clip(x, lo_q, hi_q), cal_poses, True, False)[0]
                + 5000.0 * np.sum((x - np.clip(x, lo_q, hi_q)) ** 2),
                np.zeros(5),
                method='Nelder-Mead',
                options={'initial_simplex': init_simp, 'maxfev': 340, 'xatol': 1e-3, 'fatol': 1e-3},
            )
            q_only[s] = np.clip(res.x, lo_q, hi_q)
        x_cam_q = run_bounded(lambda x: eval_cam(x, zeros_b, q_only, cal_poses, True, False)[0], x_cam, lo_cam, hi_cam, 200)
        _, m3_cal = eval_cam(x_cam_q, zeros_b, q_only, cal_poses, True, True)

        best_mode, cam_best, b_best, q_best, m_best = 'cam_q', x_cam_q, zeros_b, q_only, m3_cal
        print(f'Stage A (5D) selected: {best_mode} -> {m_best}', flush=True)

        T_cw_best = np.linalg.inv(T_wh_cv0 @ se3_from_6dof(cam_best))
        T_b_best = {s: se3_from_6dof(b_best[s]) for s in ('left', 'right')}

        # Dedicated 1D refinement of `dq6` per side using home wrist horizon + head cal loss
        dq_best = {}
        lim_j6 = np.deg2rad(3.0)
        for s in ('left', 'right'):
            q5 = q_best[s]
            wh = wrist_home_horizon[s]

            def loss_j6(dq6_val):
                hl, _ = eval_side(s, T_cw_best, b_best[s], q5, cal_poses, True, False, dq6_override=dq6_val)
                return hl

            res_6 = minimize_scalar(loss_j6, bounds=(-lim_j6, lim_j6), method='bounded', options={'maxiter': 35})
            dq6_opt = float(res_6.x)
            dq_best[s] = np.r_[q5, dq6_opt]

            pm_h0 = get_mats('home', s, np.zeros(6))
            pm_h1 = get_mats('home', s, dq_best[s])
            wh_b = eval_wrist_horizon_proj(wh, pm_h0['link6'] @ T_l6_cam_0[s], K_wrist_pkg[s], yz, dist_coeffs=D_wrist_pkg[s])
            wh_a = eval_wrist_horizon_proj(wh, T_b_best[s] @ pm_h1['link6'] @ T_l6_cam_anchored[s], K_wrist_real[s], yz, dist_coeffs=D_wrist_real[s])
            wrist_metrics[s]['home_horizon_before'] = wh_b
            wrist_metrics[s]['home_horizon_after'] = wh_a
            print(f'Home wrist horizon {s} (dq6={np.rad2deg(dq6_opt):+.3f}deg): before={wh_b} -> after={wh_a}', flush=True)

    _, m_best = eval_cam(cam_best, b_best, dq_best, cal_poses, True, True)

    # =========================================================================
    # Stage B: Per-side 6-DOF brackets (fast pre-screen of 0 vs coherent init)
    # =========================================================================
    bracket_6dof, bracket_metrics = {}, {}
    bm_m, bm_d = args.bracket_max_mm / 1000.0, np.deg2rad(args.bracket_max_deg)
    lo_br, hi_br = [-bm_m] * 3 + [-bm_d] * 3, [bm_m] * 3 + [bm_d] * 3
    for side in ('left', 'right'):
        sd_cache = {
            p: rasterize_solid([(T_b_best[side] @ get_mats(p, side, dq_best[side])[l], link_full[side][l]) for l in DARK_LINKS], T_cw_best, K_head) > 0
            for p in cal_poses
        }

        def eval_br(v6, plist=cal_poses, full=False):
            wc = white_full[side] if full else white_fast[side]
            Td = se3_from_6dof(v6)
            dts, ious, loss = [], [], 0.0
            for pname in plist:
                pm = get_mats(pname, side, dq_best[side])
                sd_m = (
                    sd_cache[pname]
                    if pname in sd_cache
                    else rasterize_solid([(T_b_best[side] @ pm[l], link_full[side][l]) for l in DARK_LINKS], T_cw_best, K_head) > 0
                )
                sw = rasterize_solid([(T_b_best[side] @ pm['link6'] @ Td, wc)], T_cw_best, K_head)
                sw_vis = np.where(sd_m, 0, sw).astype(np.uint8)
                bnd = outer_boundary(sw_vis)
                dtm = float(targets[pname]['sides'][side]['dt_side'][bnd].mean()) if np.any(bnd) else 25.0
                rm_w = targets[pname]['sides'][side]['white_mask']
                iou_w = float(np.logical_and(rm_w, sw_vis > 0).sum() / max(1, np.logical_or(rm_w, sw_vis > 0).sum()))
                rm_d = targets[pname]['sides'][side]['dark_mask']
                intr = float(np.logical_and(rm_d, sw > 0).sum() / max(1, rm_d.sum()))
                dts.append(dtm)
                ious.append(iou_w)
                loss += dtm + 10.0 * (1.0 - iou_w) + 25.0 * intr
            loss = loss / max(1, len(plist)) + 80.0 * float(np.sum(v6[:3] ** 2)) + 15.0 * float(np.sum(v6[3:6] ** 2))
            return float(loss), {'w_dt': round(float(np.mean(dts)), 3), 'w_iou': round(float(np.mean(ious)), 3)}

        if daily:
            x_br = np.asarray(base_prof['wrist_bracket_delta_6dof'][side])
            _, b0_cal = eval_br(x_br,full=True)
            if args.solve_scope != 'wrists_only' and included(side+'_wrist'):
                def bracket_loss(d):
                    return eval_br(vec6_from_se3(se3_from_6dof(d) @ B_base[side]),full=True)[0]
                d_br = incremental('bracket',bracket_loss)
                x_br = vec6_from_se3(se3_from_6dof(d_br) @ B_base[side])
        else:
            _, b0_cal = eval_br(np.zeros(6), cal_poses, True)
            T_link6_coh = T_l6_cam_0[side] @ se3_from_6dof(wrist_delta_6dof[side]) @ np.linalg.inv(T_l6_cam_0[side])
            v_coh_init = np.clip(vec6_from_se3(T_link6_coh), lo_br, hi_br)

            pre_cands = []
            for x0_br in (np.zeros(6), v_coh_init):
                x_pre = run_bounded(lambda x: eval_br(x, cal_poses, False)[0], x0_br, lo_br, hi_br, 100)
                l_pre, _ = eval_br(x_pre, cal_poses, False)
                pre_cands.append((l_pre, x_pre))
            pre_cands.sort(key=lambda item: item[0])
            x_br = run_bounded(lambda x: eval_br(x, cal_poses, False)[0], pre_cands[0][1], lo_br, hi_br, 240)
            x_br = run_bounded(lambda x: eval_br(x, cal_poses, True)[0], x_br, lo_br, hi_br, 80)
        _, b1_cal = eval_br(x_br, cal_poses, True)

        assert abs(np.linalg.det(se3_from_6dof(x_br)[:3, :3]) - 1.0) < 1e-6
        bracket_6dof[side] = x_br.tolist()
        bracket_metrics[side] = {'cal_before': b0_cal, 'cal_after': b1_cal}
        print(f'Bracket {side}: Cal {b0_cal} -> {b1_cal}', flush=True)

    profile = {
        'schema': 'piper/sim2real-cal-profile/4',
        'target_pkg_id':pkg.parents[1].name,
        'disable_posture_gravity_flex':True,
        'baseline_offset_delta_rad':offset_delta,
        'baseline_offset_anchored_rad':abs_offset,
        'fk_offset_trials':fk_trials,
        'gripper_mapping_mm':mapping,
        'slide_limits_mm':ranges,
        'table_yz':np.mean(yz,axis=0)[1:].tolist(),
        'table_edge_world_m':yz,
        'finger_offsets':finger_offsets,
        'finger_mesh_local_transforms':nominal_matrices,
        'table_edge_targets':observations,
        'cal_poses': cal_poses,
        'holdout_poses': holdout_poses,
        'wrist_camera_intrinsics': wrist_intr_meta,
        'wrist_camera_delta_6dof': wrist_delta_6dof,
        'wrist_camera_delta_mm_deg': {s: wrist_metrics[s]['delta_mm_deg'] for s in ('left', 'right')},
        'T_link_camera_anchored': {s: T_l6_cam_anchored[s].tolist() for s in ('left', 'right')},
        'stage_a_mode': best_mode,
        'horizon_v_measured': targets['horizon_v'],
        'cam_high_delta_6dof': cam_best.tolist(),
        'cam_high_delta_mm_deg': np.round(np.r_[cam_best[:3] * 1000, np.rad2deg(cam_best[3:])], 3).tolist(),
        'base_delta_6dof': {s: b_best[s].tolist() for s in ('left', 'right')},
        'base_delta_mm_deg': {s: np.round(np.r_[b_best[s][:3] * 1000, np.rad2deg(b_best[s][3:])], 3).tolist() for s in ('left', 'right')},
        'q_zero_delta_rad': {s: dq_best[s].tolist() for s in ('left', 'right')},
        'q_zero_delta_deg': {s: np.round(np.rad2deg(dq_best[s]), 3).tolist() for s in ('left', 'right')},
        'wrist_bracket_delta_6dof': bracket_6dof,
        'use_right_wrist_real_fx': True,
        'metrics': {
            'wrist_camera': wrist_metrics,
            'cal_baseline_v1': m0_cal,
            'cal_selected': m_best,
            'brackets': bracket_metrics,
        },
        'elapsed_s': round(time.time() - t0, 1),
    }
    if daily:
        raw = real_cap.get('intrinsics',{}).get('head')
        audit = {'available': bool(raw)}
        if raw:
            fx,fy,cx,cy = [raw[k] for k in ('fx','fy','ppx','ppy')]
            measured = np.array([fx,fy,cx,cy])
            nominal = K_head[[0,1,0,1],[0,1,2,2]]
            corners = np.array([[0,0],[W-1,0],[0,H-1],[W-1,H-1]])
            shifts = (corners-nominal[2:])/nominal[:2]*measured[:2]+measured[2:]-corners
            audit.update(percent_diff=dict(zip(('fx','fy','cx','cy'),(100*(measured/nominal-1)).tolist())),
                         corner_shift_px=np.linalg.norm(shifts,axis=1).tolist())
        if 'realsense_isp' in base_prof:
            profile['realsense_isp'] = base_prof['realsense_isp']
        profile.update(daily_visual_only=True, solve_scope=args.solve_scope,base_profile_sha256=base_sha256,
                       base_profile_q_zero_ignored=True,search_bounds_incremental=bounds,head_intrinsics_audit=audit)
        profile['delta_vs_base'] = guard.compute_delta_vs_base(base_prof,profile,bounds)
    out_file.parent.mkdir(parents=True,exist_ok=True)
    out_file.write_text(json.dumps(profile, indent=2) + '\n', encoding='utf-8')
    print(f'Saved {out_file} in {profile["elapsed_s"]}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
