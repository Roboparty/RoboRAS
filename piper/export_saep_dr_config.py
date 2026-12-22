#!/usr/bin/env python3
"""Export `c2_dr/main5/1` (`dr_main5_config.json`) from calibration covariance `.npz` archives.

Maps calibrated Godambe sandwich covariance (`cov_{side}.npz` from `daily_check/calib_cov.py`
or `cov_unified_{side}.npz`) onto the 16-D SAEP equivalent parameter domain (`theta`: base 6,
zero J2-J5 4, camera mount 6) and 6-D camera-only residual perturbation (`b_c`), directly
consumable by `dr_collect/mj_code/saep_dr.py` and `dr_collect/c2_dr.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

THETA_LABELS = [
    "base_rx", "base_ry", "base_rz", "base_tx", "base_ty", "base_tz",
    "zero_J2", "zero_J3", "zero_J4", "zero_J5",
    "cam_rx", "cam_ry", "cam_rz", "cam_tx", "cam_ty", "cam_tz",
]
PSI_LABELS = (
    [f"link[{i}]" for i in range(18)]
    + ["gravity[0]", "gravity[1]"]
    + [f"backlash[{i}]" for i in range(6)]
    + [f"intrinsics[{i}]" for i in range(7)]
)


def _pose(v: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = Rotation.from_rotvec(np.asarray(v[:3], dtype=float)).as_matrix()
    T[:3, 3] = np.asarray(v[3:6], dtype=float)
    return T


def _tangent(T0: np.ndarray, T: np.ndarray) -> np.ndarray:
    D = np.linalg.inv(T0) @ T
    return np.r_[Rotation.from_matrix(D[:3, :3]).as_rotvec(), D[:3, 3]]


def _project_pd(M: np.ndarray, floor: float = 1e-12) -> tuple[np.ndarray, float]:
    sym = 0.5 * (M + M.T)
    vals, vecs = np.linalg.eigh(sym)
    min_raw = float(vals.min())
    vals_pd = np.maximum(vals, floor)
    out = (vecs * vals_pd[None, :]) @ vecs.T
    out = 0.5 * (out + out.T)
    np.linalg.cholesky(out)
    return out, min_raw


class _Chain:
    def __init__(self, baseline: dict, side: str) -> None:
        arm = baseline["arms"][side]
        self.base = np.asarray(arm["base"], dtype=float)
        self.mount = np.asarray(arm["mount"], dtype=float)
        self.offset = np.asarray(arm["offset"], dtype=float)
        self.posture = np.asarray(arm.get("posture", [0.0, 0.0]), dtype=float)
        joints = baseline["joints"][side]
        if len(joints) != 6:
            raise ValueError(f"{side}: expected 6 joints, got {len(joints)}")
        self.origins = np.asarray([j["origin"] for j in joints], dtype=float)
        self.axes = np.asarray([j["axis"] for j in joints], dtype=float)
        xs = []
        for orig in self.origins:
            z0, z1 = np.array([0.0, 0.0, 1.0]), orig[:3, 2]
            x = np.cross(z0, z1)
            if np.linalg.norm(x) < 1e-4:
                x = orig[:3, 3] - z0 * float(np.dot(z0, orig[:3, 3]))
                if np.linalg.norm(x) < 1e-8:
                    x = np.array([1.0, 0.0, 0.0])
            xs.append(x / np.linalg.norm(x))
        self.link_x = np.asarray(xs, dtype=float)

    def fk(self, theta: np.ndarray, psi: np.ndarray, u: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        base, zero, mount = theta[:6], theta[6:10], theta[10:16]
        link, grav, backl = psi[:18].reshape(6, 3), psi[18:20], psi[20:26]
        q = np.asarray(u, dtype=float) + np.asarray(a, dtype=float) * backl
        q[1] += grav[0] * np.sin(q[1])
        q[2] += grav[1] * np.sin(q[1] + q[2])
        q[1:5] += zero
        ang = q + self.offset
        ang[1] += self.posture[0] * np.sin(ang[1])
        ang[2] += self.posture[1] * np.sin(ang[1] + ang[2])
        T = _pose(base) @ self.base
        for j in range(6):
            orig = self.origins[j].copy()
            da, dd, al = link[j]
            orig[:3, 3] += da * self.link_x[j] + dd * self.origins[j, :3, 2]
            orig[:3, :3] = Rotation.from_rotvec(al * self.link_x[j]).as_matrix() @ orig[:3, :3]
            U = np.eye(4, dtype=float)
            U[:3, :3] = Rotation.from_rotvec(ang[j] * self.axes[j]).as_matrix()
            T = T @ orig @ U
        C = T @ self.mount @ _pose(mount)
        return T, C


def _project_rad(pts: np.ndarray, K: np.ndarray, k: np.ndarray) -> np.ndarray:
    x = pts[:, 0] / pts[:, 2]
    y = pts[:, 1] / pts[:, 2]
    r2 = x * x + y * y
    f = 1.0 + k[0] * r2 + k[1] * r2**2 + k[2] * r2**3
    return np.c_[K[0, 0] * x * f + K[0, 2], K[1, 1] * y * f + K[1, 2]]


def _intrinsics_as_pose(
    K_sim: np.ndarray,
    intr_s: np.ndarray,
    width: int,
    height: int,
    depths: tuple[float, ...] = (0.20, 0.35, 0.50),
    fov_frac: float = 0.80,
    grid: tuple[int, int] = (9, 7),
) -> np.ndarray:
    K0 = K_sim.copy()
    K0[0, 0] /= 1.0 + intr_s[0]
    K0[1, 1] /= 1.0 + intr_s[1]
    K0[0, 2] -= intr_s[2]
    K0[1, 2] -= intr_s[3]

    def K_of(v: np.ndarray) -> np.ndarray:
        K = K0.copy()
        K[0, 0] *= 1.0 + v[0]
        K[1, 1] *= 1.0 + v[1]
        K[0, 2] += v[2]
        K[1, 2] += v[3]
        return K

    us = width / 2.0 + fov_frac * width / 2.0 * np.linspace(-1.0, 1.0, grid[0])
    vs = height / 2.0 + fov_frac * height / 2.0 * np.linspace(-1.0, 1.0, grid[1])
    P = np.array(
        [[(uu - K_sim[0, 2]) / K_sim[0, 0] * d, (vv - K_sim[1, 2]) / K_sim[1, 1] * d, d] for d in depths for uu in us for vv in vs],
        dtype=float,
    )
    Ph = np.c_[P, np.ones(len(P))]

    def pix_pose(xi: np.ndarray) -> np.ndarray:
        return _project_rad((Ph @ np.linalg.inv(_pose(xi)).T)[:, :3], K_sim, np.zeros(3)).ravel()

    def pix_intr(v: np.ndarray) -> np.ndarray:
        return _project_rad(P, K_of(v), v[4:]).ravel()

    h = 1e-6
    Jx = np.stack([(pix_pose(h * e) - pix_pose(-h * e)) / (2.0 * h) for e in np.eye(6)], axis=1)
    hs = np.array([1e-6, 1e-6, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6], dtype=float)
    Ji = []
    for j in range(7):
        e = np.zeros(7, dtype=float)
        e[j] = hs[j]
        Ji.append((pix_intr(intr_s + e) - pix_intr(intr_s - e)) / (2.0 * hs[j]))
    Ji = np.stack(Ji, axis=1)
    X, *_ = np.linalg.lstsq(Jx, Ji, rcond=None)
    return X


def _build_S(names: list[str]) -> tuple[np.ndarray, list[str]]:
    def idxs(prefix: str) -> list[int]:
        out = [(int(n[len(prefix) + 1 : -1]), i) for i, n in enumerate(names) if n.startswith(prefix + "[")]
        out.sort(key=lambda t: t[0])
        return [i for _, i in out]

    S = np.zeros((49, len(names)), dtype=float)
    for k, i in enumerate(idxs("base")):
        if k < 6:
            S[k, i] = 1.0
    for k, i in enumerate(idxs("zero")):
        if k < 4:
            S[6 + k, i] = 1.0
    for k, i in enumerate(idxs("mount")):
        if k < 6:
            S[10 + k, i] = 1.0
    sess = sorted({n.rsplit("[", 1)[0] for n in names if n.startswith("session:")})
    if sess:
        w = 1.0 / len(sess)
        for s in sess:
            for k, i in enumerate(idxs(s)):
                if k < 6:
                    S[10 + k, i] += w
    row_off = 16
    for prefix, count in (("link", 18), ("gravity", 2), ("backlash", 6), ("intrinsics", 7)):
        for k, i in enumerate(idxs(prefix)):
            if k < count:
                S[row_off + k, i] = 1.0
        row_off += count
    return S, sess


def _load_cov_npz(cov_dir: Path, side: str) -> dict:
    path = next((cov_dir / n for n in (f"cov_unified_{side}.npz", f"cov_{side}.npz") if (cov_dir / n).is_file()), None)
    if path is None:
        raise FileNotFoundError(f"No cov[_unified]_{side}.npz found in {cov_dir}")
    with np.load(path, allow_pickle=True) as z:
        names = [str(n) for n in z["names"]]
        eta = np.asarray(z["x_map"], dtype=float)
        Vv = np.asarray(z["V_actual" if "V_actual" in z.files else "V_validated"], dtype=float)
        Ai = np.asarray(z["V_laplace" if "V_laplace" in z.files else "V_plain_posterior"], dtype=float)
        s0 = np.asarray(z["prior_sigma"], dtype=float)
        Sb = np.asarray(z["Sigma_b" if "Sigma_b" in z.files else "Sigma_pose_bias"], dtype=float)
    return dict(path=str(path), names=names, eta=eta, Vv=Vv, Ai=Ai, s0=s0, Sb=Sb)


def _load_model_context(runtime_model: Path | None, solve_dir: Path | None, baseline_override: Path | None) -> tuple[dict, dict, dict]:
    if runtime_model is not None:
        rm = json.loads(runtime_model.read_text(encoding="utf-8"))
        baseline = json.loads(baseline_override.read_text(encoding="utf-8"))["baseline"] if baseline_override else rm["baseline"]
        arms = rm["layer_frozen"]["arms"]
        intr = rm["layer_frozen"]["intrinsics"]
        pkg_base = rm.get("candidate_bases") or {s: arms[s]["T_world_base"] for s in ("left", "right")}
        return baseline, dict(arms=arms, intrinsics=intr), pkg_base
    if solve_dir is None:
        raise ValueError("Provide either --runtime-model or --solve-dir")
    task = json.loads((solve_dir / "task.json").read_text(encoding="utf-8"))
    cal = json.loads((solve_dir / "calibration.json").read_text(encoding="utf-8"))
    baseline = json.loads(baseline_override.read_text(encoding="utf-8"))["baseline"] if baseline_override else task["baseline"]
    arms = {s: cal["solver_result"]["arms"][s]["parameters"] for s in ("left", "right")}
    intr = {}
    for s in ("left", "right"):
        row = next(r for r in task["wrist"] if r["role"] == s)
        K0 = np.asarray(row["K"], dtype=float).copy()
        D0 = np.asarray(row.get("D", [0.0] * 5), dtype=float).copy()
        res = row.get("resolution") or [1280, 720]
        v = (arms[s].get("measurement") or {}).get("intrinsic_delta")
        if v is not None:
            K0[0, 0] *= 1.0 + v[0]
            K0[1, 1] *= 1.0 + v[1]
            K0[0, 2] += v[2]
            K0[1, 2] += v[3]
            if D0.size < 5:
                D0 = np.pad(D0, (0, 5 - D0.size))
            D0[0], D0[1], D0[4] = v[4], v[5], v[6]
        intr[s] = {"K": K0.tolist(), "D": D0.tolist(), "width": int(res[0]), "height": int(res[1])}
    pkg_base = {s: arms[s]["T_world_base"] for s in ("left", "right")}
    return baseline, dict(arms=arms, intrinsics=intr), pkg_base


def export_config(
    cov_dir: Path,
    *,
    runtime_model: Path | None = None,
    solve_dir: Path | None = None,
    baseline_path: Path | None = None,
    kappa_left: float = 1.37,
    kappa_right: float = 1.00,
    lc_m: float = 0.25,
    n_cfg: int = 100,
    seed: int = 20261130,
    fold_distortion: bool = True,
) -> dict:
    baseline, frozen, pkg_base = _load_model_context(runtime_model, solve_dir, baseline_path)
    kappa = {"left": float(kappa_left), "right": float(kappa_right)}
    out = {
        "schema": "c2_dr/main5/1",
        "order": "[base rotvec(3) rad, base trans(3) m, zero J2..J5 (4) rad, cam rotvec(3) rad, cam trans(3) m]",
        "kappa_max": kappa,
        "package_base": pkg_base,
        "groups": {g: {} for g in ("G1", "G2", "G3", "G4", "G5")},
        "diagnostics": {
            "conventions": {
                "pose": "pose(v) = [rotvec(3) rad, trans(3) m]; base: T_world_base = pose(base) @ B0; camera: T_flange_cam = M0 @ pose(cam); b: T_cam -> T_cam @ pose(b)",
                "Lc_m": float(lc_m),
                "n_cfg": int(n_cfg),
                "seed": int(seed),
                "units": "rad, m; *_x1e3 fields are mrad / mm",
            }
        },
    }

    W = np.diag([lc_m**2] * 3 + [1.0] * 3 + [lc_m**2] * 3 + [1.0] * 3)
    for side in ("left", "right"):
        cov = _load_cov_npz(cov_dir, side)
        names, eta, Vv, Ai, s0, Sb = cov["names"], cov["eta"], cov["Vv"], cov["Ai"], cov["s0"], cov["Sb"]
        P0 = np.diag(np.where(np.isfinite(s0) & (s0 > 0), 1.0 / np.where(np.isfinite(s0) & (s0 > 0), s0, 1.0) ** 2, 0.0))
        V = Vv + Ai @ P0 @ Ai
        V = 0.5 * (V + V.T)
        S, sess = _build_S(names)
        tp = S @ eta
        th, psh = tp[:16], tp[16:]
        V49 = 0.5 * (S @ V @ S.T + (S @ V @ S.T).T)
        Vtt = V49[:16, :16]
        VLS = S[:16] @ Ai @ S[:16].T

        arm_p = frozen["arms"][side]
        x_pkg = np.asarray(arm_p["x"], dtype=float)
        lay = arm_p["layout"]
        ps = np.zeros(33, dtype=float)
        if "link" in lay:
            ps[:18] = x_pkg[slice(*lay["link"])]
        if "gravity" in lay:
            ps[18:20] = x_pkg[slice(*lay["gravity"])]
        intr_pkg = np.asarray((arm_p.get("measurement") or {}).get("intrinsic_delta", np.zeros(7)), dtype=float)
        ps[26:30] = intr_pkg[:4]

        intr_info = frozen["intrinsics"][side]
        Kpkg = np.asarray(intr_info["K"], dtype=float)
        Dpkg = np.asarray(intr_info.get("D", [0.0] * 5), dtype=float)
        width, height = int(intr_info["width"]), int(intr_info["height"])

        mu = psh - ps
        if "link" in lay:
            mu[:18] = 0.0
        if "gravity" in lay:
            mu[18:20] = 0.0
        mu[26:30] = 0.0
        if (not fold_distortion) or np.any(Dpkg != 0.0):
            mu[30:33] = 0.0

        X_intr = _intrinsics_as_pose(Kpkg, ps[26:33], width, height)
        chain = _Chain(baseline, side)
        rng = np.random.default_rng([seed, 0 if side == "left" else 1])
        U = rng.uniform([-0.8, 0.8, -1.6, -0.5, -0.5, -0.5], [0.3, 1.8, -0.2, 0.5, 0.7, 0.5], size=(n_cfg, 6))
        A = rng.choice([-1.0, 1.0], size=(n_cfg, 6))
        U2 = np.r_[U, U]
        A2 = np.r_[A, -A]

        n = len(U2)
        Gt = np.zeros((n, 12, 16), dtype=float)
        Gp = np.zeros((n, 12, 33), dtype=float)
        h = 1e-6
        for k in range(n):
            F0, C0 = chain.fk(th, ps, U2[k], A2[k])
            for j in range(16):
                e = np.zeros(16, dtype=float)
                e[j] = h
                Fp, Cp = chain.fk(th + e, ps, U2[k], A2[k])
                Fm, Cm = chain.fk(th - e, ps, U2[k], A2[k])
                Gt[k, :, j] = np.r_[_tangent(F0, Fp) - _tangent(F0, Fm), _tangent(C0, Cp) - _tangent(C0, Cm)] / (2.0 * h)
            for j in range(26):
                e = np.zeros(33, dtype=float)
                e[j] = h
                Fp, Cp = chain.fk(th, ps + e, U2[k], A2[k])
                Fm, Cm = chain.fk(th, ps - e, U2[k], A2[k])
                Gp[k, :, j] = np.r_[_tangent(F0, Fp) - _tangent(F0, Fm), _tangent(C0, Cp) - _tangent(C0, Cm)] / (2.0 * h)
            Gp[k, 6:, 26:] = X_intr

        H = np.einsum("kai,ab,kbj->ij", Gt, W, Gt) / n
        Cx = np.einsum("kai,ab,kbj->ij", Gt, W, Gp) / n
        K = np.linalg.solve(H + 1e-12 * np.eye(16), Cx)
        E = Gp - Gt @ K
        EC = E[:, 6:, :]
        IK = np.c_[np.eye(16), K]
        Seff = IK @ V49 @ IK.T
        M = V49[16:, 16:] + np.outer(mu, mu)
        Srem = np.einsum("kai,ij,kbj->ab", EC, M, EC) / n

        kap = kappa[side]
        cov_b4, e_b4 = _project_pd(kap**2 * Sb)
        cov_b5, e_b5 = _project_pd(kap**2 * Sb + Srem)
        VLS_pd, e_ls = _project_pd(VLS)
        Vtt_pd, e_tt = _project_pd(Vtt)
        Seff_pd, e_eff = _project_pd(Seff)
        shift = K @ mu
        hw = np.r_[[np.radians(2.0)] * 3, [0.005] * 3, [np.radians(1.0)] * 4, [np.radians(2.0)] * 3, [0.005] * 3]

        out["groups"]["G1"][side] = {"shift": [0.0] * 16, "kind": "none"}
        out["groups"]["G2"][side] = {"shift": [0.0] * 16, "kind": "gaussian", "cov_theta": VLS_pd.tolist(), "cov_b": None}
        out["groups"]["G3"][side] = {"shift": [0.0] * 16, "kind": "uniform", "half_width": hw.tolist(), "cov_b": None}
        out["groups"]["G4"][side] = {"shift": [0.0] * 16, "kind": "gaussian", "cov_theta": Vtt_pd.tolist(), "cov_b": cov_b4.tolist()}
        out["groups"]["G5"][side] = {"shift": shift.tolist(), "kind": "gaussian", "cov_theta": Seff_pd.tolist(), "cov_b": cov_b5.tolist()}

        out["diagnostics"][side] = {
            "cov_source": Path(cov["path"]).name,
            "sessions": sess,
            "theta_labels": THETA_LABELS,
            "psi_labels": PSI_LABELS,
            "theta_hat": th.tolist(),
            "shift_x1e3": (1e3 * shift).tolist(),
            "Sigma_eff_sd_x1e3": (1e3 * np.sqrt(np.diag(Seff_pd))).tolist(),
            "Sigma_b_tot_sd_x1e3": (1e3 * np.sqrt(np.diag(cov_b5))).tolist(),
            "min_eig_raw": {"VLS": e_ls, "Vtt": e_tt, "Seff": e_eff, "cov_b4": e_b4, "cov_b5": e_b5},
            "distortion_folded": bool(fold_distortion and not np.any(Dpkg != 0.0)),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cov-dir", type=Path, required=True, help="Directory with cov[_unified]_{left,right}.npz")
    ap.add_argument("--runtime-model", type=Path, default=None, help="Package scene/calibration/runtime_model.json")
    ap.add_argument("--solve-dir", type=Path, default=None, help="Calibration solve dir (task.json + calibration.json)")
    ap.add_argument("--baseline", type=Path, default=None, help="Optional nominal-baseline.json override for Jacobians")
    ap.add_argument("--kappa-left", type=float, default=1.37)
    ap.add_argument("--kappa-right", type=float, default=1.00)
    ap.add_argument("--lc", type=float, default=0.25, help="Characteristic length (m)")
    ap.add_argument("--n-cfg", type=int, default=100, help="Workspace joint samples per arm")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--no-fold-distortion", action="store_true", help="Disable folding radial distortion into rigid camera equivalent")
    ap.add_argument("--out", type=Path, required=True, help="Output dr_main5_config.json path")
    args = ap.parse_args()

    doc = export_config(
        args.cov_dir,
        runtime_model=args.runtime_model,
        solve_dir=args.solve_dir,
        baseline_path=args.baseline,
        kappa_left=args.kappa_left,
        kappa_right=args.kappa_right,
        lc_m=args.lc,
        n_cfg=args.n_cfg,
        seed=args.seed,
        fold_distortion=not args.no_fold_distortion,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]
    print(f"Wrote {args.out} (sha256={digest}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
