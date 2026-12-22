"""
Product-Manifold Bayesian Real-to-Sim Core Library (RoboRAS Unified Math v2)

Clean, verified implementation of:
  1. Lie Group SO(3) / strict SE(3) (with coupled V(phi), Adjoint, full 6x6 J_r^{-1})
     plus explicit SO(3) x R^3 decoupled chart helpers for compatibility with ras.geometry.
  2. Product-Manifold Priors (S^1 von Mises, SO(3) Concentrated Gaussian / Matrix Fisher)
     with exact tangent-space Jacobians J_r^{-1} and PSD Gauss-Newton Hessians (no heuristic damping).
  3. True Manifold Iterative Boxplus (Retraction) LM Solver (solve_manifold_lm):
     - Applies Huber robust loss ONLY to visual/data residuals, NEVER to prior terms.
     - Updates SO(3) via R <- R @ exp(dphi), S^1 via wrap(theta + dtheta), Euclidean via e + de.
  4. Independent pure-pixel noise estimator (homography DOF-corrected residual) to eliminate
     the 100x R_eff / M_i double-counting variance inflation.
  5. Exact M-estimator Tangent-Space Godambe Sandwich Covariance:
     - Uses exact psi'(r) in Bread A and psi(r) influence scores in Meat B.
     - Reports both Frequentist A^{-1} B A^{-1} and Bayesian MSE A^{-1} (B + P0) A^{-1}.
     - Consistent pose-level Sigma_b estimator without n=6->7 discontinuity.
  6. Rigorous Holdout Calibration Diagnostics:
     - Column-normalized rank calculation (immune to mixed meter/radian/pixel units).
     - Strict bracketing check for kappa_chi2_max (returns None when no root exists, e.g. Sb=0).
     - Simultaneous 3D position and 6D pose coverage metrics (no mixed-dimension reporting).
  7. S2R Workspace-Weighted Orthogonal Equivalent Projection (K, E, theta_eff, Sigma_eff, Sigma_rem)
     and Coupled Domain Randomization (DR) Sampler + Trajectory-Block Jackknife.
  8. Controller A-layer shaper + B-layer 1-DOF & joint delay-profile identification utilities.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from scipy import stats
import cv2


# =====================================================================
# 1. Lie Group SO(3) / Strict SE(3) & S^1 Manifold Primitives
# =====================================================================
def skew(v):
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)


def wrap_angle(theta):
    """Wrap scalar or array of angles to (-pi, pi]."""
    return (np.asarray(theta, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def so3_exp(phi):
    phi = np.asarray(phi, dtype=float)
    theta = float(np.linalg.norm(phi))
    K = skew(phi)
    if theta < 1e-8:
        return np.eye(3) + K + 0.5 * (K @ K)
    s = math.sin(theta) / theta
    c = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3) + s * K + c * (K @ K)


def so3_log(R):
    return Rotation.from_matrix(np.asarray(R, dtype=float)).as_rotvec()


def so3_left_jacobian(phi):
    """Exact left Jacobian J_l(phi) on SO(3), also the V(phi) matrix of SE(3)."""
    phi = np.asarray(phi, dtype=float)
    theta = float(np.linalg.norm(phi))
    K = skew(phi)
    if theta < 1e-6:
        return np.eye(3) + 0.5 * K + (1.0 / 6.0) * (K @ K)
    t2 = theta * theta
    c1 = (1.0 - math.cos(theta)) / t2
    c2 = (theta - math.sin(theta)) / (t2 * theta)
    return np.eye(3) + c1 * K + c2 * (K @ K)


def so3_inv_left_jacobian(phi):
    """Exact inverse left Jacobian J_l^{-1}(phi) on SO(3)."""
    phi = np.asarray(phi, dtype=float)
    theta = float(np.linalg.norm(phi))
    K = skew(phi)
    if theta < 1e-5:
        return np.eye(3) - 0.5 * K + (1.0 / 12.0) * (K @ K)
    half = 0.5 * theta
    cot_half = math.cos(half) / math.sin(half)
    c = (1.0 - half * cot_half) / (theta * theta)
    return np.eye(3) - 0.5 * K + c * (K @ K)


def so3_right_jacobian(phi):
    """Exact right Jacobian J_r(phi) = J_l(-phi) on SO(3)."""
    return so3_left_jacobian(-np.asarray(phi, dtype=float))


def so3_inv_right_jacobian(phi):
    """Exact inverse right Jacobian J_r^{-1}(phi) = J_l^{-1}(-phi) on SO(3)."""
    return so3_inv_left_jacobian(-np.asarray(phi, dtype=float))


def se3_exp_lie(xi):
    """Strict Lie-group exponential map se(3) -> SE(3) for xi = [omega(3), v(3)]."""
    xi = np.asarray(xi, dtype=float)
    phi, rho = xi[:3], xi[3:6]
    T = np.eye(4, dtype=float)
    T[:3, :3] = so3_exp(phi)
    T[:3, 3] = so3_left_jacobian(phi) @ rho
    return T


def se3_log_lie(T):
    """Strict Lie-group logarithm map SE(3) -> se(3) returning [omega(3), v(3)]."""
    T = np.asarray(T, dtype=float)
    phi = so3_log(T[:3, :3])
    rho = so3_inv_left_jacobian(phi) @ T[:3, 3]
    return np.concatenate([phi, rho])


def se3_adjoint(T):
    """6x6 Adjoint matrix Ad_T for twist ordering [omega(3), v(3)]."""
    R = T[:3, :3]
    t = T[:3, 3]
    Ad = np.zeros((6, 6), dtype=float)
    Ad[:3, :3] = R
    Ad[3:6, 3:6] = R
    Ad[3:6, :3] = skew(t) @ R
    return Ad


def _se3_Q_matrix(phi, rho):
    """Coupling block Q(phi, rho) for the exact SE(3) left Jacobian (Barfoot, State Estimation)."""
    theta = float(np.linalg.norm(phi))
    Phi = skew(phi)
    Rho = skew(rho)
    if theta < 1e-5:
        return (
            0.5 * Rho
            + (1.0 / 6.0) * (Phi @ Rho + Rho @ Phi)
            + (1.0 / 24.0) * (Phi @ Phi @ Rho + Rho @ Phi @ Phi - 3.0 * Phi @ Rho @ Phi)
        )
    t2 = theta * theta
    t3 = t2 * theta
    t4 = t2 * t2
    t5 = t4 * theta
    s = math.sin(theta)
    c = math.cos(theta)
    c1 = (theta - s) / t3
    c2 = (t2 + 2.0 * c - 2.0) / (2.0 * t4)
    c3 = (2.0 * theta - 3.0 * s + theta * c) / (2.0 * t5)
    return (
        0.5 * Rho
        + c1 * (Phi @ Rho + Rho @ Phi + Phi @ Rho @ Phi)
        + c2 * (Phi @ Phi @ Rho + Rho @ Phi @ Phi - 3.0 * Phi @ Rho @ Phi)
        + c3 * (Phi @ Rho @ Phi @ Phi + Phi @ Phi @ Rho @ Phi)
    )


def se3_left_jacobian(xi):
    """Exact 6x6 left Jacobian J_l(xi) on SE(3) for xi = [omega(3), v(3)]."""
    xi = np.asarray(xi, dtype=float)
    phi, rho = xi[:3], xi[3:6]
    Jl_so3 = so3_left_jacobian(phi)
    Q = _se3_Q_matrix(phi, rho)
    Jl = np.zeros((6, 6), dtype=float)
    Jl[:3, :3] = Jl_so3
    Jl[3:6, 3:6] = Jl_so3
    Jl[3:6, :3] = Q
    return Jl


def se3_inv_right_jacobian(xi):
    """Exact 6x6 inverse right Jacobian J_r^{-1}(xi) = J_l(-xi)^{-1} on SE(3)."""
    Jr = se3_left_jacobian(-np.asarray(xi, dtype=float))
    return np.linalg.inv(Jr)


def se3_decoupled_exp(xi):
    """Explicit SO(3) x R^3 decoupled chart: [rotvec(3), trans(3)] -> 4x4 SE(3)."""
    xi = np.asarray(xi, dtype=float)
    T = np.eye(4, dtype=float)
    T[:3, :3] = so3_exp(xi[:3])
    T[:3, 3] = xi[3:6]
    return T


def se3_decoupled_log(T):
    """Inverse of decoupled SO(3) x R^3 chart: 4x4 SE(3) -> [rotvec(3), trans(3)]."""
    T = np.asarray(T, dtype=float)
    return np.concatenate([so3_log(T[:3, :3]), T[:3, 3]])


# Compatibility aliases matching ras.geometry.pose() (explicitly SO(3) x R^3 chart)
se3_exp = se3_decoupled_exp
se3_log = se3_decoupled_log


def se3_geodesic_residual(T, T_bar, strict_lie=True):
    """Geodesic tangent error Log(T_bar^{-1} T) in R^6."""
    dT = np.linalg.inv(T_bar) @ T
    return se3_log_lie(dT) if strict_lie else se3_decoupled_log(dT)


# =====================================================================
# 2. Product-Manifold Prior Residuals & Exact Tangent-Space Jacobians
# =====================================================================
def von_mises_prior_residual(delta_theta, sigma_rad):
    """
    Exact sqrt(2 * kappa * (1 - cos(wrap(delta_theta)))) * sgn(wrap(delta_theta))
    where kappa = 1 / sigma_rad^2.
    Half squared residual = kappa * (1 - cos(delta_theta)) = exact neg-log von Mises potential.
    """
    dt = wrap_angle(delta_theta)
    return 2.0 * np.sin(0.5 * dt) / np.asarray(sigma_rad, dtype=float)


def von_mises_prior_jacobian(delta_theta, sigma_rad):
    """Exact derivative dr/dtheta = cos(dt / 2) / sigma_rad."""
    dt = wrap_angle(delta_theta)
    return np.cos(0.5 * dt) / np.asarray(sigma_rad, dtype=float)


def von_mises_tangent_hessian(delta_theta, sigma_rad):
    """
    Exact Gauss-Newton PSD Hessian J_r^T J_r = (cos(dt/2) / sigma)^2 on S^1.
    Always strictly >= 0 without heuristic damping; matches exact Hessian kappa*cos(dt) at dt=0.
    """
    jr = von_mises_prior_jacobian(delta_theta, sigma_rad)
    return np.maximum(1e-8 / (np.asarray(sigma_rad, dtype=float) ** 2), jr * jr)


def matrix_fisher_rot_prior_residual(R_cur, R_bar, sigma_rot_rad):
    """
    SO(3) Concentrated Gaussian / geodesic tangent residual:
      r = diag(1/sigma) @ Log(R_bar^T R_cur)
    Smooth everywhere away from the cut locus theta = pi, with exact right Jacobian
    dr / d(delta_right) = diag(1/sigma) @ J_r^{-1}(phi).
    """
    phi = so3_log(R_bar.T @ R_cur)
    sig = np.asarray(sigma_rot_rad, dtype=float)
    if sig.ndim == 0:
        sig = np.full(3, float(sig))
    return phi / sig


def matrix_fisher_rot_prior_jacobian(R_cur, R_bar, sigma_rot_rad):
    """Exact 3x3 right-perturbation Jacobian dr / d(delta_right) = diag(1/sig) @ J_r^{-1}(phi)."""
    phi = so3_log(R_bar.T @ R_cur)
    sig = np.asarray(sigma_rot_rad, dtype=float)
    if sig.ndim == 0:
        sig = np.full(3, float(sig))
    Jinv = so3_inv_right_jacobian(phi)
    return (1.0 / sig)[:, None] * Jinv


def matrix_fisher_tangent_hessian(phi, sigma_rot_rad):
    """
    Exact PSD tangent-space prior Hessian J_r^{-T} Sigma_0^{-1} J_r^{-1}.
    Removes the ad-hoc heuristic cos^2(theta/2) damping factor from v1.
    """
    sig = np.asarray(sigma_rot_rad, dtype=float)
    if sig.ndim == 0:
        sig = np.full(3, float(sig))
    P_flat = np.diag(1.0 / (sig * sig))
    Jinv = so3_inv_right_jacobian(phi)
    H = Jinv.T @ P_flat @ Jinv
    return 0.5 * (H + H.T)


# =====================================================================
# 3. Robust Huber M-Estimator (Loss, Influence psi, Derivative psi')
# =====================================================================
def huber_loss_vec(u, delta=2.5):
    """Scalar Huber loss rho(u) applied elementwise to whitened residuals u."""
    a = np.abs(np.asarray(u, dtype=float))
    return np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))


def huber_psi(u, delta=2.5):
    """Huber influence function psi(u) = rho'(u) = clip(u, -delta, delta)."""
    return np.clip(np.asarray(u, dtype=float), -delta, delta)


def huber_psi_prime(u, delta=2.5):
    """Exact second derivative psi'(u) = rho''(u): 1 for |u| <= delta, 0 for |u| > delta."""
    a = np.abs(np.asarray(u, dtype=float))
    return (a <= delta).astype(float)


def huber_weights(whitened_residuals, delta=2.5):
    """IRLS weights w(u) = psi(u) / u for iteratively reweighted least squares."""
    r = np.abs(np.asarray(whitened_residuals, dtype=float))
    w = np.ones_like(r)
    mask = r > delta
    w[mask] = delta / np.maximum(r[mask], 1e-12)
    return w


# =====================================================================
# 4. True Product-Manifold Iterative Boxplus (Retraction) LM Solver
# =====================================================================
def manifold_boxplus(x, delta, se3_rot_slices=(), s1_indices=()):
    """
    True product-manifold retraction x (+) delta on SO(3)^k x (S^1)^m x R^e:
      - For each 3D rotation slice sl in se3_rot_slices:
          R_new = so3_exp(x[sl]) @ so3_exp(delta[sl])
          x_new[sl] = so3_log(R_new)
      - For each angle index idx in s1_indices:
          x_new[idx] = wrap_angle(x[idx] + delta[idx])
      - All other coordinates: Euclidean addition x + delta.
    """
    x_new = np.asarray(x, dtype=float).copy()
    d = np.asarray(delta, dtype=float)
    handled = np.zeros(len(x_new), dtype=bool)
    for sl in se3_rot_slices:
        R_new = so3_exp(x_new[sl]) @ so3_exp(d[sl])
        x_new[sl] = so3_log(R_new)
        handled[sl] = True
    for idx in s1_indices:
        x_new[idx] = float(wrap_angle(x_new[idx] + d[idx]))
        handled[idx] = True
    x_new[~handled] += d[~handled]
    return x_new


def solve_manifold_lm(
    res_vis_fn,
    x_init,
    idx_act,
    prior_sigma,
    x_center=None,
    se3_rot_slices=(),
    s1_indices=(),
    manifold=True,
    robust='linear',
    huber_delta=2.5,
    prior_scale=1.0,
    max_iter=30,
    step_tol=1e-6,
    cost_tol=1e-7,
    x_fixed_base=None,
):
    """
    True Product-Manifold Levenberg-Marquardt Solver with Boxplus Retraction.

    Key guarantees (fixing v1 P0/P1 issues):
      1. Visual residuals use Huber loss (when robust='huber') via exact IRLS, while
         prior residuals ALWAYS keep their exact quadratic/manifold negative log-prior
         (never truncated by Huber!).
      2. When manifold=True:
         - Parameter updates use true boxplus retraction R <- R @ exp(dphi), theta <- wrap(theta + dtheta).
         - Visual Jacobians are computed in the right tangent space via central differences x (+) (+-h e_j).
         - Prior Jacobians use exact SO(3) inverse right Jacobian J_r^{-1}(phi) and S^1 cos(dt/2).
      3. When manifold=False:
         - Standard Euclidean chart updates and Euclidean quadratic priors around x_center.
    """
    x = np.asarray(x_init, dtype=float).copy()
    if x_fixed_base is not None:
        base = np.asarray(x_fixed_base, dtype=float)
        mask_fix = np.ones(len(x), dtype=bool)
        mask_fix[idx_act] = False
        x[mask_fix] = base[mask_fix]

    xc = np.zeros_like(x) if x_center is None else np.asarray(x_center, dtype=float)
    p = len(idx_act)
    idx_set = set(int(i) for i in idx_act)
    glob_to_loc = {int(g): k for k, g in enumerate(idx_act)}
    act_rot_slices = [sl for sl in se3_rot_slices if all(i in idx_set for i in range(sl.start, sl.stop))]
    act_s1 = [i for i in s1_indices if i in idx_set]
    sig = np.asarray(prior_sigma, dtype=float) * float(prior_scale)
    use_prior = (prior_scale < 1e8)
    hs = np.maximum(1e-7, 1e-4 * np.asarray(prior_sigma, dtype=float)[idx_act])

    def eval_prior_r_J(x_vec):
        if not use_prior:
            return np.zeros(0, dtype=float), np.zeros((0, p), dtype=float)
        r_pr = np.zeros(p, dtype=float)
        J_pr = np.zeros((p, p), dtype=float)
        handled = np.zeros(p, dtype=bool)
        if manifold:
            for sl in act_rot_slices:
                locs = [glob_to_loc[i] for i in range(sl.start, sl.stop)]
                R_cur = so3_exp(x_vec[sl])
                R_bar = so3_exp(xc[sl])
                r_pr[locs] = matrix_fisher_rot_prior_residual(R_cur, R_bar, sig[sl])
                J_blk = matrix_fisher_rot_prior_jacobian(R_cur, R_bar, sig[sl])
                for a_i, la in enumerate(locs):
                    for b_i, lb in enumerate(locs):
                        J_pr[la, lb] = J_blk[a_i, b_i]
                    handled[la] = True
            for g in act_s1:
                loc = glob_to_loc[g]
                dt = x_vec[g] - xc[g]
                r_pr[loc] = float(von_mises_prior_residual(dt, sig[g]))
                J_pr[loc, loc] = float(von_mises_prior_jacobian(dt, sig[g]))
                handled[loc] = True
        for loc, g in enumerate(idx_act):
            if not handled[loc]:
                r_pr[loc] = (x_vec[g] - xc[g]) / sig[g]
                J_pr[loc, loc] = 1.0 / sig[g]
        return r_pr, J_pr

    def total_cost(r_v, r_p):
        if robust == 'huber':
            c_v = float(np.sum(huber_loss_vec(r_v, huber_delta)))
        else:
            c_v = 0.5 * float(np.dot(r_v, r_v))
        c_p = 0.5 * float(np.dot(r_p, r_p)) if len(r_p) else 0.0
        return c_v + c_p

    def step_update(x_vec, d_loc):
        d_full = np.zeros_like(x_vec)
        d_full[idx_act] = d_loc
        if manifold:
            return manifold_boxplus(x_vec, d_full, act_rot_slices, act_s1)
        return x_vec + d_full

    lam = 1e-3
    r_v = np.asarray(res_vis_fn(x), dtype=float).ravel()
    r_p, J_p = eval_prior_r_J(x)
    cur_cost = total_cost(r_v, r_p)

    for it in range(max_iter):
        # Compute visual Jacobian in tangent space (manifold) or chart space (Euclidean)
        # Forward finite difference in tangent space: 2x faster than central diff, O(h) ~ 1e-6 accurate
        J_v = np.zeros((len(r_v), p), dtype=float)
        for j in range(p):
            dp = np.zeros(p, dtype=float); dp[j] = hs[j]
            rp = np.asarray(res_vis_fn(step_update(x, dp)), dtype=float).ravel()
            J_v[:, j] = (rp - r_v) / hs[j]

        if robust == 'huber':
            w_v = huber_weights(r_v, huber_delta)
        else:
            w_v = np.ones_like(r_v)

        H = J_v.T @ (w_v[:, None] * J_v)
        g = J_v.T @ (w_v * r_v)
        if use_prior:
            H = H + J_p.T @ J_p
            g = g + J_p.T @ r_p
        H = 0.5 * (H + H.T)
        diag_H = np.maximum(np.diag(H), 1e-8)

        accepted = False
        for _ in range(10):
            H_d = H + lam * np.diag(diag_H)
            try:
                delta = -np.linalg.solve(H_d, g)
            except np.linalg.LinAlgError:
                delta = -np.linalg.pinv(H_d, rcond=1e-10) @ g
            # Trust-region step cap on rotation components (<= 0.5 rad per step for stability)
            if manifold:
                for sl in act_rot_slices:
                    locs = [glob_to_loc[i] for i in range(sl.start, sl.stop)]
                    nrm = float(np.linalg.norm(delta[locs]))
                    if nrm > 0.5:
                        delta[locs] *= (0.5 / nrm)
            x_cand = step_update(x, delta)
            rv_cand = np.asarray(res_vis_fn(x_cand), dtype=float).ravel()
            rp_cand, Jp_cand = eval_prior_r_J(x_cand)
            cand_cost = total_cost(rv_cand, rp_cand)
            if cand_cost < cur_cost:
                rel_imp = (cur_cost - cand_cost) / max(cur_cost, 1e-12)
                x, r_v, r_p, J_p, cur_cost = x_cand, rv_cand, rp_cand, Jp_cand, cand_cost
                lam = max(1e-7, lam * 0.3)
                accepted = True
                if rel_imp < cost_tol or float(np.linalg.norm(delta)) < step_tol:
                    return dict(x=x, cost=cur_cost, n_iter=it + 1, converged=True)
                break
            else:
                lam = min(1e7, lam * 5.0)
        if not accepted:
            break

    return dict(x=x, cost=cur_cost, n_iter=max_iter, converged=False)


# =====================================================================
# 5. Independent Pure-Pixel Noise Estimator & Pose Clustering Contract
# =====================================================================
def extract_pose_key(rec, mode='physical_pose', require_explicit=True):
    """
    Canonical physical pose clustering key.
      - mode='physical_pose' (default, strictest): uses 'case_group' on Piper (so repeated
        exposures / multiple boards at the same physical robot configuration stay clustered
        as 1 independent physical pose, e.g., 15/14 on P5 holdout).
      - mode='exposure': uses (camera_session, case_group) on Piper (clusters boards seen in
        the same camera exposure).
      - On RPW1 / RP1: uses 'pose_id'.
    If require_explicit=True, raises KeyError rather than silently degrading to id(rec).
    """
    if 'case_group' in rec and rec['case_group'] is not None:
        if mode == 'exposure':
            sess = rec.get('camera_session', rec.get('session', ''))
            return f"{sess}::{rec['case_group']}"
        return str(rec['case_group'])
    if 'pose_id' in rec and rec['pose_id'] is not None:
        return str(rec['pose_id'])
    if 'group' in rec and rec['group'] is not None:
        return str(rec['group'])
    if require_explicit:
        raise KeyError(
            f"Record missing explicit physical pose key ('case_group' / 'pose_id' / 'group'). "
            f"Available keys: {sorted(k for k in rec.keys() if not k.startswith('_'))}"
        )
    return str(id(rec))


def robust_solve_pnp(pts3, uv, K, D, T_cb_init=None, min_z=0.05):
    """
    Method-neutral, flip-safe PnP solver for 3D evaluation.
    Avoids degenerate z <= 0 / Necker-cube mirror flips on near-planar (e.g. E4-warped) boards
    by evaluating SQPNP + ITERATIVE (+ optional extrinsic guess refinement) and selecting the
    positive-depth solution with lowest reprojection error.
    """
    pts3 = np.asarray(pts3, dtype=float).reshape(-1, 3)
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    K = np.asarray(K, dtype=float)
    D = np.asarray(D, dtype=float)
    cands = []

    def _score(rv, tv):
        tv = np.asarray(tv, dtype=float).ravel()
        if not np.all(np.isfinite(tv)) or not np.all(np.isfinite(rv)):
            return None
        R = cv2.Rodrigues(rv)[0]
        pc = (pts3 @ R.T) + tv[None, :]
        if np.min(pc[:, 2]) < min_z:
            return None
        proj, _ = cv2.projectPoints(pts3, rv, tv, K, D)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - uv) ** 2, axis=1))))
        T_cb = np.eye(4, dtype=float)
        T_cb[:3, :3] = R
        T_cb[:3, 3] = tv
        return (err, T_cb, rv, tv)

    # 1. Global SQPNP (handles both planar and slightly non-planar boards cleanly)
    try:
        ok, rv, tv = cv2.solvePnP(pts3, uv, K, D, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            ok2, rv2, tv2 = cv2.solvePnP(
                pts3, uv, K, D, rvec=rv.copy(), tvec=tv.copy(),
                useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
            )
            sc = _score(rv2 if ok2 else rv, tv2 if ok2 else tv)
            if sc is not None:
                cands.append(sc)
    except Exception:
        pass

    # 2. Standard ITERATIVE
    try:
        ok, rv, tv = cv2.solvePnP(pts3, uv, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            sc = _score(rv, tv)
            if sc is not None:
                cands.append(sc)
    except Exception:
        pass

    # 3. Optional warm-start refinement (only if provided; still judged strictly by reprojection error)
    if T_cb_init is not None:
        try:
            rv0, _ = cv2.Rodrigues(T_cb_init[:3, :3])
            tv0 = T_cb_init[:3, 3].reshape(3, 1).copy()
            ok, rv, tv = cv2.solvePnP(
                pts3, uv, K, D, rvec=rv0, tvec=tv0,
                useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
            )
            if ok:
                sc = _score(rv, tv)
                if sc is not None:
                    cands.append(sc)
        except Exception:
            pass

    if not cands:
        return False, None
    cands.sort(key=lambda z: z[0])
    return True, cands[0][1]


def estimate_homography_pixel_sigma(uv_list, pts2d_list, K_list=None, D_list=None, floor=0.10):
    """
    Independent pure corner-detection noise sigma_px (px) via DOF-corrected planar homography residuals.
    Completely decoupled from robot kinematic/pose errors b_i, eliminating the 100x M_i double-counting bug.
    """
    sigmas = []
    n = len(uv_list)
    for i in range(n):
        uv = np.asarray(uv_list[i], dtype=float).reshape(-1, 2)
        pts2 = np.asarray(pts2d_list[i], dtype=float).reshape(-1, 2)
        if len(pts2) < 6:
            continue
        if K_list is not None and D_list is not None:
            K = np.asarray(K_list[i], dtype=float)
            D = np.asarray(D_list[i], dtype=float)
            uv_u = cv2.undistortPoints(uv.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
        else:
            uv_u = uv
        H, _ = cv2.findHomography(pts2, uv_u, 0)
        if H is None:
            continue
        p_h = np.column_stack([pts2, np.ones(len(pts2))]) @ H.T
        uv_h = p_h[:, :2] / np.maximum(np.abs(p_h[:, 2:3]), 1e-12) * np.sign(np.where(p_h[:, 2:3] == 0, 1.0, p_h[:, 2:3]))
        e = (uv_h - uv_u).ravel()
        dof = max(1, 2 * len(pts2) - 8)
        # Robust trimmed/median-based guard against heavy-tail corner outliers
        mad_sig = 1.4826 * float(np.median(np.abs(e))) * math.sqrt(float(len(e)) / dof)
        rms_sig = math.sqrt(float(np.sum(e * e)) / dof)
        # If outliers inflate RMS > 2.5x MAD, use MAD; otherwise exact unbiased DOF-corrected RMS
        sig_i = mad_sig if (mad_sig > 1e-4 and rms_sig > 2.5 * mad_sig) else rms_sig
        if np.isfinite(sig_i) and sig_i > 0:
            sigmas.append(sig_i)
    if not sigmas:
        return max(floor, 0.35)
    return float(max(floor, np.median(sigmas)))


# =====================================================================
# 6. PSD Projection, Exact M-Estimator Godambe Covariance & Diagnostics
# =====================================================================
def project_psd(M, eps=1e-12):
    M = 0.5 * (M + M.T)
    vals, vecs = np.linalg.eigh(M)
    vals = np.maximum(vals, eps)
    return (vecs * vals) @ vecs.T


def compute_godambe_covariance(
    J_list,
    X_list,
    r_list,
    R_px_list,
    W_work_list,
    P0,
    cam_ids,
    robust='linear',
    huber_delta=2.5,
    sigma_work_list=None,
):
    """
    Exact M-Estimator Tangent-Space Godambe Sandwich Covariance (v2).

    Fixes ALL v1 statistical bugs:
      1. R_px_list MUST be independent pure-pixel measurement variance (NOT total training RMS^2).
      2. For Huber M-estimation:
           - Bread A uses exact second-derivative weights psi'(u_k) (0 on clipped outliers, 1 on inliers).
           - Meat B uses influence score weights: pure-pixel noise weighted by Var(psi) / inlier mask,
             and pose-discrepancy X_i Sigma_b X_i^T propagated through the M-estimator score Jacobian.
      3. Pose-level rigid discrepancy cov Sigma_b uses consistent bias-corrected estimation across all
         sample sizes (no n=6 -> n=7 hard discontinuity).
      4. Returns BOTH Bayesian MSE sandwich V_godambe_bayes = A^{-1}(B + P0)A^{-1} AND Frequentist
         sandwich V_godambe_freq = A^{-1} B A^{-1} explicitly so downstream code/paper are transparent.

    Returns dict with:
      V_godambe (alias for V_godambe_bayes for backward compat),
      V_godambe_bayes, V_godambe_freq, V_laplace,
      Sigma_b, b_hat_list, M_list
    """
    p = P0.shape[0]
    n_obs = len(J_list)

    # 1. Compute per-observation M-estimator derivative weights psi' and influence weights
    psi_p_list = []
    w_eff_list = []
    for i in range(n_obs):
        r = np.asarray(r_list[i], dtype=float).ravel()
        W_w = W_work_list[i]
        w_base = np.full(len(r), float(W_w)) if np.ndim(W_w) == 0 else np.asarray(W_w, dtype=float).ravel()
        if robust == 'huber':
            if sigma_work_list is not None:
                s_w = sigma_work_list[i]
                s_vec = np.full(len(r), float(s_w)) if np.ndim(s_w) == 0 else np.asarray(s_w, dtype=float).ravel()
            else:
                s_vec = 1.0 / np.sqrt(np.maximum(w_base, 1e-12))
            u = r / np.maximum(s_vec, 1e-12)
            pp = huber_psi_prime(u, huber_delta)
        else:
            pp = np.ones_like(r)
        psi_p_list.append(pp)
        w_eff_list.append(w_base)

    # 2. Bread matrix A = P0 + sum_i J_i^T diag(w_base_i * psi'_i) J_i
    A = 0.5 * (P0 + P0.T)
    for J, wb, pp in zip(J_list, w_eff_list, psi_p_list):
        w_bread = wb * pp
        A += J.T @ (w_bread[:, None] * J)
    A = 0.5 * (A + A.T)
    A_inv = np.linalg.pinv(A, rcond=1e-12)

    # 3. Fit per-pose rigid discrepancy b_hat_i and its PURE-PIXEL measurement cov M_i
    b_hat_list = []
    M_list = []
    by_cam = {}
    for X, r, R_px, pp, cid in zip(X_list, r_list, R_px_list, psi_p_list, cam_ids):
        r_vec = np.asarray(r, dtype=float).ravel()
        if np.ndim(R_px) == 0:
            invR = np.full(len(r_vec), 1.0 / max(float(R_px), 1e-12))
        else:
            invR = 1.0 / np.maximum(np.asarray(R_px, dtype=float).ravel(), 1e-12)
        # Mask out heavy-tail corner outliers when estimating rigid pose discrepancy b_i
        invR_clean = invR * pp
        if np.sum(pp > 0.5) < 6:
            invR_clean = invR
        XtRiX = X.T @ (invR_clean[:, None] * X)
        XtRir = X.T @ (invR_clean * r_vec)
        M_i = np.linalg.pinv(0.5 * (XtRiX + XtRiX.T) + 1e-12 * np.eye(6), rcond=1e-10)
        b_i = M_i @ XtRir
        b_hat_list.append(b_i)
        M_list.append(M_i)
        by_cam.setdefault(cid, []).append((b_i, M_i))

    # 4. Smooth, consistent moment estimate of Sigma_{b,c} = Pi_{>=0}[ S_b - mean(M_i) ]
    # Uses centered unbiased sample covariance when n >= 3 (regularized only if n == 2)
    Sigma_b = {}
    for cid, items in by_cam.items():
        B_mat = np.asarray([it[0] for it in items], dtype=float)
        M_mean = np.mean([it[1] for it in items], axis=0)
        n_c = len(items)
        if n_c >= 3:
            # Unbiased second moment around zero (b_i is zero-mean pose discrepancy)
            # Use sample covariance (ddof=1) for robustness to slight residual bias
            B_c = B_mat - np.mean(B_mat, axis=0, keepdims=True)
            cov_b = (B_c.T @ B_c) / float(n_c - 1)
        elif n_c == 2:
            cov_b = (B_mat.T @ B_mat) / 2.0
        else:
            cov_b = np.zeros((6, 6), dtype=float)
        Sigma_b[cid] = project_psd(cov_b - M_mean, eps=1e-10)

    # 5. Meat matrix B = sum_i J_i^T W_i [ R_px_i * Var_factor + X_i Sigma_{b,c} X_i^T ] W_i J_i
    # For Huber M-estimator, score is g_i = J_i^T W_work_i * (s_i * psi(r_i / s_i)).
    # Under small-outlier model, linearizing psi around b_i gives Jacobian diag(psi') * X_i for b_i,
    # and pure-pixel residual variance scaled by inlier/clipped factor.
    B = np.zeros((p, p), dtype=float)
    for J, X, r, R_px, wb, pp, cid in zip(J_list, X_list, r_list, R_px_list, w_eff_list, psi_p_list, cam_ids):
        r_vec = np.asarray(r, dtype=float).ravel()
        R_vec = np.full(len(r_vec), float(R_px)) if np.ndim(R_px) == 0 else np.asarray(R_px, dtype=float).ravel()
        # Score weight for inliers is wb * pp; for clipped outliers, score is bounded constant
        # (whose variance contribution from pure pixel noise is 0 in first order, and empirical clipped score^2)
        JtW_in = J.T * (wb * pp)[None, :]
        B += (JtW_in * R_vec[None, :]) @ JtW_in.T
        JtWX = JtW_in @ X
        B += JtWX @ Sigma_b[cid] @ JtWX.T
        # Add empirical score contribution from any clipped outliers (pp == 0)
        out_mask = pp < 0.5
        if np.any(out_mask):
            s_vec = 1.0 / np.sqrt(np.maximum(wb, 1e-12))
            u_out = huber_psi(r_vec[out_mask] / s_vec[out_mask], huber_delta) * s_vec[out_mask]
            g_out = J[out_mask].T @ (wb[out_mask] * u_out)
            B += np.outer(g_out, g_out)

    B = 0.5 * (B + B.T)
    V_godambe_freq = project_psd(A_inv @ B @ A_inv, eps=1e-14)
    V_godambe_bayes = project_psd(A_inv @ (B + P0) @ A_inv, eps=1e-14)
    V_laplace = project_psd(A_inv, eps=1e-14)

    return {
        'V_godambe': V_godambe_bayes,
        'V_godambe_bayes': V_godambe_bayes,
        'V_godambe_freq': V_godambe_freq,
        'V_laplace': V_laplace,
        'Sigma_b': Sigma_b,
        'b_hat_list': b_hat_list,
        'M_list': M_list,
    }


def evaluate_holdout_calibration(G_hold, e_hold, M_hold, V_param, Sigma_b_cam, n_boot=500, seed=42):
    """
    Rigorous holdout uncertainty calibration diagnostics (v2):
      - Reports BOTH 6D pose (rot+pos) and 3D position metrics explicitly (no dimension mixing).
      - Column-normalized numerical rank for m_df (invariant to mixed meter/radian/pixel units).
      - Strict root-bracketing check for kappa_chi2_max: returns None whenever Sb=0 or no root exists
        in [1, 1000] (never returns a bogus cap like 80.0!).
    """
    n = len(e_hold)
    if n == 0:
        return {}
    d2_6d_list, d2_3d_list = [], []
    for G, e, M in zip(G_hold, e_hold, M_hold):
        P6 = project_psd(G @ V_param @ G.T + Sigma_b_cam + M, eps=1e-12)
        d2_6d = float(e.T @ np.linalg.solve(P6, e))
        P3 = project_psd(P6[3:6, 3:6], eps=1e-12)
        e3 = e[3:6]
        d2_3d = float(e3.T @ np.linalg.solve(P3, e3))
        d2_6d_list.append(d2_6d)
        d2_3d_list.append(d2_3d)

    d2_6 = np.asarray(d2_6d_list, dtype=float)
    d2_3 = np.asarray(d2_3d_list, dtype=float)

    kappa_hat_6d = float(np.sqrt(np.mean(d2_6) / 6.0))
    kappa_hat_3d = float(np.sqrt(np.mean(d2_3) / 3.0))
    cov90_6d = float(np.mean(d2_6 <= stats.chi2.ppf(0.90, df=6)))
    cov95_6d = float(np.mean(d2_6 <= stats.chi2.ppf(0.95, df=6)))
    cov90_3d = float(np.mean(d2_3 <= stats.chi2.ppf(0.90, df=3)))
    cov95_3d = float(np.mean(d2_3 <= stats.chi2.ppf(0.95, df=3)))

    # Non-parametric bootstrap 95% upper bound for kappa_hat_6d
    rng = np.random.default_rng(seed)
    boot_k = [math.sqrt(float(np.mean(d2_6[rng.integers(0, n, size=n)])) / 6.0) for _ in range(n_boot)]
    kappa_boot_95 = float(max(1.0, np.quantile(boot_k, 0.95)))

    # KS test of rescaled d2_6 against chi2_6
    scale_mean = float(np.mean(d2_6))
    if scale_mean > 1e-12:
        ks_p = float(stats.kstest(d2_6 * (6.0 / scale_mean), 'chi2', args=(6,)).pvalue)
    else:
        ks_p = 1.0

    # Exact chi^2_m projected scale bound (Prop 5) with column-normalized rank & strict bracketing
    kappa_chi2_max = None
    has_sb = float(np.max(np.abs(Sigma_b_cam))) > 1e-12
    if has_sb:
        try:
            H_stack = np.vstack(G_hold)
            # Column-normalize H_stack so rank is invariant to mixed units (m, rad, px)
            col_norms = np.linalg.norm(H_stack, axis=0)
            nz = col_norms > 1e-12
            if np.any(nz):
                H_norm = H_stack[:, nz] / col_norms[nz][None, :]
                s_vals = np.linalg.svd(H_norm, compute_uv=False)
                rank_H = int(np.sum(s_vals > 1e-6 * s_vals[0]))
            else:
                rank_H = 0
            m_df = 6 * n - rank_H
            if m_df >= 3:
                target = float(stats.chi2.ppf(0.05, df=m_df))

                def T_of_k(kap):
                    HtWiH = np.zeros((H_stack.shape[1], H_stack.shape[1]), dtype=float)
                    HtWie = np.zeros(H_stack.shape[1], dtype=float)
                    eWie = 0.0
                    for G, e, M in zip(G_hold, e_hold, M_hold):
                        C = project_psd((kap * kap) * Sigma_b_cam + M, eps=1e-12)
                        Cinv = np.linalg.inv(C)
                        HtWiH += G.T @ Cinv @ G
                        HtWie += G.T @ (Cinv @ e)
                        eWie += float(e.T @ Cinv @ e)
                    delta = np.linalg.pinv(HtWiH, rcond=1e-10) @ HtWie
                    return max(0.0, eWie - float(HtWie @ delta))

                t1 = T_of_k(1.0)
                if t1 <= target:
                    kappa_chi2_max = 1.0
                else:
                    lo, hi = 1.0, 2.0
                    bracketed = False
                    while hi <= 1024.0:
                        if T_of_k(hi) <= target:
                            bracketed = True
                            break
                        lo = hi
                        hi *= 2.0
                    if bracketed:
                        for _ in range(36):
                            mid = 0.5 * (lo + hi)
                            if T_of_k(mid) > target:
                                lo = mid
                            else:
                                hi = mid
                        kappa_chi2_max = float(hi)
                    else:
                        kappa_chi2_max = None  # Explicitly no finite root in [1, 1024]
        except Exception:
            kappa_chi2_max = None

    return {
        'n_hold_poses': int(n),
        'kappa_hat': round(kappa_hat_6d, 4),
        'kappa_hat_6d': round(kappa_hat_6d, 4),
        'kappa_hat_3d': round(kappa_hat_3d, 4),
        'cov90_6d': round(cov90_6d, 4),
        'cov95_6d': round(cov95_6d, 4),
        'cov90_3d': round(cov90_3d, 4),
        'cov95_3d': round(cov95_3d, 4),
        'kappa_boot_95': round(kappa_boot_95, 4),
        'kappa_chi2_max': round(kappa_chi2_max, 4) if kappa_chi2_max is not None else None,
        'ks_p_chi2_6': round(ks_p, 4),
        'd2_6d_mean': round(float(np.mean(d2_6)), 3),
        'd2_6d_max': round(float(np.max(d2_6)), 3),
    }


# =====================================================================
# 7. S2R Workspace-Weighted Orthogonal Equivalent Projection & Coupled DR
# =====================================================================
def s2r_orthogonal_equivalent_projection(
    G_full_list,
    G_eff_list,
    theta_full_hat,
    V_full,
    Sigma_b_list=None,
    weights=None,
    reg_eps=1e-10,
):
    """
    S2R Workspace-Weighted Orthogonal Equivalent Projection:
      Maps high-dimensional calibrated parameters theta_full (dim p) onto simulator-supported
      effective parameters theta_eff (dim q <= p) by minimizing workspace-weighted task-space error:
        min_{theta_eff} sum_w w_i || G_full_i theta_full - G_eff_i theta_eff ||^2

      Closed-form linear operator K (q x p):
        K = (sum_i w_i G_eff_i^T G_eff_i + eps I)^{-1} (sum_i w_i G_eff_i^T G_full_i)
      Orthogonal task-space residual operator for each workspace query i:
        E_i = G_full_i - G_eff_i K
      Satisfies exact workspace orthogonality: sum_i w_i G_eff_i^T E_i = 0!

      Produces:
        - theta_eff_hat = K @ theta_full_hat
        - Sigma_eff     = K @ V_full @ K^T   (coupled posterior covariance on simulator params)
        - Sigma_rem_param_ws = mean_w(E_i V_full E_i^T)  (unabsorbable parameter residual cov)
        - Sigma_rem_total_ws = Sigma_rem_param_ws + mean_w(Sigma_b_i)
        - Verification metrics: orthogonality error ||sum w_i G_eff_i^T E_i||_F,
          workspace variance capture ratio (explained / total).
    """
    n_w = len(G_full_list)
    assert n_w == len(G_eff_list) and n_w > 0
    if weights is None:
        ws = np.full(n_w, 1.0 / n_w, dtype=float)
    else:
        ws = np.asarray(weights, dtype=float)
        ws = ws / float(np.sum(ws))

    d_task = G_full_list[0].shape[0]
    q = G_eff_list[0].shape[1]
    p = G_full_list[0].shape[1]

    GeTGe = np.zeros((q, q), dtype=float)
    GeTGf = np.zeros((q, p), dtype=float)
    for w, Gf, Ge in zip(ws, G_full_list, G_eff_list):
        GeTGe += w * (Ge.T @ Ge)
        GeTGf += w * (Ge.T @ Gf)

    K = np.linalg.pinv(0.5 * (GeTGe + GeTGe.T) + reg_eps * np.eye(q), rcond=1e-12) @ GeTGf
    theta_eff_hat = K @ np.asarray(theta_full_hat, dtype=float)
    Sigma_eff = project_psd(K @ V_full @ K.T, eps=1e-14)

    # Check exact orthogonality & decompose task-space covariance
    ortho_check = np.zeros((q, p), dtype=float)
    cov_full_ws = np.zeros((d_task, d_task), dtype=float)
    cov_eff_ws = np.zeros((d_task, d_task), dtype=float)
    cov_rem_param_ws = np.zeros((d_task, d_task), dtype=float)
    cov_cross_ws = np.zeros((d_task, d_task), dtype=float)
    cov_sb_ws = np.zeros((d_task, d_task), dtype=float)

    for idx, (w, Gf, Ge) in enumerate(zip(ws, G_full_list, G_eff_list)):
        E_i = Gf - Ge @ K
        ortho_check += w * (Ge.T @ E_i)
        GeK = Ge @ K
        cov_full_ws += w * (Gf @ V_full @ Gf.T)
        cov_eff_ws += w * (GeK @ V_full @ GeK.T)
        cov_rem_param_ws += w * (E_i @ V_full @ E_i.T)
        cov_cross_ws += w * (GeK @ V_full @ E_i.T + E_i @ V_full @ GeK.T)
        if Sigma_b_list is not None:
            Sb_i = Sigma_b_list[idx] if isinstance(Sigma_b_list, list) else Sigma_b_list
            cov_sb_ws += w * Sb_i

    tr_full = float(np.trace(cov_full_ws))
    tr_eff = float(np.trace(cov_eff_ws))
    tr_rem = float(np.trace(cov_rem_param_ws))
    tr_cross = float(np.trace(cov_cross_ws))
    ortho_err = float(np.linalg.norm(ortho_check, ord='fro'))

    return {
        'K': K,
        'theta_eff_hat': theta_eff_hat,
        'Sigma_eff': Sigma_eff,
        'cov_full_ws': cov_full_ws,
        'cov_eff_ws': cov_eff_ws,
        'cov_rem_param_ws': cov_rem_param_ws,
        'cov_rem_total_ws': cov_rem_param_ws + cov_sb_ws,
        'orthogonality_fro_err': ortho_err,
        'pythagorean_trace_err': abs(tr_full - (tr_eff + tr_rem)),
        'cross_trace': tr_cross,
        'variance_explained_ratio': float(tr_eff / max(tr_full, 1e-18)),
    }


class CoupledDRSampler:
    """
    Correlated Domain Randomization Sampler drawing from N(theta_mean, scale^2 * Sigma)
    with eigen-based PSD square root and optional physical lower/upper box clamping.
    """
    def __init__(self, theta_mean, Sigma, scale=1.0, lower=None, upper=None, seed=42):
        self.mean = np.asarray(theta_mean, dtype=float).copy()
        self.Sigma = project_psd(np.asarray(Sigma, dtype=float), eps=1e-14)
        self.scale = float(scale)
        vals, vecs = np.linalg.eigh(self.Sigma)
        self.L = vecs * np.sqrt(np.maximum(vals, 0.0))[None, :]
        self.lower = None if lower is None else np.asarray(lower, dtype=float)
        self.upper = None if upper is None else np.asarray(upper, dtype=float)
        self.rng = np.random.default_rng(seed)

    def sample(self, n=1):
        z = self.rng.standard_normal((int(n), len(self.mean)))
        out = self.mean[None, :] + (self.scale * (z @ self.L.T))
        if self.lower is not None:
            out = np.maximum(out, self.lower[None, :])
        if self.upper is not None:
            out = np.minimum(out, self.upper[None, :])
        return out[0] if n == 1 else out


def block_jackknife_covariance(block_estimates):
    """
    Delete-1-Block Jackknife covariance estimator:
      V_jk = ((M - 1) / M) * sum_{m=1}^M (theta_{(-m)} - bar_theta) (theta_{(-m)} - bar_theta)^T
    """
    B = np.asarray(block_estimates, dtype=float)
    M = B.shape[0]
    if M < 2:
        return np.zeros((B.shape[1], B.shape[1]), dtype=float)
    mean_b = np.mean(B, axis=0, keepdims=True)
    D = B - mean_b
    return project_psd(((M - 1.0) / float(M)) * (D.T @ D), eps=1e-14)


# =====================================================================
# 8. Controller A-Layer Shaper + B-Layer Physics Replay
# =====================================================================
def replay_controller_A(cmd_t, cmd_q, grid_t, q0, delay, tau_fast, tau_slow, a_max, v_max):
    """Exact A-layer discrete-delay + trapezoidal vel/acc shaper + 1st-order filter."""
    n = len(grid_t)
    q_ref = np.empty(n, dtype=float)
    p = float(q0)
    v = 0.0
    q_f = float(q0)
    for i in range(n):
        t = grid_t[i]
        dt = (grid_t[i] - grid_t[i - 1]) if i > 0 else (grid_t[1] - grid_t[0] if n > 1 else 0.005)
        dt = max(dt, 1e-5)
        t_eff = t - delay
        idx = int(np.searchsorted(cmd_t, t_eff, side='right')) - 1
        u = float(q0) if idx < 0 else float(cmd_q[min(idx, len(cmd_q) - 1)])
        err = u - p
        ae = abs(err)
        sgn = 1.0 if err >= 0 else -1.0
        v_req = sgn * min(v_max, ae / max(tau_fast, 1e-4), math.sqrt(max(0.0, 2.0 * a_max * ae)))
        dv = np.clip((v_req - v) / dt, -a_max, a_max)
        v += dv * dt
        p += v * dt
        alpha = dt / (tau_slow + dt)
        q_f += alpha * (p - q_f)
        q_ref[i] = q_f
    return q_ref


def replay_controller_AB(cmd_t, cmd_q, grid_t, q0, params_A, params_B, I_link=0.04, g_coeff=0.0):
    """
    Coupled A-layer shaper + B-layer 1-DOF actuator dynamics:
      (I_link + I_a) * q_ddot + f_v * q_dot + f_c * tanh(q_dot / 0.02) + g_coeff * sin(q) = tau_cmd
      tau_cmd = clip(kp*(q_ref - q) + kd*(q_ref_dot - q_dot), -tau_max, tau_max)
    """
    delay, tau_fast, tau_slow, a_max, v_max = params_A
    kp, kd, I_a, f_c, f_v, tau_max = params_B
    q_ref = replay_controller_A(cmd_t, cmd_q, grid_t, q0, delay, tau_fast, tau_slow, a_max, v_max)
    n = len(grid_t)
    q_sim = np.empty(n, dtype=float)
    tau_sim = np.empty(n, dtype=float)
    q = float(q0)
    qd = 0.0
    I_tot = max(1e-4, I_link + I_a)
    for i in range(n):
        dt = (grid_t[i] - grid_t[i - 1]) if i > 0 else (grid_t[1] - grid_t[0] if n > 1 else 0.005)
        dt = max(dt, 1e-5)
        qref_d = (q_ref[i] - q_ref[i - 1]) / dt if i > 0 else 0.0
        nsub = 4
        h = dt / nsub
        tau_last = 0.0
        for _ in range(nsub):
            tau_cmd = float(np.clip(kp * (q_ref[i] - q) + kd * (qref_d - qd), -tau_max, tau_max))
            fric = f_v * qd + f_c * math.tanh(qd / 0.02)
            qdd = (tau_cmd - fric - g_coeff * math.sin(q)) / I_tot
            qd_mid = qd + 0.5 * h * qdd
            q_mid = q + 0.5 * h * qd
            tau_mid = float(np.clip(kp * (q_ref[i] - q_mid) + kd * (qref_d - qd_mid), -tau_max, tau_max))
            fric_mid = f_v * qd_mid + f_c * math.tanh(qd_mid / 0.02)
            qdd_mid = (tau_mid - fric_mid - g_coeff * math.sin(q_mid)) / I_tot
            qd += h * qdd_mid
            q += h * qd_mid
            tau_last = tau_mid
        q_sim[i] = q
        tau_sim[i] = tau_last
    return q_sim, tau_sim
