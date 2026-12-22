"""Joint board/mount/backlash MAP calibration with optional joint EIV.

Intrinsics stay fixed. Only training observations enter this module's fit.
Latents are shared by all boards in a camera exposure and never refitted in
validation. Base optical parameters retain the historical x/layout contract.
"""
from collections import Counter
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation
from ras.align.robot.solve._numeric import pose, json_value, check_pose
from .geometry import layout, zero_indices, _project


def view_key(row):
    return row['key'].rsplit('/', 1)[0]


def joint_input(rows, cfg):
    key = 'requested_q_rad' if cfg.get('requested_q') else 'raw_q_rad'
    try:
        q = np.asarray([r[key] for r in rows], float)
    except KeyError as exc:
        raise ValueError('requested joint input requires requested_q_rad on every observation') from exc
    if q.shape != (len(rows), 6) or not np.isfinite(q).all():
        raise ValueError('joint input must contain six finite radians per observation')
    return q


def predict(geometry, rows, p, delta=None):
    cfg = p['measurement']['config']
    q = joint_input(rows, cfg)
    if cfg['backlash']:
        q += np.asarray([r['motion_direction'] for r in rows]) * p['measurement']['backlash_rad']
    if delta is not None:
        q += delta
    cameras, links, mount = geometry.predict(q, p)
    for i, row in enumerate(rows):
        correction = p['measurement']['session_mount'].get(row.get('camera_session'))
        if correction is not None:
            cameras[i] = cameras[i] @ pose(correction)
    return cameras, links, mount


def board_pose(row, p):
    board = row['_data'][4]
    correction = p['measurement']['board_delta'].get(row['board'])
    return board if correction is None else board @ pose(correction)


def intrinsics(row, p):
    K0, D0 = row['_data'][2], row['_data'][3]
    v = (p.get('measurement') or {}).get('intrinsic_delta')
    if v is None:
        return K0, D0
    v = np.asarray(v, float)
    K = np.array(K0, float, copy=True)
    K[0, 0] *= 1.0 + v[0]
    K[1, 1] *= 1.0 + v[1]
    K[0, 2] += v[2]
    K[1, 2] += v[3]
    D0_arr = np.asarray(D0, float).ravel()
    D = np.zeros(max(5, D0_arr.size), float)
    D[:D0_arr.size] = D0_arr
    D[0], D[1], D[4] = v[4], v[5], v[6]
    return K, D


def errors(geometry, rows, p, delta=None):
    cameras, _, _ = predict(geometry, rows, p, delta)
    return [_project(np.linalg.inv(c) @ board_pose(r, p), r['_data'][0],
                     *intrinsics(r, p)) - r['_data'][1]
            for c, r in zip(cameras, rows)]


def latent_posterior_variance(cross, inverse, global_covariance, sigma):
    """Physical latent marginal variances from the block information inverse."""
    return np.maximum(np.diag(inverse + (inverse @ cross.T) @ global_covariance @ (cross @ inverse)), 0)*sigma**2


def fit(geometry, rows, marks, candidate, *, max_nfev=250, tag_corrections=None,
        _initial=None, _posterior=False):
    cfg = geometry.error_model
    if cfg.get('learn_joint_sigma') or cfg.get('learn_corner_sigma'):
        from .variance_learning import fit_learning
        return fit_learning(geometry, rows, marks, candidate, max_nfev=max_nfev,
                            tag_corrections=tag_corrections)
    if len(rows) < 3:
        raise ValueError('At least three training wrist observations required per fold')
    d, scales, sigmas = layout(candidate['model'], candidate.get('level', 'medium'))
    nbase = len(scales)
    extra = {}
    scales, sigmas = list(scales), list(sigmas)

    def add(name, size, scale, sigma):
        extra[name] = slice(len(scales), len(scales) + size)
        scales.extend(np.broadcast_to(scale, (size,)))
        sigmas.extend(np.broadcast_to(sigma, (size,)))

    boards = sorted({r['board'] for r in rows if r['board'] != 'A'}) if cfg['joint_board'] else []
    sessions = sorted({r['camera_session'] for r in rows}) if cfg['session_mount'] else []
    for b in boards:
        add('board:' + b, 6, .005, [cfg['board_rotation_sigma_rad']]*3 + [cfg['board_translation_sigma_m']]*3)
    if cfg['backlash']:
        add('backlash', 6, .001, cfg['backlash_sigma_rad'])
    for s in sessions:
        add('session:' + s, 6, .001, cfg['session_mount_sigma'])
    use_intr = bool(cfg.get('intrinsics', False))
    intr_center = np.zeros(7)
    if use_intr:
        D0 = np.asarray(rows[0]['_data'][3], float).ravel()
        intr_center = np.array([
            0., 0., 0., 0.,
            D0[0] if D0.size > 0 else 0.,
            D0[1] if D0.size > 1 else 0.,
            D0[4] if D0.size > 4 else 0.,
        ], float)
        add('intrinsics', 7, [.01, .01, 5., 5., .05, .05, .05], cfg['intrinsic_sigma'])
    scales, sigmas = np.asarray(scales), np.asarray(sigmas)
    ng = len(scales)
    keys = sorted({view_key(r) for r in rows})
    indices = np.array([keys.index(view_key(r)) for r in rows])
    sq = np.broadcast_to(np.asarray(cfg['sigma_q_rad'], float), (6,))
    has_latent = bool(np.any(sq))
    nl = 6*len(keys) if has_latent else 0
    q = joint_input(rows, cfg)
    p0 = dict(model=candidate['model'], level=candidate.get('level', 'medium'),
              x=np.zeros(nbase), gravity_center=np.zeros(3))
    _, ls, _ = geometry.predict(q, p0)
    center = np.mean(np.einsum('nji,j->ni', ls[:, -1, :3, :3], [0., 0., -1.]), axis=0)
    weights = cfg['corner_sigma_px'].get(geometry.side, {'A': .5, 'B': .5})
    noise = np.array([weights['A' if r['board'] == 'A' else 'B'] if cfg['corner_weights'] else .5 for r in rows])

    def parameters(y):
        x = y[:ng]*scales
        meas = dict(config=cfg, sigma_q_rad=cfg['sigma_q_rad'],
                    backlash_rad=x[extra['backlash']] if cfg['backlash'] else np.zeros(6),
                    board_delta={b: x[extra['board:'+b]] for b in boards},
                    session_mount={s: x[extra['session:'+s]] for s in sessions})
        if use_intr:
            meas['intrinsic_delta'] = intr_center + x[extra['intrinsics']]
        return dict(model=candidate['model'], level=candidate.get('level', 'medium'),
                    x=x[:nbase], gravity_center=center, measurement=meas)

    counts = Counter(r['case_group'] for r in marks)
    headscale = float(candidate.get('headscale_m', .003))

    def raw(y):
        p = parameters(y)
        delta = y[ng:].reshape(-1, 6)[indices]*sq if has_latent else None
        result = [e.ravel()/s for e, s in zip(errors(geometry, rows, p, delta), noise)]
        if marks:
            _, links, _ = geometry.predict([r['raw_q_rad'] for r in marks], p)
            for F, r in zip(links[:, -1], marks):
                T = F @ check_pose(r['T_local']) @ check_pose((tag_corrections or {}).get(r.get('instance'), np.eye(4)))
                A = check_pose(r['T_actual'])
                result.append(np.r_[(T[:3, 3]-A[:3, 3])/headscale,
                    Rotation.from_matrix(A[:3, :3].T @ T[:3, :3]).as_rotvec()/.1]/np.sqrt(counts[r['case_group']]))
        return np.concatenate(result)

    ndata = sum(2*len(r['_data'][0]) for r in rows) + 6*len(marks)

    def objective(y):
        return np.r_[raw(y), y[:ng]*scales/sigmas, y[ng:]]

    sparsity = lil_matrix((ndata + ng + nl, ng + nl), dtype=int)
    sparsity[:ndata, :ng] = 1
    start = 0
    for i, r in enumerate(rows):
        stop = start + 2*len(r['_data'][0])
        if nl:
            sparsity[start:stop, ng+6*indices[i]:ng+6*indices[i]+6] = 1
        start = stop
    sparsity[ndata:, :] = __import__('scipy.sparse', fromlist=['eye']).eye(ng+nl, format='csr')

    # Same optical robust scale as the measured diagnostic. Gaussian priors
    # remain quadratic, including the per-exposure joint prior.
    def loss(z):
        v = np.array([2*(np.sqrt(1+z)-1), 1/np.sqrt(1+z), -.5/(1+z)**1.5])
        v[0, ndata:] = z[ndata:]; v[1, ndata:] = 1; v[2, ndata:] = 0
        return v

    initial = np.zeros(ng+nl)
    if _initial is not None:
        initial[:nbase] = np.asarray(_initial['x'])/scales[:nbase]
        previous = _initial['measurement']
        for key, part in extra.items():
            value = (previous['backlash_rad'] if key == 'backlash' else
                     np.asarray(previous['intrinsic_delta'], float) - intr_center if key == 'intrinsics' else
                     previous['board_delta'][key[6:]] if key.startswith('board:') else
                     previous['session_mount'][key[8:]])
            initial[part] = np.asarray(value)/scales[part]
        if nl:
            latent = previous.get('training_latent_delta_rad', {})
            initial[ng:] = np.asarray([np.divide(latent.get(k, np.zeros(6)), sq,
                                      out=np.zeros(6), where=sq > 0) for k in keys]).ravel()
    sol = least_squares(objective, initial, jac_sparsity=sparsity.tocsr() if nl else None,
                        loss=loss, f_scale=3., x_scale='jac', max_nfev=max_nfev,
                        **({'tr_options': {'atol': 1e-10, 'btol': 1e-10, 'maxiter': 1000}} if nl else {}))
    p = parameters(sol.x)
    from scipy.sparse import csr_matrix
    J = csr_matrix(sol.jac)
    # Schur-complement marginal information: eliminate each view's six
    # latent joints without building a dense (6*views)^2 inverse.
    Jg = J[:, :ng]
    info = (Jg.T @ Jg).toarray()
    blocks = []
    if nl:
        for i in range(len(keys)):
            Jl = J[:, ng+6*i:ng+6*i+6]
            cross = (Jg.T @ Jl).toarray()
            inverse = np.linalg.pinv((Jl.T @ Jl).toarray(), **({'hermitian': True} if _posterior else {}))
            info -= cross @ inverse @ cross.T
            if _posterior:
                blocks.append((cross, inverse))
    cov_normalized = np.linalg.pinv(info, hermitian=True)
    cov = cov_normalized * scales[:, None]*scales[None, :]
    m = p['measurement']
    m.update(extra_layout={k: [v.start, v.stop] for k, v in extra.items()},
             global_covariance=cov, covariance_scope='local robust MAP Laplace; fixed K/D and A; not absolute accuracy',
             training_latent_delta_rad={k: sol.x[ng+6*i:ng+6*i+6]*sq for i, k in enumerate(keys)} if has_latent else {},
             corner_sigma_px_used=weights, corner_sigma_source='configured; no holdout variance estimation')
    if _posterior and nl:
        # Full block inverse, including uncertainty in the global MAP parameters.
        # A conditional inverse alone would underestimate the EM second moment.
        m['training_latent_posterior_variance_rad2'] = {
            k: latent_posterior_variance(cross, inv, cov_normalized, sq)
            for k, (cross, inv) in zip(keys, blocks)}
    if _posterior or isinstance(cfg['sigma_q_rad'], (list, tuple)):
        m['sigma_e_mrad'] = sq*1000
    _, _, mount = geometry.predict(q[:1], p)
    zero = np.zeros(6)
    if 'zero' in d:
        zero[zero_indices(p['model'])] = p['x'][d['zero']]
    p.update(layout={k: [v.start, v.stop] for k, v in d.items()}, sigma=sigmas[:nbase], headscale_m=headscale,
             optimizer=dict(success=bool(sol.success), message=str(sol.message), nfev=int(sol.nfev),
                            cost=float(sol.cost), optimality=float(sol.optimality), status=int(sol.status),
                            priors_in_rank=False, nullspace_fixed=False,
                            data_rank=None, rank_reason='MAP with explicit physical nuisance priors; no prior-supported identifiability claim'),
             training_wrist_keys=[r['key'] for r in rows], training_marker_keys=[r['key'] for r in marks],
             T_world_base=pose(p['x'][d['base']]) @ geometry.base if 'base' in d else geometry.base,
             T_link_camera=mount, joint_zero_delta_rad=zero)
    return json_value(p)


def uncertainty(geometry, rows, p):
    """Prior-predictive joint + corner noise, with global MAP uncertainty.

    No joint correction is inferred from validation images. This conditional
    covariance applies to the fitted sessions and board segments only.
    """
    from copy import deepcopy
    m = p['measurement']; cfg = m['config']
    cov = np.asarray(m['global_covariance'])
    nbase = len(p['x']); n = len(cov)
    original = errors(geometry, rows, p)
    variances = [np.zeros(e.shape) for e in original]
    derivatives = []
    for j in range(n):
        pp = deepcopy(p); h = 1e-6
        if j < nbase:
            pp['x'][j] += h
        else:
            for key, (a, b) in m['extra_layout'].items():
                if a <= j < b:
                    if key == 'backlash': pp['measurement']['backlash_rad'][j-a] += h
                    elif key == 'intrinsics': pp['measurement']['intrinsic_delta'][j-a] += h
                    elif key.startswith('board:'): pp['measurement']['board_delta'][key[6:]][j-a] += h
                    else: pp['measurement']['session_mount'][key[8:]][j-a] += h
                    break
        derivatives.append([(e-e0)/h for e, e0 in zip(errors(geometry, rows, pp), original)])
    for i in range(len(rows)):
        jac = np.stack([v[i] for v in derivatives], axis=-1)
        variances[i] += np.einsum('...i,ij,...j->...', jac, cov, jac)
    sq = np.broadcast_to(np.asarray(m.get('sigma_q_rad', cfg['sigma_q_rad']), float), (6,))
    if np.any(sq):
        for j in range(6):
            delta = np.zeros((len(rows), 6)); delta[:, j] = 1e-6
            for i, e in enumerate(errors(geometry, rows, p, delta)):
                variances[i] += ((e-original[i])/1e-6*sq[j])**2
    noise = m.get('corner_sigma_px_used', cfg['corner_sigma_px'].get(geometry.side, {'A': .5, 'B': .5}))
    return [dict(key=r['key'], radial_rms_std_px=float(np.sqrt(np.maximum(v, 0).sum(1).mean() +
                 2*(noise['A' if r['board'] == 'A' else 'B'] if cfg['corner_weights'] else .5)**2)),
                 scope='local MAP global covariance + joint prior + corner noise; conditional on known session/board')
            for r, v in zip(rows, variances)]
