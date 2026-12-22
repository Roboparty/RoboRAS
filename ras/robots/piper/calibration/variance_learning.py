"""Training-only diagonal joint empirical Bayes and pixel variance components."""
from copy import copy, deepcopy
import numpy as np
from ras.align.robot.solve._numeric import json_value


def posterior_second_moment(means, variances):
    """EM M-step for one independent six-joint latent per exposure."""
    means, variances = np.asarray(means, float), np.asarray(variances, float)
    if means.ndim != 2 or means.shape[1] != 6 or means.shape != variances.shape or not len(means):
        raise ValueError('joint EM requires matching nonempty exposure-by-six moments')
    if not np.isfinite(means).all() or not np.isfinite(variances).all() or np.any(variances < 0):
        raise ValueError('joint EM moments must be finite with nonnegative posterior variances')
    return np.maximum(np.mean(means**2 + variances, axis=0), 1e-16)


def corner_variance_components(rows, residuals):
    """Pool raw-coordinate RSS and sum(2*K-6) independently by board class."""
    totals = {}
    for row, residual in zip(rows, residuals):
        residual = np.asarray(residual, float)
        dof = residual.size - 6
        if residual.ndim != 2 or residual.shape[1] != 2 or dof <= 0 or not np.isfinite(residual).all():
            raise ValueError('pixel variance components require more than three finite corners per board view')
        board = 'A' if row['board'] == 'A' else 'B'
        item = totals.setdefault(board, dict(rss_px2=0., dof=0, views=0, corners=0))
        item['rss_px2'] += float(np.sum(residual**2))
        item['dof'] += dof
        item['views'] += 1
        item['corners'] += len(residual)
    for item in totals.values():
        item['sigma_px'] = float(np.sqrt(max(item['rss_px2']/item['dof'], 1e-12)))
    return totals


def fit_learning(geometry, rows, marks, candidate, **kwargs):
    from .measurement import fit, errors, view_key
    original = deepcopy(geometry.error_model)
    cfg = deepcopy(original)
    cfg.update(learn_joint_sigma=False, learn_corner_sigma=False)
    learn_joint = original['learn_joint_sigma']
    if learn_joint:
        # Strictly positive optimizer initialization, not a fixed learned prior.
        cfg['sigma_q_rad'] = [original['em_initial_sigma_rad']]*6
    if original['learn_corner_sigma']:
        cfg['corner_weights'] = True
    g = copy(geometry)
    g.error_model = cfg
    previous = None
    trace = []
    components = None
    iterations = original['em_iterations'] if learn_joint else 1
    for iteration in range(iterations):
        p = fit(g, rows, marks, candidate, _initial=previous, _posterior=learn_joint, **kwargs)
        m = p['measurement']
        step = dict(iteration=iteration+1, optimizer=p['optimizer'], sigma_q_rad=deepcopy(cfg['sigma_q_rad']))
        if original['learn_corner_sigma'] and iteration == 0:
            latent = m['training_latent_delta_rad']
            delta = np.asarray([latent[view_key(r)] for r in rows]) if latent else None
            components = corner_variance_components(rows, errors(g, rows, p, delta))
            weights = dict(cfg['corner_sigma_px'].get(g.side, {'A': .5, 'B': .5}))
            weights.update({b: entry['sigma_px'] for b, entry in components.items()})
            cfg['corner_sigma_px'][g.side] = weights
            step['corner_variance_components'] = components
        if learn_joint:
            keys = sorted(m['training_latent_delta_rad'])
            means = np.asarray([m['training_latent_delta_rad'][k] for k in keys])
            variances = np.asarray([m['training_latent_posterior_variance_rad2'][k] for k in keys])
            variance = posterior_second_moment(means, variances)
            step.update(mean_delta_squared_rad2=np.mean(means**2, axis=0),
                        mean_posterior_variance_rad2=np.mean(variances, axis=0),
                        updated_sigma_e_mrad=np.sqrt(variance)*1000, exposures=len(keys))
            cfg['sigma_q_rad'] = np.sqrt(variance).tolist()
        trace.append(step)
        previous = p
    # Refit once using the last M-step hyperparameters; do not export a stale E-step.
    p = fit(g, rows, marks, candidate, _initial=previous, _posterior=learn_joint, **kwargs)
    m = p['measurement']
    m.update(config=deepcopy(cfg), configured_error_model=original,
             learning=dict(method='type-II ML via nonlinear robust MAP Laplace EM',
                 scope='this arm and training fold only; exposure-shared diagonal joint covariance',
                 em_iterations=iterations if learn_joint else 0, trace=trace,
                 corner_updates=int(original['learn_corner_sigma']),
                 corner_variance_components=components),
             sigma_e_mrad=np.broadcast_to(np.asarray(cfg['sigma_q_rad']), (6,))*1000,
             sigma_e_covariance_rad2=np.diag(np.broadcast_to(np.asarray(cfg['sigma_q_rad']), (6,))**2))
    if original['learn_corner_sigma']:
        m['corner_sigma_source'] = 'training variance components: pooled RSS / sum(2*K-6); one update'
    p['optimizer']['success'] = p['optimizer']['success'] and all(s['optimizer']['success'] for s in trace)
    return json_value(p)
