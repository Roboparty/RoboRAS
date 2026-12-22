"""Explicit pinhole resolution conversion without editing source observations."""
from copy import deepcopy
import numpy as np


def resize_intrinsics(intrinsics, source_resolution, target_resolution):
    source = np.asarray(source_resolution, dtype=float)
    target = np.asarray(target_resolution, dtype=float)
    if source.shape != (2,) or target.shape != (2,) or not np.isfinite([source,target]).all() or (source <= 0).any() or (target <= 0).any():
        raise ValueError('Positive finite [width,height] resolutions required')
    if not np.equal(source, np.floor(source)).all() or not np.equal(target, np.floor(target)).all():
        raise ValueError('Integer pixel dimensions required')
    if not np.isclose(source[0]/source[1], target[0]/target[1], rtol=0, atol=1e-12):
        raise ValueError('Aspect ratio mismatch: explicit crop calibration required')
    K = np.asarray(intrinsics['K'], dtype=float)
    if K.shape != (3,3) or not np.isfinite(K).all() or not np.allclose(K[2], [0,0,1]):
        raise ValueError('Finite pinhole K required')
    result = deepcopy(intrinsics)
    result['K'] = (np.diag([target[0]/source[0],target[1]/source[1],1.]) @ K).tolist()
    result['resolution'] = list(map(int,target))
    result['resolution_conversion'] = {'source':list(map(int,source)), 'target':list(map(int,target)),
        'source_K':K.tolist(), 'target_K':result['K'],
        'method':'pixel-origin scaling; no crop', 'distortion_unchanged':True}
    return result


def runtime_camera(camera, target=(1280, 720)):
    """Change pixel coordinates and re-express PnP without touching originals."""
    result = resize_intrinsics(camera, camera['resolution'], target)
    conversion = result['resolution_conversion']
    observation = camera.get('pnp_observations')
    if observation:
        from .solve.camera import solve_head_pnp
        pixels = np.asarray(observation['image_points_px'], float)
        observation_resolution = observation.get('resolution',
            camera.get('resolution_conversion',{}).get('source',camera['resolution']))
        result['pnp_observations']['resolution'] = list(observation_resolution)
        scale = np.array(target)/np.array(observation_resolution)
        transformed = pixels*scale
        pnp = solve_head_pnp(observation['points_world_m'], transformed, result['K'],
                             camera.get('distortion', camera.get('D'))).to_dict()
        if not pnp['success']: raise ValueError('Runtime PnP re-expression failed')
        result['T_parent_camera_cv'] = pnp['T_world_camera']
        conversion['pnp'] = pnp
        conversion['runtime_image_points_px'] = transformed.tolist()
        conversion['pnp_method'] = 'refit same physical correspondences in target pixel coordinates'
    else:
        conversion['pnp_method'] = 'analytic re-expression: S K [R|t], same extrinsic and Brown coefficients'
    return result
