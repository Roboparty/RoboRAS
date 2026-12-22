"""Exclude the R6 head camera's decorative shell from sensor rendering."""
from pxr import UsdGeom

HEAD_CAMERA = '/World/Visual/cam_high/cam_high'
HEAD_CAMERA_VISUAL_ROOTS = tuple('/World/Visual/' + name for name in (
    'cam_high_optical_glass_nominal',
    'cam_high_D435_official_body',
    'cam_high_lens_0',
    'cam_high_lens_1',
    'cam_high_lens_2',
    'cam_high_lens_3',
))


def hide_head_camera_visuals(stage):
    """Author visibility only in the caller's current USD edit target.

    The nominal glass is opaque and intersects calibrated head-camera rays.
    Hide its decorative assembly, leaving sensor calibration and physics intact.
    USD visibility applies to all render products using this stage.
    """
    if not UsdGeom.Camera.Get(stage, HEAD_CAMERA):
        raise RuntimeError(f'Missing R6 head camera: {HEAD_CAMERA}')
    visuals = []
    for path in HEAD_CAMERA_VISUAL_ROOTS:
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsActive() or not UsdGeom.Imageable(prim):
            raise RuntimeError(f'Missing R6 head camera visual: {path}')
        visuals.append(UsdGeom.Imageable(prim))
    for visual in visuals:
        visual.MakeInvisible()
        if visual.ComputeVisibility() != UsdGeom.Tokens.invisible:
            raise RuntimeError(f'Head camera visual remains visible: {visual.GetPath()}')
    return {
        'schema': 'ras-r6-head-camera-visibility/1',
        'camera': HEAD_CAMERA,
        'hidden_visual_roots': list(HEAD_CAMERA_VISUAL_ROOTS),
        'visibility_scope': 'all_render_products',
        'reason': 'exclude_nominal_camera_shell_from_calibrated_sensor_rays',
    }
