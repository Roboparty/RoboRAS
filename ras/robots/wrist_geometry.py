"""Explicit wrist assembly geometry shared by solving, rendering and export."""
from importlib.resources import files
from pathlib import Path
import hashlib

import numpy as np

from ras.align.robot.geometry import apply, transform


PARTS = ('housing', 'connector')


def resolve_asset(name, source=None):
    if not isinstance(name, str) or not name:
        raise ValueError('请提供腕部相机外壳和连接件网格（STL/OBJ/GLB）')
    if name.startswith('package://'):
        relative = Path(name[len('package://'):])
        if relative.is_absolute() or '..' in relative.parts or ':' in str(relative):
            raise ValueError('不安全的包资源路径')
        from ras.paths import asset
        path = asset('ras/robots/' + relative.as_posix())
    else:
        path = Path(name)
        if not path.is_absolute():
            if source is None:
                raise ValueError('相对网格路径需要 RobotSpec 文件位置')
            path = Path(source).parent / path
    if path.suffix.lower() not in ('.stl', '.obj', '.glb') or not path.is_file():
        raise ValueError('请提供存在的 STL/OBJ/GLB 网格：' + str(path) +
                         '; fetch the original asset or run git lfs pull --include="' + str(path) + '"')
    return path.resolve()


def load_mesh(path, units):
    """Load all GLB nodes including their transforms, without remeshing."""
    path = Path(path)
    with path.open('rb') as stream:
        if stream.read(128).startswith(b'version https://git-lfs.github.com/'):
            raise ValueError('Git LFS mesh pointer: ' + str(path) +
                             '; run git lfs pull --include="' + str(path) + '"')
    import trimesh
    if units not in ('m', 'mm'):
        raise ValueError('网格单位须显式声明为 m 或 mm')
    mesh = trimesh.load(str(path), force='scene', process=False)
    # to_geometry applies the scene graph transforms and concatenates all nodes.
    mesh = mesh.to_geometry()
    vertices = np.asarray(mesh.vertices, float) * (1. if units == 'm' else .001)
    faces = np.asarray(mesh.faces, int)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
            or not len(faces) or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError('网格需要有限顶点和非空三角面：' + str(path))
    return vertices, faces


class WristAssembly:
    """T_parent_mesh maps mesh-local metres to terminal flange; no CAD fallback."""
    def __init__(self, config, source=None):
        if not config:
            raise ValueError('腕部相机缺 wrist_geometry：请提供 housing、connector 网格、单位、'
                             'T_parent_mesh 和 T_housing_camera_cv')
        self.config, self.parts = config, {}
        self.T_housing_camera_cv = transform(config['T_housing_camera_cv'])
        for name in PARTS:
            cfg = config.get(name)
            if not cfg:
                raise ValueError('请提供 wrist_geometry.' + name + ' 网格、单位和名义安装位姿')
            path = resolve_asset(cfg.get('mesh'), source)
            vertices, faces = load_mesh(path, cfg.get('units'))
            collision_path = resolve_asset(cfg.get('collision_mesh') or cfg['mesh'], source)
            collision_vertices, collision_faces = load_mesh(collision_path, cfg['units'])
            self.parts[name] = dict(collision_path=collision_path, collision_vertices=collision_vertices,
                                   collision_faces=collision_faces, collision_sha256=hashlib.sha256(collision_path.read_bytes()).hexdigest(), path=path, units=cfg['units'], vertices=vertices, faces=faces,
                                   T_parent_mesh=transform(cfg['T_parent_mesh']),
                                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        self.nominal_camera = self.parts['housing']['T_parent_mesh'] @ self.T_housing_camera_cv

    def attachments(self):
        return [dict(name=name, T_link_attachment=p['T_parent_mesh'].tolist(),
                     mesh=str(p['path']), mesh_units=p['units'], mesh_sha256=p['sha256'],
                     collision_mesh=str(p['collision_path']), collision_sha256=p['collision_sha256'],
                     collision=True) for name, p in self.parts.items()]

    def transformed(self, T_parent_camera_cv, *, T_world_parent=None, part=None, collision=False):
        """One carrier delta for optical centre, housing, connector and collision."""
        delta = transform(T_parent_camera_cv) @ np.linalg.inv(self.nominal_camera)
        world = np.eye(4) if T_world_parent is None else transform(T_world_parent)
        return {name: (apply(world @ delta @ p['T_parent_mesh'], p['collision_vertices'] if collision else p['vertices']), p['collision_faces'] if collision else p['faces'])
                for name, p in self.parts.items() if part is None or name == part}

    def provenance(self):
        return {name: dict(mesh=str(p['path']), sha256=p['sha256'], units=p['units'],
                          collision_mesh=str(p['collision_path']), collision_sha256=p['collision_sha256'],
                          T_parent_mesh=p['T_parent_mesh'].tolist()) for name, p in self.parts.items()}


def render_mask(assembly, T_parent_camera_cv, T_world_parent, T_world_view, K, resolution,
                *, D=None, part='connector'):
    """Offline silhouette of the input mesh; triangles crossing the near plane are clipped.

    This is a geometric silhouette without external scene occlusion. Use an external
    depth-tested renderer when the observed support includes other occluding objects.
    """
    import cv2
    from ras.align.robot.solve.camera import project_points
    width, height = resolution
    mask = np.zeros((height, width), np.uint8)
    view = np.linalg.inv(transform(T_world_view))
    for vertices, faces in assembly.transformed(T_parent_camera_cv,
                                                T_world_parent=T_world_parent, part=part).values():
        camera_vertices = apply(view, vertices)
        for tri in camera_vertices[faces]:
            polygon = list(tri)
            clipped = []
            for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                inside_a, inside_b = a[2] >= 1e-6, b[2] >= 1e-6
                if inside_a:
                    clipped.append(a)
                if inside_a != inside_b:
                    clipped.append(a + (b-a)*((1e-6-a[2])/(b[2]-a[2])))
            if len(clipped) < 3:
                continue
            pixels = project_points(np.eye(4), np.asarray(clipped), K, D)
            pixels = np.clip(np.rint(pixels), -1000000, 1000000).astype(np.int32)
            cv2.fillConvexPoly(mask, pixels, 255)
    return mask

def mesh_observation(spec, config, base_dir):
    """Compare an observed binary mask with a projection of the same RobotSpec mesh."""
    import cv2
    from ras.align.robot.io import sha256
    assembly = spec.wrist_assembly(config['camera_name'])
    expected = config.get('mesh_sha256')
    actual = {name: part['sha256'] for name, part in assembly.parts.items()}
    if expected is not None and expected != actual:
        raise ValueError('轮廓证据的输入网格 sha256 不符')
    observed_path = (Path(base_dir) / config['observed']['file']).resolve()
    if not observed_path.is_relative_to(Path(base_dir).resolve()):
        raise ValueError('轮廓掩码须位于证据目录内')
    if sha256(observed_path) != config['observed']['sha256']:
        raise ValueError('轮廓掩码 sha256 不符')
    observed = cv2.imread(str(observed_path), cv2.IMREAD_GRAYSCALE)
    if observed is None or not set(np.unique(observed)).issubset({0, 1, 255}):
        raise ValueError('需要可读二值轮廓掩码')
    rendered = render_mask(assembly, config['T_parent_camera_cv'], config['T_world_parent'],
        config['T_world_view'], config['K'], config['resolution'], D=config.get('D'),
        part=config.get('part', 'connector'))
    if observed.shape != rendered.shape:
        raise ValueError('轮廓掩码与相机分辨率不符')
    a, b = observed > 0, rendered > 0
    union = np.count_nonzero(a | b)
    iou = float(np.count_nonzero(a & b)/union) if union and np.any(a) else None
    return dict(iou=iou, mesh_sha256=actual, occlusion='geometric silhouette only; no external occluders'), rendered
