"""从 YAML 读取机器人规格；未知现场量使用 null，固件限制只读获取。"""
from ras.core.compat import schema_id as _schema_id
from dataclasses import dataclass, field
from importlib.resources import files
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import yaml


@dataclass(frozen=True)
class JointSpec:
    name: str
    lower_rad: float | None
    upper_rad: float | None
    max_velocity_rad_s: float | None
    max_acceleration_rad_s2: float | None
    limit_source: str


@dataclass(frozen=True)
class ArmSpec:
    joints: tuple[JointSpec, ...]
    kinematics: dict
    home_rad: tuple[float, ...] | None
    gripper: dict


@dataclass(frozen=True)
class CameraSpec:
    role: str
    parent: str | None
    driver: str | None
    config: dict


@dataclass(frozen=True)
class MobileBaseSpec:
    odometry: dict
    wheel_radius_m: float | None
    track_width_m: float | None
    T_base_arm: dict


@dataclass(frozen=True)
class RobotSpec:
    name: str
    model: str
    implementation: str
    arms: dict[str, ArmSpec]
    cameras: dict[str, CameraSpec]
    mobile_base: MobileBaseSpec | None
    control_modes: tuple[str, ...]
    sdk: dict
    source: Path | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data, source=None):
        if _schema_id(data.get('schema')) != 'ras/robot-spec/1':
            raise ValueError('需要 ras/robot-spec/1')
        if data.get('units') != {'length': 'm', 'angle': 'rad', 'time': 's'}:
            raise ValueError('RobotSpec 单位必须是 m/rad/s')
        if data.get('implementation') not in ('implemented', 'template'):
            raise ValueError('implementation 必须为 implemented/template')
        def finite(value, name, positive=False):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) or (positive and value <= 0)):
                raise ValueError('无效规格值：' + name)
        arms, names = {}, set()
        for arm, entry in data['arms'].items():
            joints = []
            for row in entry['joints']:
                joint = JointSpec(**row)
                if not joint.name or joint.name in names:
                    raise ValueError('关节名必须非空且整机唯一')
                names.add(joint.name)
                for key in ('lower_rad', 'upper_rad', 'max_velocity_rad_s', 'max_acceleration_rad_s2'):
                    finite(getattr(joint, key), key, positive=key.startswith('max_'))
                if joint.lower_rad is not None and joint.upper_rad is not None and joint.lower_rad >= joint.upper_rad:
                    raise ValueError('关节上下限次序错误')
                if joint.limit_source not in ('firmware_readonly', 'manufacturer', 'measurement_required'):
                    raise ValueError('未知限位来源')
                joints.append(joint)
            if not joints and data['implementation'] != 'template':
                raise ValueError('已实现规格需要关节名')
            kin = dict(entry['kinematics'])
            if kin.get('type') not in ('dh', 'urdf'):
                raise ValueError('运动链必须为 dh/urdf')
            if kin['type'] == 'dh':
                if kin.get('convention') not in ('standard', 'modified'):
                    raise ValueError('DH 必须显式指定 standard/modified')
                for key in ('a_m', 'd_m', 'alpha_rad', 'theta_rad'):
                    values = kin[key]
                    if len(values) != len(joints):
                        raise ValueError('DH 数组长度须与关节数一致')
                    for v in values:
                        finite(v, key)
                        if v is None:
                            raise ValueError('DH 数组不能含 null')
            home = entry.get('home_rad')
            if home is not None:
                if len(home) != len(joints):
                    raise ValueError('home_rad 长度须与关节数一致')
                for v, j in zip(home, joints):
                    finite(v, 'home_rad')
                    if v is None or (j.lower_rad is not None and v < j.lower_rad) or (j.upper_rad is not None and v > j.upper_rad):
                        raise ValueError('home_rad 超出规格限位')
            arms[arm] = ArmSpec(tuple(joints), kin, tuple(home) if home is not None else None, dict(entry['gripper']))
        if not arms:
            raise ValueError('RobotSpec 需要至少一个臂')
        cameras = {}
        for name, cam in data.get('cameras', {}).items():
            if cam['role'] not in ('head', 'wrist', 'base', 'external'):
                raise ValueError('未知相机角色')
            cameras[name] = CameraSpec(cam['role'], cam.get('parent'), cam.get('driver'), dict(cam))
        mobile = data.get('mobile_base')
        if mobile is not None:
            mobile = MobileBaseSpec(**mobile)
            finite(mobile.wheel_radius_m, 'wheel_radius_m', True)
            finite(mobile.track_width_m, 'track_width_m', True)
            if set(mobile.T_base_arm) != set(arms):
                raise ValueError('每臂需要底盘到臂外参槽位')
            from ras.align.robot.solve._numeric import check_pose
            for T in mobile.T_base_arm.values():
                if T is not None:
                    check_pose(T)
        modes = tuple(data['control_modes'])
        if not modes or len(set(modes)) != len(modes):
            raise ValueError('控制模式必须非空且唯一')
        return cls(data['name'], data['model'], data['implementation'], arms, cameras, mobile,
                   modes, dict(data['sdk']), Path(source) if source else None)

    @classmethod
    def from_yaml(cls, path):
        path = Path(path).resolve()
        return cls.from_dict(yaml.safe_load(path.read_text(encoding='utf-8')), path)

    def wrist_assembly(self, camera):
        from ras.robots.wrist_geometry import WristAssembly
        cfg = self.cameras[camera]
        if cfg.role != 'wrist':
            raise ValueError('需要 wrist 相机角色')
        try:
            return WristAssembly(cfg.config.get('wrist_geometry'), self.source)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(camera + '：请提供相机外壳、连接件网格 STL/OBJ/GLB、单位和安装位姿；' + str(exc)) from exc

    def validate_inputs(self, *, require_intrinsics=False):
        from ras.align.robot.cameras import color_camera
        from ras.align.robot.io import read, sha256
        geometry, intrinsics, warnings = {}, {}, []
        for name, camera in self.cameras.items():
            if camera.role == 'wrist':
                geometry[name] = self.wrist_assembly(name).provenance()
            file = camera.config.get('intrinsics_file')
            if file:
                path = Path(file)
                if not path.is_absolute():
                    if self.source is None:
                        raise ValueError('相对内参文件需要规格文件位置')
                    path = self.source.parent / path
                cfg = color_camera(read(path), serial=camera.config.get('serial'),
                                   resolution=camera.config.get('resolution'))
                intrinsics[name] = dict(**cfg['intrinsics_source'], file=str(path.resolve()), sha256=sha256(path))
            else:
                intrinsics[name] = dict(source='missing', action='连接相机运行 camera-intrinsics；将 JSON 路径填入 intrinsics_file')
                warnings.append(name + '：未提供真机内参文件；采集时必须读取相机原生内参')
                if require_intrinsics:
                    raise ValueError(warnings[-1])
        return dict(accepted=True, robot=self.name, wrist_geometry=geometry, intrinsics=intrinsics,
                    calibration_ready=not warnings, warnings=warnings, hardware_executed=False)

    def chain(self, arm):
        """构造现有通用 SerialChain；不加载 SDK。URDF 支持固定/转动关节。"""
        from ras.align.robot.solve.kinematics import SerialChain
        from scipy.spatial.transform import Rotation
        a = self.arms[arm]
        kin = a.kinematics
        if kin['type'] == 'dh':
            if kin['convention'] == 'standard':
                return SerialChain.from_dh(kin['a_m'], kin['d_m'], kin['alpha_rad'], kin['theta_rad'])
            origins = []
            for x, z, alpha, theta in zip(kin['a_m'], kin['d_m'], kin['alpha_rad'], kin['theta_rad']):
                T = np.eye(4)
                T[:3, :3] = Rotation.from_euler('x', alpha).as_matrix()
                T[0, 3] = x
                R = np.eye(4)
                R[:3, :3] = Rotation.from_euler('z', theta).as_matrix()
                R[2, 3] = z
                origins.append(T @ R)
            return SerialChain(origins, [[0., 0., 1.]] * len(origins))
        if not kin.get('path'):
            raise NotImplementedError(self.name + ' 需要提供现场 URDF 和 base_link/tip_link')
        path = Path(kin['path'])
        if not path.is_absolute():
            if self.source is None:
                raise ValueError('相对 URDF 路径需要规格文件位置')
            path = self.source.parent / path
        tree = ET.parse(path).getroot()
        children = {j.find('child').attrib['link']: j for j in tree.findall('joint')}
        segments, link = [], kin['tip_link']
        visited = set()
        while link != kin['base_link']:
            if link in visited or link not in children:
                raise ValueError('URDF base_link 到 tip_link 不连通')
            visited.add(link)
            joint = children[link]
            segments.append(joint)
            link = joint.find('parent').attrib['link']
        origins, axes, names, pending = [], [], [], np.eye(4)
        for joint in reversed(segments):
            origin = joint.find('origin')
            T = np.eye(4)
            if origin is not None:
                T[:3, 3] = [float(v) for v in origin.get('xyz', '0 0 0').split()]
                T[:3, :3] = Rotation.from_euler('xyz', [float(v) for v in origin.get('rpy', '0 0 0').split()]).as_matrix()
            pending = pending @ T
            if joint.get('type') == 'fixed':
                continue
            if joint.get('type') not in ('revolute', 'continuous'):
                raise ValueError('SerialChain 需要转动关节；移动关节需独立链实现')
            axis = joint.find('axis')
            axes.append([float(v) for v in (axis.get('xyz') if axis is not None else '1 0 0').split()])
            origins.append(pending)
            names.append(joint.get('name'))
            pending = np.eye(4)
        if names != [j.name for j in a.joints]:
            raise ValueError('URDF 关节顺序与 RobotSpec 不一致')
        tips = np.tile(np.eye(4), (len(origins), 1, 1))
        tips[-1] = pending
        return SerialChain(origins, axes, tips)


def load_spec(name=None):
    if name is None:
        from .registry import DEFAULT_ROBOT
        name = DEFAULT_ROBOT
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in name):
        raise ValueError('无效机器人规格名')
    resource = files('ras.robots').joinpath('configs', name + '.yaml')
    if not resource.is_file():
        raise ValueError('未知机器人规格：' + name)
    return RobotSpec.from_dict(yaml.safe_load(resource.read_text(encoding='utf-8')), source=str(resource))
