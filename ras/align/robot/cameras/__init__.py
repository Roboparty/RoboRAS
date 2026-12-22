"""Extensible read-only factory intrinsic readers; no streaming or parameter writes."""
from ras.core.compat import schema_id as _schema_id
from datetime import datetime, timezone
from typing import Protocol

import numpy as np

from ..geometry import transform


class IntrinsicsDriver(Protocol):
    def read(self, serial: str, color: tuple, depth: tuple, fps: int) -> dict: ...


class RealSenseIntrinsics:
    def __init__(self, sdk=None):
        if sdk is None:
            import pyrealsense2 as sdk
        self.rs = sdk

    def read(self, serial, color=(640, 480), depth=(848, 480), fps=30):
        """Query native video profiles; never open/start a sensor or a pipeline."""
        rs = self.rs
        context = rs.context()
        devices = [d for d in context.query_devices()
                   if d.get_info(rs.camera_info.serial_number) == serial]
        if len(devices) != 1:
            raise ValueError('找不到唯一相机序列号：' + serial)
        device = devices[0]
        profiles = [p.as_video_stream_profile() for s in device.query_sensors()
                    for p in s.get_stream_profiles() if p.is_video_stream_profile()]
        def choose(kind, resolution, format_):
            matches = [p for p in profiles if p.stream_type() == kind and p.format() == format_
                       and (p.width(), p.height()) == tuple(resolution) and p.fps() == fps]
            if len(matches) != 1:
                raise ValueError(f'相机 {serial} 不支持唯一原生流：{kind} {resolution} {fps}fps')
            return matches[0]
        color_profile = choose(rs.stream.color, color, rs.format.bgr8)
        depth_profile = choose(rs.stream.depth, depth, rs.format.z16)
        return from_profiles(rs, device, color_profile, depth_profile)


def from_profiles(rs, device, color_profile, depth_profile):
    def pack(profile):
        i = profile.get_intrinsics()
        return dict(fx=i.fx, fy=i.fy, cx=i.ppx, cy=i.ppy,
                    K=[[i.fx, 0., i.ppx], [0., i.fy, i.ppy], [0., 0., 1.]],
                    D=list(i.coeffs), distortion_model=str(i.model).split('.')[-1],
                    resolution=[i.width, i.height], fps=profile.fps(), format=str(profile.format()))
    extrinsics = depth_profile.get_extrinsics_to(color_profile)
    T = np.eye(4)
    # librealsense rs2_extrinsics.rotation is column-major.
    T[:3, :3] = np.asarray(extrinsics.rotation).reshape(3, 3, order='F')
    T[:3, 3] = extrinsics.translation
    return validate_intrinsics(dict(schema='ras/camera-intrinsics/1',
        source='factory_readonly', driver='realsense', serial=device.get_info(rs.camera_info.serial_number),
        firmware_version=device.get_info(rs.camera_info.firmware_version),
        device_name=device.get_info(rs.camera_info.name),
        read_at=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        streams=dict(color=pack(color_profile), depth=pack(depth_profile)),
        T_color_depth=transform(T).tolist(), parameter_writes=0, streaming_started=False))


DRIVERS = {'realsense': RealSenseIntrinsics}


def read_intrinsics(serial, *, driver='realsense', color=(640, 480), depth=(848, 480), fps=30):
    if not serial or fps <= 0 or any(v <= 0 for v in (*color, *depth)):
        raise ValueError('请提供序列号、正分辨率和帧率')
    if driver not in DRIVERS:
        raise ValueError('未知内参驱动：' + driver)
    return DRIVERS[driver]().read(serial, color, depth, fps)


def validate_intrinsics(data):
    if _schema_id(data.get('schema')) != 'ras/camera-intrinsics/1':
        raise ValueError('需要 camera-intrinsics/1 JSON；先运行 camera-intrinsics 或提供同格式文件')
    for field in ('source', 'driver', 'serial', 'firmware_version', 'read_at'):
        if not isinstance(data.get(field), str) or not data[field]:
            raise ValueError('内参缺来源字段：' + field)
    datetime.fromisoformat(data['read_at'].replace('Z', '+00:00'))
    for name in ('color', 'depth'):
        cfg = data['streams'][name]
        K = np.asarray(cfg['K'], float)
        if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
                or not np.allclose(K[2], [0, 0, 1]) or K[0, 1] != 0 or K[1, 0] != 0):
            raise ValueError('无效内参 K：' + name)
        for key, value in zip(('fx', 'fy', 'cx', 'cy'), (K[0,0], K[1,1], K[0,2], K[1,2])):
            if not np.isfinite(cfg[key]) or not np.isclose(cfg[key], value):
                raise ValueError('内参 K 与 fx/fy/cx/cy 不一致')
        if len(cfg['resolution']) != 2 or any(type(v) is not int or v <= 0 for v in cfg['resolution']):
            raise ValueError('无效分辨率')
        D = np.asarray(cfg['D'], float)
        if D.ndim != 1 or not len(D) or not np.isfinite(D).all() or not cfg['distortion_model']:
            raise ValueError('无效畸变模型/系数')
    transform(data['T_color_depth'])
    return data


def color_camera(data, *, resolution=None, serial=None):
    validate_intrinsics(data)
    camera = data['streams']['color']
    if resolution is not None and list(resolution) != camera['resolution']:
        raise ValueError('真机内参分辨率与图像不一致，不能静默缩放')
    if serial is not None and serial != data['serial']:
        raise ValueError('真机内参序列号与相机不一致')
    if camera['distortion_model'] not in ('none', 'brown_conrady') and any(v != 0 for v in camera['D']):
        raise ValueError('当前 OpenCV 求解器不支持此原生畸变模型，请先显式去畸变：' + camera['distortion_model'])
    return dict(K=camera['K'], D=camera['D'], resolution=camera['resolution'],
                distortion_model=camera['distortion_model'] if camera['distortion_model'] in ('none', 'brown_conrady') else 'none', intrinsics_source=dict(
                    source=data['source'], serial=data['serial'], read_at=data['read_at'],
                    firmware_version=data['firmware_version']))
