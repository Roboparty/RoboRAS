"""Three RealSense workers with native exposure metadata; no sensor writes.

One continuous worker per device avoids stale frames while other views wait.
No reset, set_option, calibration or exposure adjustment is performed.
"""
import threading
import time

import numpy as np


class RealSenseSet:
    def __init__(self, cameras):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise ImportError("三路采集需要 pip install -e '.[hardware]'") from exc
        self.intrinsics = {}
        self.rs, self.pipes, self.threads, self.frames, self.errors = rs, {}, [], {}, {}
        self.stop = threading.Event()
        self.lock = threading.Lock()
        if set(cameras) != {'head', 'left', 'right'} or len({v['serial'] for v in cameras.values()}) != 3:
            raise ValueError('明确指定 head/left/right 三个不同序列号')
        try:
            for role, config in cameras.items():
                pipe = rs.pipeline()
                cfg = rs.config()
                cfg.enable_device(config['serial'])
                width, height, fps = config.get('width', 640), config.get('height', 480), config.get('fps', 30)
                cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
                if config.get('depth', True):
                    cfg.enable_stream(rs.stream.depth, config.get('depth_width', 848),
                                      config.get('depth_height', 480), rs.format.z16, fps)
                profile = pipe.start(cfg)
                self.pipes[role] = pipe
                if not config.get('depth', True):
                    raise ValueError('标定采集需同时启用 color/depth，以保存出厂内参与深度到彩色外参')
                from ras.align.robot.cameras import from_profiles, color_camera
                from ras.align.robot.io import read
                factory = from_profiles(rs, profile.get_device(), profile.get_stream(rs.stream.color).as_video_stream_profile(),
                                        profile.get_stream(rs.stream.depth).as_video_stream_profile())
                factory["streaming_started"] = True
                self.intrinsics[role] = factory
                selected = color_camera(factory, serial=config['serial'], resolution=[width, height])
                if config.get('intrinsics_file'):
                    selected = color_camera(read(config['intrinsics_file']), serial=config['serial'], resolution=[width, height])
                    selected['intrinsics_source']['file'] = config['intrinsics_file']
                self.intrinsics[role]['selected_color'] = selected
                thread = threading.Thread(target=self._loop, args=(role, pipe, profile), daemon=True)
                self.threads.append(thread)
                thread.start()
            end = time.monotonic() + 15
            while len(self.frames) < 3:
                self.check()
                if time.monotonic() > end:
                    raise TimeoutError('三相机未全部出帧')
                time.sleep(.05)
        except BaseException:
            self.close()
            raise

    def _loop(self, role, pipe, profile):
        rs = self.rs
        camera = dict(self.intrinsics[role]['selected_color'], serial=self.intrinsics[role]['serial'],
                      factory_intrinsics=self.intrinsics[role])
        previous = None
        try:
            while not self.stop.is_set():
                frames = pipe.wait_for_frames(3000)
                frame = frames.get_color_frame()
                mono, wall = time.monotonic(), time.time_ns()
                if not frame:
                    raise RuntimeError('Color frame missing')
                metadata = {}
                for name in ('actual_exposure', 'gain_level', 'sensor_timestamp', 'frame_timestamp',
                             'backend_timestamp', 'time_of_arrival', 'frame_counter'):
                    key = getattr(rs.frame_metadata_value, name, None)
                    metadata[name] = int(frame.get_frame_metadata(key)) if key is not None and frame.supports_frame_metadata(key) else None
                number = int(frame.get_frame_number())
                depth = frames.get_depth_frame()
                depth_info = None
                if depth:
                    di = depth.profile.as_video_stream_profile().get_intrinsics()
                    depth_info = dict(timestamp_ms=float(depth.get_timestamp()),
                                      timestamp_domain=str(depth.get_frame_timestamp_domain()),
                                      frame_number=int(depth.get_frame_number()), units_m=float(depth.get_units()),
                                      intrinsics=dict(fx=di.fx, fy=di.fy, ppx=di.ppx, ppy=di.ppy,
                                                      coeffs=list(di.coeffs), width=di.width, height=di.height))
                result = dict(role=role, frame_number=number, monotonic_s=mono, host_time_ns=wall,
                              camera_timestamp_ms=float(frame.get_timestamp()),
                              timestamp_domain=str(frame.get_frame_timestamp_domain()),
                              exposure_metadata=metadata, camera=camera,
                              warning_frame_gap=None if previous is None or number == previous + 1 else [previous, number],
                              image=np.asanyarray(frame.get_data()).copy(),
                              depth=np.asanyarray(depth.get_data()).copy() if depth else None,
                              depth_metadata=depth_info)
                with self.lock:
                    self.frames[role] = result
                previous = number
        except BaseException as exc:
            self.errors[role] = repr(exc)

    def check(self):
        if self.errors:
            raise RuntimeError('相机数据不可读：' + str(self.errors))

    def snapshot(self, output):
        import cv2
        self.check()
        with self.lock:
            frames = dict(self.frames)
        if len(frames) != 3:
            raise RuntimeError('Missing camera')
        result = []
        for role, source in frames.items():
            row = dict(source)
            if time.monotonic() - row['monotonic_s'] > 2:
                raise RuntimeError('相机帧过期: ' + role)
            image, depth = row.pop('image'), row.pop('depth')
            row['image'] = role + '.png'
            if not cv2.imwrite(str(output / row['image']), image) or cv2.imread(str(output / row['image'])) is None:
                raise OSError('RGB 保存/解码失败')
            if depth is not None:
                row['depth'] = role + '_depth.png'
                if not cv2.imwrite(str(output / row['depth']), depth):
                    raise OSError('Depth 保存失败')
            result.append(row)
        return result

    def close(self):
        self.stop.set()
        errors = []
        for pipe in self.pipes.values():
            try:
                pipe.stop()
            except Exception as exc:
                errors.append(repr(exc))
        for thread in self.threads:
            thread.join(4)
        if errors:
            self.errors['close'] = errors
