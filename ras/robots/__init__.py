"""通用机器人规格、驱动协议与延迟加载的注册表。"""
from ras.robots.spec import RobotSpec, load_spec
from ras.robots.protocol import RobotDriver, RobotState
from ras.robots.registry import get_robot, register_robot, robot_names, create_driver

__all__ = ['RobotSpec', 'RobotDriver', 'RobotState', 'load_spec', 'get_robot',
           'register_robot', 'robot_names', 'create_driver']
