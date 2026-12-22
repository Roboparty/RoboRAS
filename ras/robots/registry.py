"""注册时不导入 SDK；机器人选择同时决定规格、驱动和工作流。"""
from ras.core.compat import schema_id as _schema_id
from dataclasses import dataclass
from importlib import import_module
import re
from ras.robots.spec import load_spec, RobotSpec


@dataclass(frozen=True)
class RobotRegistration:
    name: str
    driver: str
    runtime: str | None
    spec_source: object = None
    collection_cli: str | None = None
    render_entrypoint: str | None = None

    def spec(self):
        if isinstance(self.spec_source, RobotSpec):
            return self.spec_source
        if self.spec_source is not None:
            return RobotSpec.from_yaml(self.spec_source)
        return load_spec(self.name)


_REGISTRY = {}


def register_robot(name, driver, runtime=None, *, spec=None, collection_cli=None, render_entrypoint=None):
    if not re.fullmatch(r'[a-z][a-z0-9-]*', name) or name in _REGISTRY:
        raise ValueError('机器人名无效或重复：' + name)
    if ':' not in driver:
        raise ValueError('driver 需要 module:class')
    _REGISTRY[name] = RobotRegistration(name, driver, runtime, spec, collection_cli, render_entrypoint)


def robot_names():
    return tuple(_REGISTRY)


def get_robot(name=None):
    name = name or DEFAULT_ROBOT
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError('未知机器人：' + name + '；可选：' + ', '.join(robot_names())) from None


def create_driver(name=None, **kwargs):
    module, cls = get_robot(name).driver.split(':', 1)
    return getattr(import_module(module), cls)(**kwargs)


DEFAULT_ROBOT = 'piper'

for _name, _module in [('piper', 'piper'), ('rpw', 'rpw')]:
    register_robot(
        _name,
        f'ras.robots.{_module}.driver:' + ('PiperDriver' if _name == 'piper' else 'Driver'),
        'ras.robots.piper.runtime' if _name == 'piper' else None,
    )

# Historical artifact identities are decoded here, never as import/command aliases.
LEGACY_ARTIFACT_MODEL = 'piper-dual'
MODEL_ADAPTERS = {
    'piper-dual': {},
    'rpw': {},
}

def register_model_adapter(model, operation, target):
    if ':' not in target:raise ValueError('adapter needs module:function')
    row=MODEL_ADAPTERS.setdefault(model,{})
    if operation in row:raise ValueError('adapter already registered')
    row[operation]=target

def get_model_adapter(model, operation):
    if model not in MODEL_ADAPTERS:raise ValueError('未知 robot.model：'+str(model))
    try:return MODEL_ADAPTERS[model][operation]
    except KeyError:raise NotImplementedError(model+' 的 '+operation+' 适配器尚未实现') from None


from .model_families import ModelFamily
LEGACY_ARTIFACT_FAMILY = 'piper-layered-v1'
MODEL_FAMILIES = {
    'piper-layered-v1': ModelFamily(
        'ras.robots.piper.calibration.selection:solve_layered',
        'ras.robots.piper.calibration.geometry:Geometry',
        'ras.robots.piper.calibration.artifacts:build_holdout',
        'ras.robots.piper.calibration.evaluation:evaluation_models',
        'ras.robots.piper.calibration.error_options:options')}
ARTIFACT_EXPORTERS = {}
