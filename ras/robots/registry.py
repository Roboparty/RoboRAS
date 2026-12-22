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

for _name, _module in [('piper', 'piper'), ('franka-fr3', 'franka_fr3'),
                        ('rpw', 'rpw'), ('agibot-g2', 'agibot_g2')]:
    register_robot(_name, f'ras.robots.{_module}.driver:' +
                   ('PiperDriver' if _name == 'piper' else 'Driver'),
                   'ras.robots.piper.runtime' if _name == 'piper' else None,
                   collection_cli='ras.robots.piper.collection_cli' if _name == 'piper' else None,
                   render_entrypoint='ras.robots.piper.render:main' if _name == 'piper' else None)

# Historical artifact identities are decoded here, never as import/command aliases.
LEGACY_ARTIFACT_MODEL = 'piper-dual'
MODEL_ADAPTERS = {
    'piper-dual': {
        'to-intact': 'ras.robots.piper.adapters.calibration:_piper_to_intact',
        'from-calibration': 'ras.robots.piper.adapters.calibration:from_calibration',
        'from-intact-profile': 'ras.robots.piper.adapters.intact:_piper_pack_intact_profile',
        'to-intact-profile': 'ras.robots.piper.adapters.intact:_piper_unpack_intact_profile',
        'dataset-from-intact': 'ras.robots.piper.adapters.intact:_piper_dataset_from_intact'},
    'franka-fr3': {}, 'rpw': {}, 'agibot-g2': {}}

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
ARTIFACT_EXPORTERS = {
    'ras/frozen-r13/1': 'ras.robots.piper.calibration.frozen_export:export_frozen'}

COLLECTION_BACKENDS = ({'backend_id': 'fixed-base', 'entrypoint': 'ras.robots.piper.collection:run', 'robots': ('piper',), 'capabilities': ('select-one-arm', 'pick-lift-hold', 'randomized-apples', 'click-bell-clean-opt-in', 'three-camera-hdf5'), 'scope': 'Independent tabletop workcell; single-scene simulation.', 'scene_family': 'piper-workcell', 'description_entrypoint': 'ras.robots.piper.collection:description'},)
COLLECTION_ROBOT_ALIASES = {"aloha-robotwin": "piper"}

ROBOT_SERVICES = {'piper': {'quality.hdf5': 'ras.robots.piper.quality.hdf5', 'quality.real': 'ras.robots.piper.quality.real', 'control_limits': 'ras.robots.piper.control_limits', 'simulation.perf_support': 'ras.robots.piper.simulation.perf_support', 'simulation.hardware_cameras': 'ras.robots.piper.simulation.piper_hardware_cameras', 'simulation.export': 'ras.robots.piper.simulation.piper_export', 'simulation.telemetry': 'ras.robots.piper.simulation.piper_telemetry', 'simulation.collision': 'ras.robots.piper.simulation.piper_collision', 'simulation.gripper': 'ras.robots.piper.simulation.piper_gripper', 'simulation.audit': 'ras.robots.piper.simulation.piper_audit', 'simulation.speed': 'ras.robots.piper.simulation.piper_speed', 'simulation.hashing': 'ras.robots.piper.simulation.piper_hashing', 'simulation.scene': 'ras.robots.piper.simulation.piper_scene', 'simulation.recording': 'ras.robots.piper.simulation.piper_recording', 'simulation.recording_origin': 'ras.robots.piper.simulation.piper_recording_origin', 'simulation.camera_rig': 'ras.robots.piper.simulation.piper_camera_rig', 'simulation.rendering': 'ras.robots.piper.simulation.piper_rendering', 'simulation.perf_compiled_kinematics': 'ras.robots.piper.simulation.piper_perf_compiled_kinematics', 'simulation.clutter_settle': 'ras.robots.piper.simulation.piper_clutter_settle', 'simulation.data_contract': 'ras.robots.piper.simulation.piper_data_contract', 'simulation.hdf5_batches': 'ras.robots.piper.simulation.piper_hdf5_batches', 'package_contract': 'ras.robots.piper.package_contract', 'simulation.domain': 'ras.robots.piper.simulation.piper_domain', 'simulation.domain_usd': 'ras.robots.piper.simulation.piper_domain_usd', 'simulation.resident_session': 'ras.robots.piper.simulation.piper_resident_session', 'simulation.curobo_model': 'ras.robots.piper.simulation.piper_curobo_model'}}

ROBOT_SERVICES["piper"].update({'profiles.speed': 'ras.robots.piper.profiles.speed', 'profiles.base': 'ras.robots.piper.profiles.base', 'profiles.shake_speed': 'ras.robots.piper.profiles.shake_speed'})
ROBOT_SETTINGS = {"piper": "ras.robots.piper:task_settings.json"}
ROBOT_SERVICES['piper']['evaluation_environment'] = 'ras.robots.piper.evaluation_environment'
ROBOT_SERVICES['piper']['scene_export'] = 'ras.robots.piper.workcell_export'
ROBOT_SERVICES['piper']['package_configuration'] = 'ras.robots.piper.package_config'

ROBOT_SERVICES["piper"].update({'threeview.control_contract': 'ras.robots.piper.threeview.control_contract', 'threeview.contract': 'ras.robots.piper.threeview.contract'})

ROBOT_SERVICES["piper"]["gripper_timing"] = "ras.robots.piper.timing"
ROBOT_SERVICES["piper"]["evaluation_configuration"] = "ras.robots.piper.evaluation"
ROBOT_SERVICES["piper"]["task_profiles"] = "ras.robots.piper.task_profiles"
ROBOT_SERVICES["piper"]["native_scene"] = "ras.robots.piper.native_sapien_scene"
ROBOT_SERVICES["piper"]["native_task"] = "ras.robots.piper.native_sapien_task"
ROBOT_SERVICES["piper"]["native_evaluation"] = "ras.robots.piper.native_evaluation"
