"""Lazy, robot-independent interfaces for optional calibration model families."""
from dataclasses import dataclass
from importlib import import_module


def _call(target, *args, **kwargs):
    module, name = target.split(':', 1)
    return getattr(import_module(module), name)(*args, **kwargs)


@dataclass(frozen=True)
class ModelFamily:
    solve_entrypoint: str
    geometry_entrypoint: str
    build_entrypoint: str | None = None
    evaluation_entrypoint: str | None = None
    preparation_options_entrypoint: str | None = None

    def preparation_options(self, value=None):
        return _call(self.preparation_options_entrypoint, value) if self.preparation_options_entrypoint else (value or {})

    def solve(self, *args, **kwargs):
        return _call(self.solve_entrypoint, *args, **kwargs)

    def geometry(self, *args, **kwargs):
        return _call(self.geometry_entrypoint, *args, **kwargs)

    def build_holdout(self, *args, **kwargs):
        if not self.build_entrypoint:
            raise NotImplementedError('build_holdout entrypoint is not bundled')
        return _call(self.build_entrypoint, *args, **kwargs)

    def evaluation_models(self, *args, **kwargs):
        if not self.evaluation_entrypoint:
            raise NotImplementedError('evaluation_models entrypoint is not bundled')
        return _call(self.evaluation_entrypoint, *args, **kwargs)


def model_family(document):
    from .registry import MODEL_FAMILIES, LEGACY_ARTIFACT_FAMILY
    name = document.get('model_family')
    if name is None:
        # Old layered tasks and model artifacts predate the model_family field.
        if ('baseline' in document or 'layer_frozen' in document or
                {'baseline', 'joints', 'parameters'} <= document.keys()):
            name = LEGACY_ARTIFACT_FAMILY
        elif 'parameters' in document and 'joints' in document:
            name = LEGACY_ARTIFACT_FAMILY
        else:
            raise ValueError('Layered artifact requires an explicit model_family')
    try:
        return MODEL_FAMILIES[name]
    except KeyError:
        raise ValueError('Unknown model_family: ' + str(name)) from None


def artifact_exporter(document):
    from .registry import ARTIFACT_EXPORTERS
    target = ARTIFACT_EXPORTERS.get(document.get('schema'))
    if target is None:
        return None
    return lambda *args, **kwargs: _call(target, *args, **kwargs)


def register_model_family(name, family):
    from .registry import MODEL_FAMILIES
    if not name or name in MODEL_FAMILIES or not isinstance(family, ModelFamily):
        raise ValueError('Model family must be valid and unique')
    MODEL_FAMILIES[name] = family
