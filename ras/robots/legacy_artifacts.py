"""Decode historical artifact fields; never install module or CLI aliases."""


def comparison_models(models):
    result = {}
    for name, value in models.items():
        name = {'frozen_r13': 'frozen'}.get(name, name)
        if name in result:
            raise ValueError('Duplicate comparison model after legacy decoding')
        result[name] = value
    return result

LEGACY_SELECTION_FOLD_SEED = "r13-cv-v1|"


def canonical_task_identity(value):
    if not isinstance(value, str):
        return value
    return (value.replace('piper-clickbell-', 'ras-clickbell-')
            .replace('piper-shake-bottle-', 'ras-shake-bottle-')
            .replace('piper-shake-bottle/', 'ras-shake-bottle/'))


def legacy_timing(task):
    return getattr(task, '_strict_piper_timing', None)


def appearance_profile(layer_data, default='robotwin-original'):
    return layer_data.get('robot_bell_appearance', layer_data.get('piper_bell_appearance', default))
