"""Read legacy schema identifiers; new writers use the RAS namespace."""

def schema_id(value):
    if isinstance(value, str):
        for prefix in ('rparena', 'rp-real2sim2real', 'embodiedreal2sim'):
            if value.startswith(prefix + '/') or value.startswith(prefix + '.'):
                return 'ras' + value[len(prefix):]
    return value
