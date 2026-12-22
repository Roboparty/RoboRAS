"""RAS：四条线之间的产物契约、校验与版本锁。"""

__all__ = ["KINDS", "ValidationReport", "load_manifest", "validate_manifest"]
__version__ = "0.1.0"


def __getattr__(name):
    # Lightweight schema compatibility is also used by isolated solver workers.
    # Loading it must not load the manifest validator's optional runtime stack.
    if name in __all__:
        from . import validate
        value = getattr(validate, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
