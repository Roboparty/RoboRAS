"""Source-derived printable calibration targets; config mm, OpenCV geometry m."""
from .spec import default_spec, resolve_spec, make_board, board_ids, measure_print

def generate_targets(*args, **kwargs):
    from .generate import generate_targets as implementation
    return implementation(*args, **kwargs)


def render_board(*args, **kwargs):
    from .generate import render_board as implementation
    return implementation(*args, **kwargs)


def render_marker(*args, **kwargs):
    from .generate import render_marker as implementation
    return implementation(*args, **kwargs)

__all__ = ["default_spec", "resolve_spec", "make_board", "board_ids", "measure_print",
           "generate_targets", "render_board", "render_marker"]
