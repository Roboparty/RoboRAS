# RoboRAS collection calibration

The reach collector defaults to `--roboras-dr on`. All three cameras are calibrated before capture. A single case record drives USD, MuJoCo, Isaac and the training HDF5; nominal evaluation banks default to off.

See the [block-by-block audit and live measurements](./ROBORAS_DR_COVERAGE.md) and [versioned handoff](../README.md). Keep the package and `reach_g5/level_plan.py` frozen.
