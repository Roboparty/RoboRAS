"""Audit the applied geometric draw against the frozen config and executor readback."""
import json
import os
from pathlib import Path
import numpy as np

from calib_dr16_r6 import CalibDR16


def validate_calibration(ep, case):
    def read(name):
        return json.loads((ep / name).read_bytes())

    expected = case["calibration_dr"]
    if read("calibration_dr.json") != expected:
        raise ValueError("Composed and recorded calibration DR differ")
    if expected.get("schema") != "r6-calib-dr16/1":
        if expected.get("applied") is not False or case["package_configuration"]["calib_dr"] != "off":
            raise ValueError("Unknown calibration DR protocol")
        return

    group = expected["group"]
    gamma = float(expected.get("gamma", 1.0))
    config = Path(
        os.environ.get("R6_CALIB_DR_CONFIG")
        or (Path(__file__).resolve().parents[1] / "config/dr_main5_config.json")
    )
    dr = CalibDR16(config, group, gamma=gamma)
    draw = dr.sample(case["seed"])
    if (expected.get("applied") is not (group != "G1") or expected["config_sha256"] != dr.config_sha256
            or expected["seed"] != case["seed"] or case["package_configuration"]["calib_dr"] != "c2-dr16:" + group
            or read("calibration_dr16.json") != expected):
        raise ValueError("Incorrect DR config, group, seed or replayed record")
    observed = read("calibration_dr16_readback.json")
    model = read("joint_coordinate_model.json")
    if model.get("_calib_dr16_applied") != {"group": group, "seed": draw["seed"]}:
        raise ValueError("Executed joint model does not match requested draw")
    for side in ("left", "right"):
        for field in ("z16", "z6", "delta16", "b6"):
            np.testing.assert_allclose(expected["arms"][side][field], draw["arms"][side][field], rtol=1e-10, atol=1e-12)
        for row in (observed[side], expected["readback"]["base_and_zero"][side]):
            if not (0 <= row["base_pos_err_m"] <= 1e-6 and 0 <= row["base_rot_err"] <= 3e-7):
                raise ValueError(f"{side}: base transform readback mismatch")
            arm = model["layer_frozen"]["arms"][side]
            np.testing.assert_allclose(row["zero_applied_rad"], arm["x"][slice(*arm["layout"]["zero"])], rtol=0, atol=1e-12)
