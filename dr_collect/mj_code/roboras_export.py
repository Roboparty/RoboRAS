"""Export and audit a SAEP-randomized episode with the package exporter."""
import argparse
import json
import os
from pathlib import Path
from types import FunctionType

import h5py
import numpy as np

import export_and_audit_111data as frozen
from saep_dr import DEFAULT_SIM_DT, sample

_standard = frozen.validate_standard_readback
ATTRS = ("saep_dr", "saep_dr_readback", "saep_dr_render_readback")
_CONFIG_PATH: Path | None = None


def validate(root, domain, split, case):
    rec = case.get("saep_dr")
    if rec is None:
        return _standard(root, domain, split, case)
    ep = root / "episode"
    cfg_path = _CONFIG_PATH or (Path(os.environ["R6_CALIB_DR_CONFIG"]) if os.environ.get("R6_CALIB_DR_CONFIG") else None)
    draw = sample(
        case["seed"],
        rec["calib_group"],
        gamma=rec.get("gamma", 1.0),
        config_path=cfg_path,
        sim_dt=rec.get("sim_dt_s", DEFAULT_SIM_DT),
    )
    if any(rec[k] != v for k, v in draw.items()) or frozen.read(ep / "saep_dr.json") != rec:
        raise ValueError("SAEP DR draw does not replay")
    reports = {k: frozen.read(ep / (k + ".json")) for k in ("saep_dr_readback", "saep_dr_render_readback")}
    hdf = root / "raw-episode.hdf5"
    with h5py.File(hdf if hdf.exists() else root / "episode.hdf5", "r") as f:
        for k, v in dict(saep_dr=rec, **reports).items():
            if json.loads(f.attrs[k]) != v:
                raise ValueError("Raw HDF5 SAEP record differs: " + k)
    alignment = frozen.read(ep / "alignment_control.json")
    models = alignment["models"]
    readback = reports["saep_dr_readback"]["controllers"]
    sim_dt = float(rec.get("sim_dt_s", DEFAULT_SIM_DT))
    by_id = {}
    for side, record in models.items():
        params = record["model"]["parameters"]
        expected = frozen.effective_a_parameters(params)
        spec = draw["arms"][side]["dynamic"]
        for name, key, attr in (
            ("delay_s", "delay_delta_s", "delay"),
            ("max_velocity", "log_vmax_delta", "vmax"),
            ("max_acceleration", "log_amax_delta", "amax"),
            ("tau_fast_s", "log_tau_fast_delta", "fast"),
            ("tau_slow_s", "log_tau_slow_delta", "slow"),
        ):
            nominal = np.broadcast_to(expected[name], (6,)).astype(float)
            delta = np.asarray(spec[key], dtype=float)
            if attr == "delay":
                value = np.maximum(0.0, np.round((nominal + delta) / sim_dt) * sim_dt)
            else:
                value = nominal * np.exp(delta)
            np.testing.assert_allclose(readback[side]["nominal"][attr], nominal, rtol=0, atol=1e-12)
            np.testing.assert_allclose(readback[side]["effective"][attr], value, rtol=0, atol=1e-12)
            expected[name] = value.tolist()
        by_id[id(params)] = expected

    def read(p):
        return alignment if p == ep / "alignment_control.json" else frozen.read(p)

    scope = dict(_standard.__globals__, read=read, effective_a_parameters=lambda p: by_id[id(p)])
    return FunctionType(_standard.__code__, scope)(root, domain, split, case)


def export_with_attrs(exporter, attempt, dest, split, release):
    with h5py.File(attempt / "raw-episode.hdf5", "r") as raw:
        attrs = {k: raw.attrs[k] for k in ATTRS}

    class ExportH5:
        def __getattr__(self, key):
            return getattr(h5py, key)

        def File(self, path, mode, *args, **kwargs):
            handle = h5py.File(path, mode, *args, **kwargs)
            if mode == "w" and Path(path).name == "episode.hdf5":
                handle.attrs.update(attrs)
            return handle

    fn = exporter.export_episode
    return FunctionType(fn.__code__, dict(fn.__globals__, h5py=ExportH5()))(attempt, dest, split, release)


def verify_export_attrs(dest):
    with h5py.File(dest / "episode.hdf5", "r") as data, h5py.File(dest / "raw/episode.hdf5", "r") as raw:
        for key in ATTRS:
            if json.loads(data.attrs[key]) != json.loads(raw.attrs[key]):
                raise ValueError("Exported HDF5 SAEP record differs: " + key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("export", "audit"))
    p.add_argument("--attempt", type=Path)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--release-manifest", type=Path, required=True)
    p.add_argument("--split", choices=frozen.SPLITS)
    args = p.parse_args()
    global _CONFIG_PATH
    cfg_candidate = args.release_manifest.resolve().parent / "config" / "dr_main5_config.json"
    _CONFIG_PATH = Path(os.environ["R6_CALIB_DR_CONFIG"]) if os.environ.get("R6_CALIB_DR_CONFIG") else (cfg_candidate if cfg_candidate.is_file() else None)
    frozen.validate_standard_readback = validate
    release = frozen.release_metadata_from_manifest(args.release_manifest)
    if args.action == "export":
        out = export_with_attrs(frozen, args.attempt, args.dest, args.split, release)
    else:
        out = frozen.audit_episode(args.dest, expected_release=release)
    verify_export_attrs(args.dest)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
