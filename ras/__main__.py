"""Minimal open-source CLI entrypoint for `python3 -m ras robot <subcommand>`."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from ras.align.robot.io import read, sha256, write
from ras.robots.registry import DEFAULT_ROBOT, get_robot, robot_names
from ras.robots.spec import RobotSpec


def _build_robot_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m ras robot",
        description="RoboRAS offline workcell survey, auto-planning, calibration, and layered task preparation.",
    )
    p.add_argument("--robot", default=DEFAULT_ROBOT, choices=robot_names(), help="Registered robot name")
    sub = p.add_subparsers(dest="command", required=True)

    ws = sub.add_parser("workcell-survey", help="Register ChArUco boards A/B from static head images")
    ws.add_argument("--images", nargs="+", required=True, help="One or more head-camera RGB images")
    ws.add_argument("--cameras", required=True, help="JSON with head/left/right K, D, image_size")
    ws.add_argument("--base-guess", required=True, help="JSON with left/right T_world_base, T_head_base, or xyz_m+yaw_deg")
    ws.add_argument("--config", help="Optional hardware.json to embed in workcell.json")
    ws.add_argument("--targets", help="Optional targets.json override")
    ws.add_argument("--spec", help="Optional RobotSpec YAML override")
    ws.add_argument("--out", required=True, dest="output", help="Output workcell.json path")

    ap = sub.add_parser("auto-plan", help="Generate collision-checked dual-arm pose plan from workcell.json")
    ap.add_argument("--workcell", required=True, help="Accepted workcell.json from workcell-survey")
    ap.add_argument("--seeds", help="Optional seeds.json")
    ap.add_argument("--options", help="Optional AutoPlanConfig JSON/YAML overrides")
    ap.add_argument("--pilot", action="store_true", help="Generate a short pilot plan")
    ap.add_argument("--spec", help="Optional RobotSpec YAML override")
    ap.add_argument("--out", required=True, dest="output", help="Output plan.json path")

    cal = sub.add_parser("calibrate", help="Run calibration solver (head_pnp, wrist_handeye, layered, etc.)")
    cal.add_argument("--mode", help="Calibration mode (must match input mode if both are provided)")
    cal.add_argument("--input", required=True, help="Solver input JSON")
    cal.add_argument("--output", required=True, help="Output calibration JSON path")

    prep = sub.add_parser("prepare-layered", help="Assemble train/holdout-isolated layered task.json from captures")
    prep.add_argument("--capture", nargs="+", required=True, help="Capture directories or capture.json paths")
    prep.add_argument("--controller", nargs="*", help="Optional controller-id run directories")
    prep.add_argument("--baseline", required=True, help="Nominal baseline JSON")
    prep.add_argument("--head-calibration", help="Head camera calibration JSON (head.json)")
    prep.add_argument("--error-model", help="Optional layered error-model JSON (e.g. paper_error_model.json)")
    prep.add_argument("--output", required=True, help="Output task.json path")
    return p


def main(argv: list[str] | None = None) -> int:
    values = list(sys.argv[1:] if argv is None else argv)
    if not values or values[0] in ("-h", "--help"):
        print("usage: python3 -m ras robot <workcell-survey|auto-plan|calibrate|prepare-layered> [args]")
        return 0
    if values[0] != "robot":
        raise SystemExit(f"Unsupported top-level command {values[0]!r}; expected 'robot'")
    parser = _build_robot_parser()
    args = parser.parse_args(values[1:])

    reg = get_robot(args.robot)
    spec_path = getattr(args, "spec", None)
    robot_spec = RobotSpec.from_yaml(spec_path) if spec_path else reg.spec()

    if args.command == "workcell-survey":
        import cv2
        from ras.align.robot.capture.autoplan import survey_workcell

        images = [cv2.imread(p) for p in args.images]
        if any(img is None for img in images):
            raise ValueError("One or more head-camera images could not be read")
        result = survey_workcell(
            images,
            read(args.cameras),
            read(args.base_guess),
            robot_spec,
            targets=read(args.targets) if args.targets else None,
            hardware=read(args.config) if args.config else None,
            hardware_executed=False,
            source="replay",
        )
        write(args.output, result)
        if not result.get("accepted"):
            raise ValueError("workcell-survey rejected: " + ", ".join(result.get("reasons", [])))
        return 0

    if args.command == "auto-plan":
        from ras.align.robot.capture.autoplan import AutoPlanConfig, generate_plan, pilot_config

        opts = AutoPlanConfig(**read(args.options)) if args.options else AutoPlanConfig()
        cfg = pilot_config(opts) if args.pilot else opts
        result = generate_plan(
            read(args.workcell),
            robot_spec,
            seeds=read(args.seeds) if args.seeds else None,
            config=cfg,
            mode="pilot" if args.pilot else "batch",
        )
        write(args.output, result)
        if result.get("status") != "planned":
            raise ValueError("auto-plan insufficient coverage: " + "; ".join(result.get("advice", [])))
        return 0

    if args.command == "calibrate":
        from ras.align.robot.solve import solve_task

        data = dict(read(args.input))
        input_mode = data.get("mode")
        if args.mode and input_mode and args.mode != input_mode:
            raise ValueError(f"--mode {args.mode!r} does not match input mode {input_mode!r}")
        mode = args.mode or input_mode
        if not mode:
            raise ValueError("Calibration mode must be supplied via --mode or input JSON 'mode'")
        data["mode"] = mode
        result = solve_task(data)
        payload = {
            "schema": "ras/calibration/1",
            "units": {"length": "m", "angle": "rad"},
            "accepted": False,
            "deployed": False,
            "source_sha256": sha256(args.input),
            "mode": mode,
            "solver_result": result,
            "cameras": {},
            "rigs": {},
        }
        if mode == "head_pnp":
            dist = list(data.get("D", [0.0] * 5))
            head_entry = {
                "T_parent_camera_cv": result["T_world_camera"],
                "K": data["K"],
                "D": dist,
                "distortion": dist,
            }
            if "resolution" in data:
                head_entry["resolution"] = data["resolution"]
            payload["cameras"]["head"] = head_entry
        write(args.output, payload)
        return 0

    if args.command == "prepare-layered":
        from ras.align.robot.capture.prepare_layered import prepare_layered

        result = prepare_layered(
            args.capture,
            args.controller,
            args.baseline,
            args.output,
            head_calibration=args.head_calibration,
            error_model=read(args.error_model) if args.error_model else None,
        )
        if not result.get("accepted"):
            raise ValueError("prepare-layered rejected: " + str(result.get("acceptance_reasons", [])))
        return 0

    raise ValueError(f"Unhandled command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
