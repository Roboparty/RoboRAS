# Workcell Scene Reconstruction (`scene/`)

Deterministic, offline **Real-to-Sim workcell reconstruction** from a single calibrated RGB photo of a tabletop containing ChArUco Board A plus tape-measure dimensions — **no external motion capture, Blender, network access, or LLM required**.

## What it produces

Running `scene/build_workcell.py` outputs a self-contained OpenUSD scene package:

- `workcell.usdc` (when `pxr` / `usd-core` / Isaac Sim Python is installed) or standards-compliant ASCII OpenUSD `workcell.usda` (zero extra dependencies)
- `/World/Workcell/Table`, `/World/Colliders/Table` (convexHull collision mesh)
- `/World/Workcell/BoardA` + `board_A.png` textured calibration anchor
- `/World/Objects/*` measured objects (proxy boxes or packaged `.usdz` assets when `pxr` is available)
- `/World/Cameras/head_000` with exact pinhole aperture offsets preserving `fx != fy` and pixel centers
- `overlay_000.png` reprojection overlay drawing delivered USD geometry on the real photo
- `calibration.json`, `geometry_board.json`, `reprojection.json`, and SHA-256 pinned `manifest.json`

## Quick start (zero-hardware smoke test)

```sh
python3 scene/examples/smoke_test.py
```

This synthesizes a distorted 1280×720 photo of ChArUco Board A, builds the OpenUSD workcell, verifies PnP RMS `< 0.5 px`, checks `overlay_000.png`, and validates every SHA-256 entry in `manifest.json`.

## Reconstruct your own workcell

1. **Measure table & objects in the Board-A frame** (metres; origin at Board A top-left corner, `+x` along columns, `+y` along rows, `+z` into the table). Copy the templates in [`templates/`](templates/):
   - `measurements.template.json` → `measurements.json`
   - `targets.template.json` → `targets.json`
   - `intrinsics.template.json` → `intrinsics.json`

2. **Capture a neutral-white-balance head RGB photo** (for Intel RealSense D435/D455, uses `freeze_awb` to prevent cold-start magenta color cast):
   ```sh
   python3 scene/capture_head_workcell.py --serial <HEAD_CAMERA_SERIAL> --out ./my_workcell
   ```

3. **Build the OpenUSD workcell package**:
   ```sh
   python3 scene/build_workcell.py \
     --measurements ./my_workcell/measurements.json \
     --out ./my_workcell_out
   ```
   Optionally pass `--robot-package <PATH>` to pull head intrinsics from an existing calibrated robot package.

4. **(Optional) Raytraced Isaac Sim preview & 50% overlay**:
   ```sh
   $ISAAC_PYTHON scene/render_isaac_preview.py \
     --workcell-usd ./my_workcell_out/workcell.usdc \
     --real-image ./my_workcell/head_0.png \
     --out-dir ./my_workcell_preview \
     --gpu 0
   ```
