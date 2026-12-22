"""Deterministic raster previews and physical-size vector ReportLab print PDFs."""
import json
from pathlib import Path

import cv2
import numpy as np

from .spec import get_dictionary, make_board, resolve_spec


def render_board(name, spec=None, *, dpi=None, quiet_zone_mm=None):
    """Return uint8 preview with white border; PDF is the print-size authority."""
    spec = resolve_spec(spec)
    b = spec["boards"][name]
    dpi = spec["print"]["dpi"] if dpi is None else dpi
    quiet = spec["print"]["quiet_zone_mm"] if quiet_zone_mm is None else quiet_zone_mm
    if not np.isfinite([dpi, quiet]).all() or dpi <= 0 or quiet <= 0:
        raise ValueError("positive dpi and quiet zone required")
    ppm = dpi / 25.4
    width, height = b["cols"] * b["square_mm"], b["rows"] * b["square_mm"]
    pixels = (round(width * ppm), round(height * ppm))
    if min(pixels) < max(b["cols"], b["rows"]) * 7:
        raise ValueError("dpi too low to encode the board")
    image = make_board(name, spec).generateImage(pixels, marginSize=0, borderBits=1)
    pad = max(1, round(quiet * ppm))
    return cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def render_marker(marker_id, spec=None, *, dpi=None, quiet_zone_mm=None):
    spec = resolve_spec(spec)
    entry = next((m for m in spec["single_markers"] + spec["finger_markers"] if m["id"] == marker_id), None)
    if entry is None:
        raise ValueError("unknown marker ID")
    dpi = spec["print"]["dpi"] if dpi is None else dpi
    quiet = spec["print"]["quiet_zone_mm"] if quiet_zone_mm is None else quiet_zone_mm
    if not np.isfinite([dpi, quiet]).all() or dpi <= 0 or quiet <= 0:
        raise ValueError("positive dpi and quiet zone required")
    side = round(entry["size_mm"] * dpi / 25.4)
    if side < get_dictionary(spec).markerSize + 2:
        raise ValueError("dpi too low to encode the marker")
    image = cv2.aruco.generateImageMarker(get_dictionary(spec), marker_id, side, borderBits=1)
    pad = max(1, round(quiet * dpi / 25.4))
    return cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def _marker(c, dictionary, mid, x, y, side):
    from reportlab.lib.units import mm
    # Draw modules as vectors: measured black boundary is exactly side mm.
    modules = dictionary.markerSize + 2
    bits = cv2.aruco.generateImageMarker(dictionary, int(mid), modules, borderBits=1)
    cell = side * mm / modules
    c.setFillColorRGB(0, 0, 0)
    for row, col in zip(*np.where(bits == 0)):
        c.rect(x + col * cell, y + (modules - row - 1) * cell,
               cell, cell, fill=1, stroke=0)


def _page(c, entry, spec):
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.units import mm
    dictionary = get_dictionary(spec)
    kind, key = entry
    if kind == "board":
        b = spec["boards"][key]
        width, height = b["cols"] * b["square_mm"], b["rows"] * b["square_mm"]
        title = f"Board {key}: {b['cols']}x{b['rows']}; square {b['square_mm']} mm; marker {b['marker_mm']} mm"
    else:
        b = next(m for m in spec[kind] if m["id"] == key)
        width = height = b["size_mm"]
        title = f"ID{key}: black marker edge {width} mm"
    quiet = spec["print"]["quiet_zone_mm"]
    size = landscape(A4) if width > height else A4
    if (width + 2 * quiet) * mm > size[0] - 10 * mm or (height + 2 * quiet) * mm > size[1] - 18 * mm:
        raise ValueError("target and quiet zone do not fit A4 at 100%; use smaller config or larger paper explicitly")
    c.setPageSize(size)
    c.setFont("Helvetica", 8)
    c.drawCentredString(size[0] / 2, size[1] - 4 * mm, title)
    x, y = (size[0] - width * mm) / 2, (size[1] - height * mm) / 2
    if kind == "board":
        board = make_board(key, spec)
        square = b["square_mm"]
        # Source: make_placement_pdf.py uses OpenCV non-legacy board geometry.
        # Recover white cells from marker geometry, also respecting legacy boards.
        white = {tuple(np.floor(np.mean(p, axis=0)[:2] * 1000 / square).astype(int))
                 for p in board.getObjPoints()}
        c.setFillColorRGB(0, 0, 0)
        for row in range(b["rows"]):
            for col in range(b["cols"]):
                if (col, row) not in white:
                    c.rect(x + col * square * mm, y + (b["rows"] - row - 1) * square * mm,
                           square * mm, square * mm, stroke=0, fill=1)
        for mid, points in zip(board.getIds(), board.getObjPoints()):
            px, py = np.asarray(points)[0, :2] * 1000
            _marker(c, dictionary, mid, x + px * mm,
                    y + (height - py - b["marker_mm"]) * mm, b["marker_mm"])
        check = f"Measure squares after printing: {square} mm in BOTH axes. IDs {b['ids'][0]}-{b['ids'][1]}."
    else:
        _marker(c, dictionary, key, x, y, width)
        check = f"Measure black edge in BOTH axes: {width} mm. Preserve white border when cutting."
    c.setFillColorRGB(0, 0, 0)
    c.drawCentredString(size[0] / 2, 6 * mm,
                        f"{spec['dictionary']} | PRINT 100% / ACTUAL SIZE | DISABLE FIT TO PAGE")
    c.drawCentredString(size[0] / 2, 2 * mm, check)
    c.showPage()


def _pdf(path, entries, spec):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase.pdfdoc import ViewerPreferencesPDFDictionary
    from reportlab.pdfgen.canvas import Canvas
    c = Canvas(str(path), pagesize=A4, invariant=1, pageCompression=1)
    c.setTitle("Calibration targets - print actual size 100%")
    c.setAuthor('ras.align.robot')
    c._doc.Catalog.ViewerPreferences = None
    # PDF viewer hint; the printed measurement remains authoritative.
    preferences = ViewerPreferencesPDFDictionary()
    preferences["PrintScaling"] = "None"
    c._doc.Catalog.ViewerPreferences = preferences
    for entry in entries:
        _page(c, entry, spec)
    c.save()


def generate_targets(output_dir, spec=None):
    """Write PNGs, A4 PDFs, resolved config and an unfilled measurement template.

    Return a JSON-compatible manifest with relative filenames. Repeated calls with
    identical config yield identical artifacts. This does not certify a printer.
    """
    spec = resolve_spec(spec)
    output = Path(output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("use a new or empty target output directory to preserve existing artifacts")
    output.mkdir(parents=True, exist_ok=True)
    entries = [("board", name) for name in spec["boards"]]
    entries += [(group, m["id"]) for group in ("single_markers", "finger_markers") for m in spec[group]]
    artifacts, measurements = [], []
    for kind, key in entries:
        stem = f"board_{key}" if kind == "board" else f"marker_{key}"
        image = render_board(key, spec) if kind == "board" else render_marker(key, spec)
        if not cv2.imwrite(str(output / f"{stem}.png"), image):
            raise OSError("failed writing target preview")
        _pdf(output / f"{stem}.pdf", [(kind, key)], spec)
        expected = spec["boards"][key]["square_mm"] if kind == "board" else next(m["size_mm"] for m in spec[kind] if m["id"] == key)
        artifacts.append(dict(target=key, kind=kind, png=f"{stem}.png", pdf=f"{stem}.pdf"))
        measurements.append(dict(target=key, expected_mm=expected,
                                 measured_x_mm=None, measured_y_mm=None,
                                 squares_x=1, squares_y=1, tolerance_mm=None,
                                 status="not_measured"))
    _pdf(output / "ALL_A4_print.pdf", entries, spec)
    manifest = dict(artifacts=artifacts, combined_pdf="ALL_A4_print.pdf",
                    spec="targets_spec.json", measurements="print_measurements.json",
                    print_scale_percent=100, physical_size_authority="PDF vector geometry; verify by ruler",
                    png_role="raster preview; do not fit to page", measurement_status="not_measured")
    for name, data in [("targets_spec.json", spec), ("print_measurements.json", measurements), ("manifest.json", manifest)]:
        (output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest
