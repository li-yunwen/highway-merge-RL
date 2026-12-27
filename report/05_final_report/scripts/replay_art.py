"""Shared vector artwork for the Fig. 5 and merge sequence drawing scripts."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
UNITS = 65 / 3.5  # units per metre in task.py


def save(fig, dest, name, panels, dpi=172):
    """Lay out the plots in Matplotlib, then use Fig. 1's system Cairo renderer."""
    from matplotlib import pyplot as plt

    with tempfile.TemporaryDirectory() as folder:
        template = Path(folder) / "layout.svg"
        with plt.rc_context({"svg.fonttype": "path", "svg.hashsalt": name}):
            fig.savefig(template, metadata={"Date": None})
        plt.close(fig)
        subprocess.run(
            ["/usr/bin/python3", "-B", __file__, template, dest / name],
            input=json.dumps(panels, allow_nan=False), text=True, check=True,
        )
    subprocess.run(["mutool", "draw", "-q", "-r", str(dpi), "-o", dest / f"{name}.png",
                    dest / f"{name}.pdf"], check=True)


def scene(view, three_lanes, x0, span, cars, reference=None):
    from task import GOLD, car, road, route

    x, y, w, h = (float(view.get(k)) for k in ("x", "y", "width", "height"))
    scale = w / (span * UNITS)
    top = 5.25 if three_lanes else 1.75
    baseline = y + h/2 + (0 if three_lanes else -1.75 * UNITS * scale)
    start = max(-20, (-10 - x0) * UNITS)
    right = span * UNITS + 20
    outline = (f"M-20 {-top*UNITS}H{right}V97.5H{start}V32.5H-20Z"
               if start > -20 else f"M-20 {-top*UNITS}H{right}V97.5H-20Z")
    # Use Fig. 1's lane paint, anchoring the dashes to the road as the camera moves.
    separators = [(32.5, right)]
    if three_lanes:
        separators.append((-32.5, right))
    pavement = ET.fromstring(f'<g>{road(outline, separators)}</g>')
    for path, origin in zip(pavement.find("g"), (start, -20)):
        path.set("d", path.get("d").replace("M-20 ", f"M{origin} "))
        path.set("stroke-dashoffset", str((x0 * UNITS + origin) % 79))
    out = [f'<g transform="translate({x} {baseline}) scale({scale})">',
           ET.tostring(pavement, encoding="unicode")]
    if reference is not None:
        points = " ".join(f"{(u-x0)*UNITS},{-v*UNITS}" for u, v in reference)
        out.append(route("M" + points, GOLD, "14.5 13.7", 6))
    for symbol, u, lateral, angle, marked in cars:
        # The symbol origin is the center of the body. Simulation x,y are at mid-wheelbase.
        offset = (2.625 - 2.35) / 2 * UNITS
        out.append(f'<g transform="translate({(u-x0)*UNITS} {-lateral*UNITS}) '
                   f'rotate({-math.degrees(angle)}) translate({offset} 0)">')
        out.append(car(symbol, 0, 0))
        if marked:
            out.append('<circle cx="-3" cy="0" r="8" fill="black" stroke="white" stroke-width="2.5"/>')
        out.append('</g>')
    return ''.join(out) + '</g>'


def typeset(source):
    """Use the Times glyphs at the positions recorded in Matplotlib's SVG."""
    for group in source.iter(f"{{{SVG}}}g"):
        glyphs = group.findall(f"{{{SVG}}}use")
        if not glyphs or not glyphs[0].get(f"{{{XLINK}}}href", "").startswith("#TimesNewRoman"):
            continue
        group[:] = []
        current = None
        for glyph in glyphs:
            font, code = glyph.get(f"{{{XLINK}}}href").rsplit("-", 1)
            char = chr(int(code, 16))
            if char == " ":
                current = None
                continue
            if current != font:
                shift = glyph.get("transform", f'translate({glyph.get("x", 0)} 0)')
                run = ET.SubElement(group, f"{{{SVG}}}text", {
                    "transform": shift + " scale(1 -1)", "font-family": "Times New Roman",
                    "font-size": "100", "font-weight": "bold" if "Bold" in font else "normal",
                    "font-style": "italic" if "Italic" in font else "normal",
                })
                current = font
                run.text = ""
            run.text += char


def render(template, target, panels):
    import cairo
    from task import Rsvg

    ET.register_namespace("", SVG)
    ET.register_namespace("xlink", XLINK)
    source = ET.parse(template).getroot()
    defs = ET.parse(ASSETS / "Fig1_tasks.svg").getroot().find(f"{{{SVG}}}defs")
    source.insert(0, defs)
    _, _, width, height = map(float, source.get("viewBox").split())
    for i, (box, frame) in enumerate(panels):
        clip = ET.SubElement(defs, f"{{{SVG}}}clipPath", id=f"frame{i}")
        view = ET.SubElement(clip, f"{{{SVG}}}rect", dict(zip(("x", "y", "width", "height"),
                                                              (f"{v:.6f}" for v in box))))
        group = ET.SubElement(source, f"{{{SVG}}}g", {"clip-path": f"url(#frame{i})"})
        drawing = scene(view, target.name == "merge_sequences", *frame)
        group.append(ET.fromstring(f'<svg xmlns="{SVG}" xmlns:xlink="{XLINK}">{drawing}</svg>')[0])
    target.with_suffix(".svg").write_bytes(ET.tostring(source, encoding="utf-8"))
    target = target.with_suffix(".pdf")
    typeset(source)
    data = ET.tostring(source, encoding="utf-8")
    drawing = Rsvg.Handle.new_from_data(data)
    viewport = Rsvg.Rectangle()
    viewport.width, viewport.height = width, height
    with cairo.PDFSurface(str(target), width, height) as pdf:
        pdf.restrict_to_version(cairo.PDF_VERSION_1_5)
        pdf.set_metadata(cairo.PDF_METADATA_CREATE_DATE, "")
        drawing.render_document(cairo.Context(pdf), viewport)

    # Both plots have opaque white backgrounds. Keep transparency in the art
    # but omit the redundant page group when pdfLaTeX places both together.
    with tempfile.TemporaryDirectory() as folder:
        js = Path(folder) / "page.js"
        js.write_text('var doc = new PDFDocument(scriptArgs[0]);\n'
                      'doc.findPage(0).delete("Group");\n'
                      'doc.save(scriptArgs[1], "garbage=deduplicate,compress");\n')
        clean = Path(folder) / target.name
        subprocess.run(["mutool", "run", js, target, clean], check=True)
        target.write_bytes(clean.read_bytes())


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]), json.load(sys.stdin))
