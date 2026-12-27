"""Draw both driving tasks in Fig. 1, including the paired runs on road 1782."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import cairo
import gi

gi.require_version("Rsvg", "2.0")
from gi.repository import Rsvg

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
SLIDE = REPORT.parent / "04_final_ppt/assets/On_Ramp_Gap_Cubic_Path.svg"
SVG = "http://www.w3.org/2000/svg"
WIDTH, HEIGHT = 1230, 737
COLUMN = 252  # Final width in IEEEtran points.
RAMP_START = 137
START, CROSSING = 157, 985
GOLD, BLUE = "#ffca65", "#79d5ff"
INK, LINE = "#101923", "#253746"
XG = '<tspan font-style="italic">x<tspan dy="9" font-size="75%">g</tspan></tspan>'


def vehicle_symbols(source):
    """Copy only the vector car bodies and their paint gradients from the slide artwork."""
    ET.register_namespace("", SVG)
    art = ET.parse(source).getroot()
    defs = art.find(f"{{{SVG}}}defs")
    symbols = []
    for name, prefix in [
        ("ego", "car617"),
        ("teal", "car204"),
        ("steel", "car1019"),
        ("white", "car2407"),
    ]:
        car = art.find(f"{{{SVG}}}g/*[@fill='url(#{prefix}_body)']/..")
        car.attrib = {"id": name}
        symbols.extend(item for item in defs if item.get("id", "").startswith(prefix + "_"))
        symbols.append(car)
    return "\n".join(ET.tostring(item, encoding="unicode") for item in symbols)


def car(name, x, y, opacity=1):
    return (
        f'<use xlink:href="#{name}" transform="translate({x} {y}) scale(.231)" '
        f'opacity="{opacity}"/>'
    )


def label(x, y, text, anchor="middle", color=INK, bold=False, size=40):
    weight = "bold" if bold else "normal"
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
        f'fill="{color}" font-size="{size}" font-weight="{weight}">{text}</text>'
    )


def road(outline, separators):
    markings = "".join(f'<path d="M-20 {y}H{end}"/>' for y, end in separators)
    return f"""
    <path d="{outline}" stroke="#818b92" stroke-width="8" fill="none"/>
    <path d="{outline}" fill="url(#asphalt)" stroke="white" stroke-width="3"/>
    <g stroke="#f3f5f5" stroke-width="2.5" stroke-dasharray="42 37">{markings}</g>"""


def dimension(left, right, y, gap, text):
    middle = (left + right) / 2
    return f"""
    <path d="M{left} {y}H{middle - gap} M{right} {y}H{middle + gap}" stroke="{LINE}" stroke-width="2.5"/>
    <path d="M{left} {y}l18 -7v14Z M{right} {y}l-18 -7v14Z" fill="{LINE}"/>
    {label(middle, y + 13, text) if text else ""}"""


def interval(left, right, y, variable, minimum):
    # This Times New Roman release has no ∈ glyph. Draw the mathematical relation
    # as a small vector between the variable and its interval.
    middle = (left + right) / 2
    gap = 169 if variable == XG else 164
    cx = middle + gap - 250
    return f"""
    {dimension(left, right, y, gap, None)}
    {label(middle - 115, y + 13, variable, "end", size=43)}
    <path transform="translate({cx} {y - 1})" d="M11 -12H1a12 12 0 0 0 0 24H11M-11 0H11"
          stroke="{INK}" stroke-width="3.4" fill="none" aria-label="∈"/>
    {label(cx + 27, y + 13, f"[{minimum}, 150] m", "start", size=43)}"""


def route(d, color, dash="none", width=7):
    return f"""
    <g fill="none" stroke-dasharray="{dash}" stroke-linecap="round" stroke-linejoin="round">
      <path d="{d}" stroke="#152532" stroke-width="{width + 3}"/>
      <path d="{d}" stroke="{color}" stroke-width="{width}"/>
    </g>"""


def single_ramp():
    traffic = [
        ("teal", 88, 96),
        ("steel", 436, 96),
        ("white", 887, 96),
        ("steel", 264, 161),
        ("white", 1161, 161),
    ]
    merge = f"M{RAMP_START + 10} 225C329 225 413 161 579 161"
    return f"""
    <g id="single-ramp">
      {label(4, 42, "(a) Single-ramp merging", "start", bold=True, size=47.5)}
      {label(1222, 41, "Evaluated at each step", "end", LINE, size=44)}
      {road("M-20 62H1250V194.5H1058L754 259H-20Z", [(128.5, 1230), (193, 1052)])}
      {"".join(car(*v) for v in traffic)}
      {route(merge, GOLD, "14.5 13.7", 6)}
      <path d="M571 152L595 161L571 170L575 161Z" fill="{GOLD}" stroke="{INK}"/>
      {car("ego", RAMP_START, 225)}
      {car("ego", 657, 161, 0.56)}
      <rect x="610" y="140" width="93" height="41" fill="{GOLD}" fill-opacity=".15"
            stroke="{GOLD}" stroke-width="3.5"/>
      {label(723, 174, 'Fully inside, |<tspan font-style="italic">ψ</tspan>| &lt; 5°', "start", "white", True)}
      <path d="M{RAMP_START} 263V330 M754 262V287 M1058 197V330" stroke="{LINE}" stroke-width="2.4"/>
      {label(64, 328, '<tspan font-style="italic">x</tspan> = 0', size=42)}
      {label(1087, 243, '<tspan font-style="italic">E</tspan>', size=45)}
      {dimension(754, 1058, 274, 104, "20 m taper")}
      {interval(RAMP_START, 1058, 315, '<tspan font-style="italic">E</tspan>', 50)}
    </g>"""


def trajectory(points, goal_x):
    # Map the saved positions in metres to the drawing. The two axes use different scales.
    return "M" + " ".join(
        f"{START + x * (CROSSING - START) / goal_x:.2f},{576 - y * 65 / 3.5:.2f}"
        for x, y, _ in points
    )


def goal_conditioned():
    pair = json.loads((HERE / "road1782.json").read_text())
    goal_x = pair["goal_x"]
    return f"""
    <g id="goal-conditioned">
      {label(4, 392, "(b) Goal-conditioned driving", "start", bold=True, size=47.5)}
      {label(1222, 392, "Evaluated at first crossing of " + XG, "end", LINE, size=44)}
      {road("M-20 413H608L853 478H1250V609H853L608 674H-20Z", [(479, 853), (543.5, 1230), (608, 853)])}
      {label(CROSSING, 446, "Goal line", size=42)}
      <path d="M{CROSSING} 456V474" stroke="{LINE}" stroke-width="2.5"/>
      <path d="M{CROSSING} 478V610" stroke="white" stroke-width="4.5"/>
      {car("steel", 343, 511)}
      {car("teal", 299, 576)}
      {car("white", 568, 576)}
      {route(trajectory(pair["Left"], goal_x), BLUE)}
      {route(trajectory(pair["Right"], goal_x), GOLD, "19.3 14")}
      <path d="M911 501L940 512L911 523L916 512Z" fill="{BLUE}" stroke="{INK}"/>
      <path d="M911 564L940 575L911 586L916 575Z" fill="{GOLD}" stroke="{INK}"/>
      {label(12, 459, "Start", "start", "white", True)}
      {car("ego", START, 446)}
      {"".join(car("ego", START, y, 0.52) for y in (511, 576, 641))}
      <path d="M211 490H223V661H211 M223 641H241" fill="none" stroke="white" stroke-width="2.5"/>
      {label(251, 654, "Alternative starts", "start", "white")}
      <g stroke="{INK}" stroke-width="1.5">
        <circle cx="{CROSSING}" cy="511" r="13.5" fill="{BLUE}"/>
        <rect x="{CROSSING - 12.5}" y="563.5" width="25" height="25" fill="{GOLD}"/>
      </g>
      <g fill="#36434e">
        <circle cx="{CROSSING}" cy="511" r="6.3"/>
        <rect x="{CROSSING - 5.5}" y="570.5" width="11" height="11"/>
      </g>
      {label(1114, 525, "Left lane", color=BLUE, bold=True, size=42)}
      {label(1114, 590, "Right lane", color=GOLD, bold=True, size=42)}
      <path d="M{START} 678V715 M{CROSSING} 613V715"
            stroke="{LINE}" stroke-width="2.5"/>
      {label(74, 715, '<tspan font-style="italic">x</tspan> = 0', size=42)}
      {interval(START, CROSSING, 702, XG, 80)}
    </g>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPORT / "build/figures")
    parser.add_argument(
        "--from-slides", action="store_true", help="Read vehicle artwork from the original slide"
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source = SLIDE if args.from_slides else REPORT / "assets/merge_task.svg"
    data = f"""<svg xmlns="{SVG}" xmlns:xlink="http://www.w3.org/1999/xlink"
        width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}"
        font-family="Times New Roman">
    <title>Highway merging and goal-conditioned driving</title>
    <desc>A merge is checked at every step. On road 1782 the same upper-ramp start leads
    to different lanes for the two goal commands at the goal line.</desc>
    <defs>
      <linearGradient id="asphalt" x1="0" y1="0" x2="0" y2="1">
        <stop stop-color="#454c53"/><stop offset=".42" stop-color="#49515a"/>
        <stop offset="1" stop-color="#424952"/>
      </linearGradient>
      {vehicle_symbols(source)}
    </defs>
    {single_ramp()}
    {goal_conditioned()}
    </svg>""".encode()
    (args.out_dir / "Fig1_tasks.svg").write_bytes(data)
    drawing = Rsvg.Handle.new_from_data(data)
    viewport = Rsvg.Rectangle()
    viewport.width, viewport.height = COLUMN, COLUMN * HEIGHT / WIDTH
    output = args.out_dir / "Fig1_tasks.pdf"
    with cairo.PDFSurface(str(output), viewport.width, viewport.height) as surface:
        surface.restrict_to_version(cairo.PDF_VERSION_1_5)
        surface.set_metadata(
            cairo.PDF_METADATA_TITLE, "Highway merging and goal-conditioned driving"
        )
        surface.set_metadata(cairo.PDF_METADATA_CREATE_DATE, "")
        drawing.render_document(cairo.Context(surface), viewport)


if __name__ == "__main__":
    main()
