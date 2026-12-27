"""Eight synchronized replays from the held-out 94M mixed-traffic evaluation.

From Highway: python3 -B report/05_final_report/scripts/goal_sequences.py --out-dir report/05_final_report/assets
"""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[3]
SEED = 1925
COLUMNS = ("Lower ramp", "Right lane", "Left lane", "Upper ramp")
ROWS = ("Left", "Right")
PHASES = ("0", "T/3", "2T/3", "T")
ALPHA = (0.40, 0.60, 0.80, 1.00)
XMIN, EXTRA = -23, 13  # common camera in metres, ending EXTRA metres beyond the goal


def replay():
    """Run in the project environment. Match the evaluation batch and RNG."""
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT))
    from highway_rl.rl.goal_conditioned import config
    from highway_rl.rl.goal_conditioned.replay import actor, drive
    from highway_rl.rl.goal_conditioned.scenarios import environment, inputs
    from highway_rl.simulation.geometry import OFFSET

    torch.set_num_threads(1)
    base = SEED // config.CHUNK * config.CHUNK
    scenario = inputs(base)
    cfg, tape = scenario[2]
    tape = tape.transpose(0, 1)
    model = actor(94, "mixed")
    env = environment(base, 2, scenario)
    dest = config.MIXED / "heldout_94m"
    first = (SEED - base) * 8
    cases = slice(first, first + 8)
    goal = env.goal_x[first].item()
    # Reset may redraw a queue when the initial ego overlaps a car. Check actual
    # positions, driver parameters, braking schedules and arrival draws after reset.
    for field in (cfg, tape, env.goal_x, env.count, *env._fields()):
        assert torch.equal(field[cases], field[first].expand_as(field[cases]))
    assert torch.equal(env.ego[:, cases][:, ::2], env.ego[:, cases][:, 1::2])

    ego, traffic = [], []
    def record(e, a, rate):
        ego.append(e.ego.T[cases].clone())
        traffic.append(torch.where(e.slot < e.count[cases], e.x[cases], torch.nan))

    with torch.inference_mode():
        drive(env, model, record)
    ego, traffic = torch.stack(ego).numpy(), torch.stack(traffic).numpy()

    with config.mixed_dense_table(94, "heldout").open() as f:
        dense = (r for r in csv.DictReader(f) if r["density"] == config.DENSITIES[2])
        records = {(r["origin"], r["target"]): (i, r) for i, r in enumerate(dense)
                   if int(r["road"]) == SEED}
    panels = []
    with np.load(dest / "dense.npz") as saved:
        for target in ROWS:
            for origin in COLUMNS:
                i, record = records[origin, target]
                k = 2 * config.STARTS.index(origin) + config.TARGETS.index(target)
                n = int(env.tick[first + k])
                path = ego[:n + 1, k]
                assert config.STATUS[int(env.status[first + k])] == record["status"] == "success"
                assert n / 10 == float(record["seconds"]) and goal == float(record["goal_x"])
                assert path[-2, 0] < goal <= path[-1, 0]
                np.testing.assert_array_equal(path.astype("float32"), saved[str(i)])

                frames = []
                for third in range(4):
                    # A queue slot keeps its vehicle ID. Interpolate each slot at
                    # the same fractional tick as ego, before cropping the road.
                    t, remainder = divmod(n * third, 3)

                    def sample(states):
                        if not remainder:
                            return states[t, k]
                        return states[t, k] + (states[t + 1, k] - states[t, k]) * (remainder / 3)

                    x, y, psi = sample(ego)[:3]
                    cars = [("ego", x, y, psi)]
                    positions = sample(traffic)
                    for lane, slot in np.argwhere((positions > XMIN - 5) & (positions < goal + EXTRA + 5)):
                        cars.append((f"{config.TARGETS[lane]}-{slot}", positions[lane, slot], lane * 3.5, 0.))
                    frames.append(cars)
                panels.append(dict(origin=origin, target=target, seconds=n/10,
                                   path=path[:, :2].tolist(), frames=frames))
    return dict(entry=env.entry[first].item(), goal=goal, offset=OFFSET, panels=panels)


# Six drawing units per TeX point, with 8 pt type at IEEEtran's full text width.
WIDTH, HEIGHT = 516 * 6, 656
SIDE, GAP, TOP, STEP = 268, 35, 80, 255
PANEL = (WIDTH - SIDE - 3 * GAP) / 4
LANE = 41
T = '<tspan font-style="italic">T</tspan>'


def panel_origin(i):
    return SIDE + (i % 4) * (PANEL + GAP), TOP + (i // 4) * STEP


def artwork(data):
    from task import label, road, route, GOLD, INK

    def text(x, y, string, bold=False, anchor="middle"):
        return label(x, y, string, color="black", bold=bold, size=48, anchor=anchor)

    sx = PANEL / (data["goal"] + EXTRA - XMIN)
    sy = LANE / 3.5

    def project(x, y):
        return (x - XMIN) * sx, (8.75 - y) * sy

    start, begin, end, line = (project(u, 0)[0] for u in
                              (-10, data["entry"] - 20, data["entry"], data["goal"]))
    outline = (f'M-20 {LANE}H{start}V0H{begin}L{end} {LANE}H{PANEL+20}V{3*LANE}'
               f'H{end}L{begin} {4*LANE}H{start}V{3*LANE}H-20Z')
    asphalt = road(outline, [(2*LANE, PANEL+20)])
    asphalt += (f'<path d="M{start} {LANE}H{end}M{start} {3*LANE}H{end}" '
                'stroke="#f3f5f5" stroke-width="2.5" stroke-dasharray="42 37"/>')
    pavement, traffic, markings, ego = [], [], [], []
    for i, title in enumerate(COLUMNS):
        pavement.append(text(panel_origin(i)[0] + PANEL/2, 50, title, True))
    for i, title in enumerate(ROWS):
        pavement.append(text(SIDE/2-9, TOP + i * STEP + 2*LANE + 15, title + " goal", True))

    for i, panel in enumerate(data["panels"]):
        left, top = panel_origin(i)
        group = f'<g transform="translate({left} {top})">'
        pavement.extend([group, f'<title>{panel["origin"]} to {panel["target"].lower()} lane</title>',
                         '<g clip-path="url(#window)">', asphalt, '</g>',
                         text(PANEL/2, 4*LANE + 52, T + f' = {panel["seconds"]:.1f} s'), '</g>'])
        for alpha, frame in zip(ALPHA, panel["frames"]):
            for name, x, y, psi in frame:
                # The sprite is centered on the body, while the simulator tracks
                # mid-wheelbase. Project its rotated center and heading together.
                c, s = math.cos(psi), math.sin(psi)
                u, v = project(x + data["offset"] * c, y + data["offset"] * s)
                angle = -math.atan2(sy*s, sx*c)
                layer, paint = (ego, "ego") if name == "ego" else (traffic, "white")
                layer.append((i, paint, u, v, angle, alpha, .49))

        markings.append(group)
        markings.append(f'<path d="M{line} {LANE-16}v16M{line} {3*LANE}v16" stroke="black" stroke-width="4"/>'
                        f'<path d="M{line} {LANE}v{2*LANE}" stroke="white" stroke-width="5"/>')
        points = [project(*xy) for xy in panel["path"]]
        markings.append(route("M" + " ".join(f"{u:.2f},{v:.2f}" for u, v in points), GOLD, width=5))
        mid = len(points) // 2
        (x, y), (u, v) = points[mid:mid+2]
        angle = math.degrees(math.atan2(v-y, u-x))
        markings.append(f'<path d="M-12 -10L14 0 -12 10 -7 0Z" fill="{GOLD}" stroke="{INK}" '
                        f'stroke-width="1.6" transform="translate({x} {y}) rotate({angle})"/>')
        cy = (1.5 + i // 4) * LANE
        for color, weight in ((INK, 10), (GOLD, 7)):
            markings.append(f'<path d="M{PANEL-31} {cy-12}l17 12 -17 12" stroke="{color}" '
                            f'stroke-width="{weight}" fill="none"/>')
        markings.append('</g>')

    y = HEIGHT - 35
    pavement.append(text(287, y + 15, "Snapshot time", True))
    for j, (alpha, phase) in enumerate(zip(ALPHA, PHASES)):
        x = 538 + j * 370
        ego.append((None, "ego", x, y, 0, alpha, .98))
        ego.append((None, "white", x + 99, y, 0, alpha, .98))
        pavement.append(text(x + 174, y + 15, phase.replace("T", T), anchor="start"))
    pavement.append(text(2150, y + 15, "Driving direction"))
    pavement.append(f'<path d="M2348 {y}h151m-26 -15 26 15 -26 15" stroke="black" stroke-width="5" fill="none"/>')
    for color, weight in ((INK, 12), (GOLD, 8)):
        pavement.append(f'<path d="M2618 {y-17}l24 17 -24 17" stroke="{color}" stroke-width="{weight}" fill="none"/>')
    pavement.append(text(2793, y + 15, "Target lane"))
    return "".join(pavement), traffic, "".join(markings), ego


def render(data, dest):
    from task import Rsvg, cairo, car

    defs = (SCRIPT.parents[1] / "assets/Fig1_tasks.svg").read_text().split("<defs>")[1].split("</defs>")[0]
    defs += f'<clipPath id="window"><rect x="0" y="-6" width="{PANEL}" height="{4*LANE+12}"/></clipPath>'

    def svg(body, w=WIDTH, h=HEIGHT):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'width="{w/6}pt" height="{h/6}pt" viewBox="0 0 {w} {h}" font-family="Times New Roman">'
                f'<defs>{defs}</defs>{body}</svg>').encode()

    def vehicles(items):
        for i, paint, x, y, angle, alpha, scale in items:
            if i is not None:
                l, t = panel_origin(i)
                yield f'<g transform="translate({l} {t})" clip-path="url(#window)">'
            yield (f'<g transform="translate({x:.3f} {y:.3f}) rotate({math.degrees(angle):.3f}) scale({scale})">'
                   f'{car(paint, 0, 0, alpha)}</g>')
            if i is not None:
                yield '</g>'

    base, traffic, paths, ego = artwork(data)
    title = (f'<title>Eight successful trips on held-out dense road {SEED}</title>'
             '<desc>Columns show starting lanes. Rows show requested lanes. The orange ego follows '
             'the gold path from left to right. Opacity increases with time for all vehicles.</desc>')
    body = title + base + "".join(vehicles(traffic)) + paths + "".join(vehicles(ego))
    (dest / "goal_sequences.svg").write_bytes(svg(body))

    # Reuse two vector forms in the PDF. Drawing every instance independently
    # would replicate thousands of gradients and transparency groups.
    def draw(ctx, body, w=WIDTH, h=HEIGHT):
        view = Rsvg.Rectangle()
        view.width, view.height = w, h
        Rsvg.Handle.new_from_data(svg(body, w, h)).render_document(ctx, view)

    sprites = {}
    for name in ("ego", "white"):
        surface = cairo.RecordingSurface(cairo.CONTENT_COLOR_ALPHA, (0, 0, 108, 56))
        draw(cairo.Context(surface), car(name, 54, 28), 108, 56)
        sprites[name] = surface
    unit = 72 / 72.27 / 6
    with cairo.PDFSurface(str(dest / "goal_sequences.pdf"), WIDTH * unit, HEIGHT * unit) as pdf:
        pdf.restrict_to_version(cairo.PDF_VERSION_1_5)
        pdf.set_metadata(cairo.PDF_METADATA_CREATE_DATE, "")
        pdf.set_metadata(cairo.PDF_METADATA_TITLE, f"Goal-conditioned A2C on held-out dense road {SEED}")
        ctx = cairo.Context(pdf)
        ctx.scale(unit, unit)
        for layer, cars in ((base, traffic), (paths, ego)):
            draw(ctx, layer)
            for i, paint, x, y, angle, alpha, scale in cars:
                ctx.save()
                if i is not None:
                    ctx.translate(*panel_origin(i))
                    ctx.rectangle(0, -6, PANEL, 4*LANE + 12)
                    ctx.clip()
                ctx.translate(x, y)
                ctx.rotate(angle)
                ctx.scale(scale, scale)
                ctx.set_source_surface(sprites[paint], -54, -28)
                ctx.paint_with_alpha(alpha)
                ctx.restore()

    with (dest / "goal_sequences.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("road", "origin", "target", "goal_x_m", "completion_s", "phase",
                         "time_s", "opacity", "vehicle", "x_m", "y_m", "heading_rad"))
        for p in data["panels"]:
            for j, frame in enumerate(p["frames"]):
                for car in frame:
                    writer.writerow((SEED, p["origin"], p["target"], data["goal"], p["seconds"],
                                     PHASES[j], p["seconds"] * j / 3, ALPHA[j], *car))


if __name__ == "__main__":
    if sys.argv[1:] == ["--replay"]:
        import torch
        with torch.inference_mode():
            print(json.dumps(replay(), allow_nan=False))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--out-dir", type=Path, default=SCRIPT.parents[1] / "build/figures")
        out = parser.parse_args().out_dir
        out.mkdir(parents=True, exist_ok=True)
        result = subprocess.check_output([ROOT / ".venv/bin/python", "-B", SCRIPT, "--replay"], cwd=ROOT)
        data = json.loads(result)
        render(data, out)
        print(f"Verified all eight held-out trajectories on road {SEED}, x_g = {data['goal']:.3f} m.")
        for p in data["panels"]:
            print(f'{p["origin"]:10}  {p["target"]:5}  {p["seconds"]:4.1f} s')
