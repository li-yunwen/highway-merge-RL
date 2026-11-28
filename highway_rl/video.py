"""Render recorded simulator states to a readable MP4; no prerecorded motion."""

import argparse
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".uv-cache/matplotlib"))

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from highway_rl.env import ACTION_NAMES, load_assets

WIDTH, HEIGHT, FPS = 1600, 1000, 10
BG = "#0c1424"
TEXT = "#f0f5ff"
MUTED = "#a6b6ce"
GREEN = "#53e0b0"
ORANGE = "#ffb28b"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def text(draw, xy, value, size=24, fill=TEXT, bold=False):
    draw.text(xy, str(value), font=font(size, bold), fill=fill)


def base(title, subtitle):
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    text(draw, (48, 30), title, 42, bold=True)
    text(draw, (50, 92), subtitle, 22, MUTED)
    return image


def at_time(episode, t):
    frames = episode["frames"]
    if t >= frames[-1]["time"]:
        return frames[-1]
    index = max(0, next((i - 1 for i, f in enumerate(frames) if f["time"] > t), len(frames) - 1))
    a, b = frames[index], frames[min(index + 1, len(frames) - 1)]
    alpha = (t - a["time"]) / max(1e-9, b["time"] - a["time"])
    return {**b, "time": t, "outcome": "running",
            "states": (np.array(a["states"]) * (1 - alpha) + np.array(b["states"]) * alpha).tolist()}


def road_panel(image, y, title, episode, t, color, height=310):
    panel = Image.new("RGB", (1504, height), "#142138")
    draw = ImageDraw.Draw(panel)
    state = at_time(episode, t)
    ego = state["states"][0]
    text(draw, (22, 12), title, 26, bold=True)
    outcome = state["outcome"]
    status = {"success": "MERGED SAFELY", "collision": "COLLISION", "offroad": "LEFT ROAD", "timeout": "TIMEOUT"}.get(outcome, "DRIVING")
    text(draw, (1130, 14), status, 23, GREEN if outcome == "success" else ORANGE if outcome != "running" else MUTED, True)
    scale = 24
    origin_x = ego[0] - 18
    center_y = 7.2
    screen_y = 173

    def screen(x, world_y):
        return ((x - origin_x) * scale, screen_y - (world_y - center_y) * scale)

    lanes, _, models = load_assets()
    for i, lane in enumerate(lanes):
        polygon = np.vstack((lane.left_vertices, lane.right_vertices[::-1]))
        draw.polygon([screen(*point) for point in polygon], fill="#273950" if i == 0 else "#19453f")
        for boundary in (lane.left_vertices, lane.right_vertices):
            draw.line([screen(*point) for point in boundary], fill="#8597ae", width=3)
        # Target lane indicated by a colored stripe and label, never a hidden controller.
    for x in np.arange(origin_x - 5, origin_x + 70, 8):
        lane = lanes[0]
        boundary_y = float(np.interp(x, lane.right_vertices[:, 0], lane.right_vertices[:, 1]))
        draw.line([screen(x, boundary_y), screen(x + 4, boundary_y)], fill="#b3c2d4", width=3)
    trail = [frame["states"][0][:2] for frame in episode["frames"] if frame["time"] <= t]
    if len(trail) > 1:
        draw.line([screen(*point) for point in trail], fill=color, width=4)
    for index, car in enumerate(state["states"]):
        x, world_y, heading, speed = car
        # Use each original vehicle's actual footprint, translated and rotated.
        local = np.asarray(models[index].model_geometry.outline_as_polygon.exterior.coords)
        rotation = np.array([[math.cos(heading), -math.sin(heading)], [math.sin(heading), math.cos(heading)]])
        polygon = local @ rotation.T + [x, world_y]
        draw.polygon([screen(*point) for point in polygon], fill=color if index == 0 else "#9aabc1", outline="#eff6ff", width=2)
        cx, cy = screen(x, world_y)
        draw.line([(cx + math.cos(heading) * 9, cy - math.sin(heading) * 9),
                   (cx + math.cos(heading) * 40, cy - math.sin(heading) * 40)], fill="#101a2a", width=4)
        text(draw, (cx - 35, cy - 57), "EGO" if index == 0 else f"T{index}", 18, color if index == 0 else MUTED, True)
    draw.rectangle((0, height - 45, 1504, height), fill="#101b2f")
    text(draw, (22, height - 35), f"t = {state['time']:.1f} s     speed = {ego[3]:.1f} m/s", 21)
    action = ACTION_NAMES[state["action"]]
    if state["committed"]:
        action = f"merge committed / {('brake', 'coast', 'accelerate')[state['action'] % 3]}"
    text(draw, (630, height - 35), f"DQN decision: {action}", 21, color)
    image.paste(panel, (48, y))


def add_hold(writer, image, seconds):
    frame = np.asarray(image)
    for _ in range(round(seconds * FPS)):
        writer.append_data(frame)


def plot_learning(output):
    with (output / "learning_curve.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    ax.plot([int(row["steps"]) for row in rows], [100 * float(row["success_rate"]) for row in rows], "o-", color="#087f6c")
    ax.set(xlabel="Training decisions", ylabel="Validation success (%)", ylim=(-2, 102),
           title="Basic DQN: learning to merge on the ZAM road")
    ax.grid(alpha=0.2)
    fig.savefig(output / "learning_curve.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/basic_dqn"))
    parser.add_argument("--gap-output", type=Path, default=Path("outputs/basic_dqn_initial"))
    args = parser.parse_args()
    output = args.output
    metrics = json.loads((output / "metrics.json").read_text())
    episodes = json.loads((output / "demo_rollouts.json").read_text())
    gap_metrics = json.loads((args.gap_output / "metrics.json").read_text())
    gap_episodes = json.loads((args.gap_output / "demo_rollouts.json").read_text())
    plot_learning(output)
    plot_learning(args.gap_output)
    destination = output / "rl_merge_demo.mp4"
    with imageio.get_writer(destination, fps=FPS, codec="libx264", quality=8,
                            macro_block_size=8, ffmpeg_params=["-movflags", "+faststart"]) as writer:
        intro = base("Can a basic RL policy learn to merge?", "DQN proof of concept | two task variants, two checkpoints")
        draw = ImageDraw.Draw(intro)
        for y, heading, detail in ((230, "Learned decisions", "Wait or merge; brake, coast, or accelerate. Six discrete actions."),
                                   (390, "Original road and vehicle dynamics", "ZAM map + dg-commons bicycle model; simple reactive IDM traffic."),
                                   (550, "A fair before / after check", "Same held-out traffic seed. Each task variant has 100 test episodes.")):
            text(draw, (70, y), heading, 32, GREEN, True)
            text(draw, (70, y + 57), detail, 24, MUTED)
        text(draw, (70, 800), "Basic DQN trained on an NVIDIA RTX 3070; geometric lane tracking.", 26)
        text(draw, (70, 858), "A geometric lane tracker executes the learned decisions. PID baseline untouched.", 23, MUTED)
        add_hold(writer, intro, 3)

        original = episodes["original"]
        for t in np.arange(0, original["time"] + 1.5, 1 / FPS):
            frame = base("1 / Original ZAM initial scene", "Validation scene | original geometry and starting states; custom step loop and reactive traffic")
            road_panel(frame, 230, "Mixed-traffic DQN checkpoint", original, float(t), GREEN, height=400)
            draw = ImageDraw.Draw(frame)
            text(draw, (68, 695), "Green car: the learned policy controls merge timing and acceleration.", 27)
            text(draw, (68, 752), "Green lane: the goal. Grey vehicles react to nearby traffic.", 25, MUTED)
            text(draw, (68, 847), "Success requires staying centered and aligned for 1 second without collision.", 24, MUTED)
            writer.append_data(np.asarray(frame))

        duration = max(gap_episodes["trained"]["time"], gap_episodes["untrained"]["time"])
        for t in np.arange(0, duration + 1.5, 1 / FPS):
            frame = base("2 / Same traffic, before and after learning", f"Close-gap task, seed {gap_metrics['demo_seed']} | a different checkpoint from chapter 1")
            road_panel(frame, 165, "Untrained network", gap_episodes["untrained"], float(t), ORANGE)
            road_panel(frame, 510, "Gap-task DQN checkpoint", gap_episodes["trained"], float(t), GREEN)
            draw = ImageDraw.Draw(frame)
            text(draw, (55, 855), "Only the policy weights change between these two runs.", 26)
            text(draw, (55, 905), "Illustration: first test seed with trained success and untrained failure; all test seeds counted below.", 21, MUTED)
            writer.append_data(np.asarray(frame))

        final = base("3 / Results on two task variants", "100 held-out episodes per variant | different checkpoints and test sets | selection uses validation")
        draw = ImageDraw.Draw(final)
        for x, value in ((65, "Task / policy"), (870, "Success"), (1170, "Collisions")):
            text(draw, (x, 205), value, 25, MUTED)
        rows = [("Close-gap / trained DQN", gap_metrics["reports"]["trained_dqn"], GREEN),
                ("Close-gap / untrained", gap_metrics["reports"]["untrained_dqn"], ORANGE),
                ("Mixed traffic / trained DQN", metrics["reports"]["trained_dqn"], GREEN),
                ("Mixed traffic / untrained", metrics["reports"]["untrained_dqn"], ORANGE)]
        for i, (label, result, color) in enumerate(rows):
            y = 275 + i * 90
            text(draw, (65, y), label, 29, color, True)
            text(draw, (910, y), f"{100 * result['success_rate']:.0f}%", 35, color, True)
            text(draw, (1220, y), f"{100 * result['collision_rate']:.0f}%", 35, color, True)
        text(draw, (65, 705), "RL shows potential; one robust policy for every case is still future work.", 26, GREEN, True)
        text(draw, (65, 765), "Two checkpoints, one map and training seed; simple traffic; no occlusion.", 24, MUTED)
        text(draw, (65, 820), "Original starting scene succeeds with the mixed-traffic checkpoint.", 24, MUTED)
        text(draw, (65, 875), "Failures are included in the test results. Full exercise evaluation remains to be done.", 23, MUTED)
        add_hold(writer, final, 7)
        final.save(output / "results.png")
    print(f"MP4 written: {destination}", flush=True)


if __name__ == "__main__":
    main()
