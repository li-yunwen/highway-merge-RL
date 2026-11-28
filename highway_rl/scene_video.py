"""Render every nominal scene, including collisions, using frozen rollouts."""

import argparse
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point

from highway_rl.env import ACTION_NAMES
from highway_rl.video import BG, GREEN, MUTED, ORANGE, TEXT, add_hold, at_time, base, text

CYAN = "#73ceff"
FPS = 10
PLAYBACK_SPEED = 0.75
NAMES = {"level1_scene1": "ZAM / known basic case", "level1_scene2": "US101 / new basic case",
         "level2_scene1": "US101 / dense traffic", "level2_scene2": "Madrid / dense traffic",
         "level3_scene1": "US101 / challenging merge"}


def panel(canvas, y, episode, metadata, title, color, t):
    image = Image.new("RGB", (1504, 320), "#142138")
    draw = ImageDraw.Draw(image)
    frame = at_time(episode, t)
    ego = frame["states"][0]
    initial = episode["frames"][0]["states"][0]
    heading = initial[2]
    tangent = np.array([math.cos(heading), math.sin(heading)])
    normal = np.array([-tangent[1], tangent[0]])
    goal = LineString(metadata["goal_centerline"])
    projection = goal.interpolate(goal.project(Point(initial[:2])))
    center = (np.array(initial[:2]) + [projection.x, projection.y]) / 2
    # Follow longitudinal progress while keeping lateral road motion visible.
    camera = center + tangent * float((np.array(ego[:2]) - initial[:2]) @ tangent)
    scale = 18

    def screen(xy):
        relative = np.asarray(xy) - camera
        return (410 + float(relative @ tangent) * scale, 180 - float(relative @ normal) * scale)

    for lane in metadata["lane_polygons"]:
        points = [screen(point) for point in lane["polygon"]]
        draw.polygon(points, fill="#19453f" if lane["id"] in metadata["goal_path_lanelets"] else "#273950")
        draw.line(points + [points[0]], fill="#7b8da5", width=2)
    trail = [screen(f["states"][0][:2]) for f in episode["frames"] if f["time"] <= t]
    if len(trail) > 1:
        draw.line(trail, fill=color, width=4)
    for index, state in enumerate(frame["states"]):
        x, world_y, psi, _ = state
        local = np.asarray(metadata["footprints"][index])
        rotation = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]])
        polygon = local @ rotation.T + [x, world_y]
        outline = CYAN if index in metadata["policy_slots"] else "#ebf1fb"
        draw.polygon([screen(point) for point in polygon], fill=color if index == 0 else "#96a7bd", outline=outline, width=2)
        cx, cy = screen([x, world_y])
        text(draw, (cx - 30, cy - 43), "EGO" if index == 0 else f"P{metadata['player_indices'][index]}", 16,
             color if index == 0 else MUTED, True)
    draw.rectangle((0, 0, 1504, 50), fill="#142138")
    text(draw, (18, 12), title, 24, color, True)
    labels = {"success": "SUCCESS", "collision": "COLLISION", "offroad": "OFF ROAD", "timeout": "TIMEOUT", "running": "DRIVING"}
    text(draw, (1210, 12), labels[frame["outcome"]], 23,
         GREEN if frame["outcome"] == "success" else ORANGE if frame["outcome"] != "running" else MUTED, True)
    draw.rectangle((0, 278, 1504, 320), fill="#101b2f")
    text(draw, (18, 287), f"t = {frame['time']:.1f} s  |  speed {ego[3]:.1f} m/s", 20)
    action = ACTION_NAMES[frame["action"]]
    if frame["committed"]:
        action = "merge committed / " + ("brake", "coast", "accelerate")[frame["action"] % 3]
    text(draw, (655, 287), action, 20, color)
    canvas.paste(image, (48, y))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/more_scenes"))
    args = parser.parse_args()
    clips = json.loads((args.output / "nominal_rollouts.json").read_text())
    metrics = json.loads((args.output / "metrics.json").read_text())
    settings = {"fps": FPS, "codec": "libx264", "quality": 8, "macro_block_size": 8,
                "ffmpeg_params": ["-movflags", "+faststart"]}
    destination = args.output / "more_scenes.mp4"
    with imageio.get_writer(destination, **settings) as combined:
        intro = base("Frozen DQN policies on more scenes", "5 original configurations | 4 unseen scenes | no retraining")
        draw = ImageDraw.Draw(intro)
        text(draw, (65, 240), "What changed", 34, GREEN, True)
        text(draw, (65, 310), "New road maps, left and right merges, and up to 17 other vehicles.", 27)
        text(draw, (65, 430), "What stayed frozen", 34, CYAN, True)
        text(draw, (65, 500), "Both DQN checkpoints and their 14-input / 6-action networks.", 27)
        text(draw, (65, 620), "Road-relative inputs and geometric lane following adapt the interfaces.", 25, MUTED)
        text(draw, (65, 700), "All nominal outcomes are shown, including collisions.", 28, ORANGE, True)
        text(draw, (65, 820), "Custom traffic simulation; this is not the official full exercise evaluation.", 24, MUTED)
        add_hold(combined, intro, 3)
        for number, (key, scene) in enumerate(clips.items(), start=1):
            meta = scene["metadata"]
            mixed = scene["policies"]["mixed_dqn"]
            gap = scene["policies"]["gap_dqn"]
            duration = max(mixed["time"], gap["time"])
            per_scene = args.output / f"{key}.mp4"
            with imageio.get_writer(per_scene, **settings) as individual:
                for t in np.arange(0, duration + 1.5 * PLAYBACK_SPEED, PLAYBACK_SPEED / FPS):
                    frame = base(f"{number} / {NAMES[key]}", f"{meta['scenario']} | {meta['traffic_count']} traffic vehicles | playback 0.75x | same original start")
                    panel(frame, 165, mixed, meta, "Mixed-task DQN / frozen", GREEN, float(t))
                    panel(frame, 525, gap, meta, "Gap-task DQN / frozen", CYAN, float(t))
                    draw = ImageDraw.Draw(frame)
                    text(draw, (52, 875), "Green road: goal lane. Blue outlines: the two fixed traffic slots the policy observes.", 23)
                    text(draw, (52, 925), "All configured traffic is simulated; simple reactive IDM, no sensor occlusion.", 22, MUTED)
                    data = np.asarray(frame)
                    combined.append_data(data)
                    individual.append_data(data)
                frame.save(args.output / f"{key}_preview.png")
            print(f"Scene clip: {per_scene}", flush=True)
        final = base("Result: limited transfer to harder scenes", "Frozen mixed-task DQN | 20 perturbed starts per scene | failures included")
        draw = ImageDraw.Draw(final)
        for x, value in ((55, "Scene"), (720, "Nominal"), (1080, "Variation successes")):
            text(draw, (x, 190), value, 24, MUTED)
        for i, scene in enumerate(metrics["per_scene"]):
            policy = scene["policies"]["mixed_dqn"]
            success = policy["nominal"]["outcome"] == "success"
            y = 260 + 85 * i
            text(draw, (55, y), NAMES[scene["scene"]], 25, TEXT, True)
            text(draw, (720, y), policy["nominal"]["outcome"].upper(), 25, GREEN if success else ORANGE, True)
            stats = policy["perturbations"]
            count = round(stats["success_rate"] * stats["episodes"])
            text(draw, (1140, y), f"{count} / {stats['episodes']}", 28, GREEN if count > 10 else ORANGE, True)
        unseen = metrics["policies"]["mixed_dqn"]["unseen_perturbed"]
        text(draw, (55, 735), f"Unseen scenes only: {round(unseen['success_rate'] * unseen['episodes'])}/{unseen['episodes']} successful variations.", 29, ORANGE, True)
        text(draw, (55, 800), "Both trained checkpoints collide in the dense and challenging nominal cases.", 23, MUTED)
        text(draw, (55, 850), "The current network represents just two vehicles; the hardest scene has seventeen.", 23, MUTED)
        text(draw, (55, 905), "Next: broader traffic observations and multi-scene training.", 24, GREEN)
        final.save(args.output / "results.png")
        add_hold(combined, final, 8)
    print(f"Combined MP4: {destination}", flush=True)


if __name__ == "__main__":
    main()
