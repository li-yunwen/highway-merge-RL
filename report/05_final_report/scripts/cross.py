"""Render Fig. 5 for held-out road 1724, training seed 2."""

import numpy as np
from figure_style import (
    COLORS,
    DATA,
    HALF_FIGURE,
    MODELS,
    grid,
    legend,
    names,
    output_dir,
    page,
    style,
)
from replay_art import save

TIMES = (1.0, 2.5, 3.5)
WIDTH, HEIGHT = 247, 179
BOUNDARY = -1.75


def keyframes(fig, dat):
    # Show the adjacent lane and the ramp in a moving window, with equal x/y scales.
    left, gap, width = 42, 4, 65
    span = 26.5
    height = width * 7 / span
    panels = []
    for col, instant in enumerate(TIMES):
        x0 = left + col * (width + gap)
        center = (x0 + width / 2) / WIDTH
        fig.text(center, 63.6 / HEIGHT, f"{instant:.1f} s", ha="center", va="center")
        for row, model in enumerate(("hybrid", "direct")):
            y0 = 39.65 if row == 0 else 10.0
            if col == 0:
                fig.text(
                    (left - 3) / WIDTH,
                    (y0 + height / 2) / HEIGHT,
                    names[MODELS.index(model)],
                    ha="right",
                    va="center",
                )
            t, x, y, speed, lead = dat[model]
            (idx,) = np.flatnonzero(t == instant)
            fig.text(
                center, (y0 - 5.6) / HEIGHT, rf"$v_{{\rm ego}}$ = {speed[idx]:.1f} m/s",
                ha="center", va="center",
            )
            psi = dat[model + "_psi"][idx]
            other = x[idx] - lead[idx]
            mid = (x[idx] + other) / 2
            cars = [("steel", other, 0, 0, False), ("ego", x[idx], y[idx], psi, False)]
            reference = None
            if model == "hybrid":
                reference = dat["hybrid_path"].tolist()
                # Before commitment the tracker follows the straight ramp centerline.
                xc, yc = reference[0]
                if x[idx] < xc:
                    reference = [(mid - span / 2, yc), (mid + span / 2, yc)]
            panels.append(((x0, HEIGHT-y0-height, width, height), (mid-span/2, span, cars, reference)))
    return panels


def trajectories(dat, dest):
    fig = page(WIDTH, HEIGHT, placed_width=HALF_FIGURE)
    a = fig.add_axes([0.152, 1 - 45 / HEIGHT, 0.835, 31.5 / HEIGHT])
    b = fig.add_axes([0.152, 1 - 87 / HEIGHT, 0.835, 38 / HEIGHT])
    for ax in (a, b):
        ax.set(xlim=(0, 5.25), xticks=np.arange(0, 6))
        grid(ax)
        ax.tick_params(length=2.2, pad=1.8)
        for instant in TIMES:
            ax.axvline(instant, color="#7b8793", lw=0.5, ls=(0, (2.6, 3)), zorder=1)
    for i, k in enumerate(MODELS):
        tm, _x, y, _v, rel = dat[k]
        for ax, u in ((a, y), (b, rel)):
            ax.plot(tm, u, **style(i))
        b.plot(tm[-1], rel[-1], marker="osD"[i], mfc=COLORS[i], mec="white", mew=0.3, ms=4)
        # Interpolate the vehicle center between consecutive simulator samples.
        (j,) = np.flatnonzero((y[:-1] < BOUNDARY) & (y[1:] >= BOUNDARY))
        crossing = tm[j] + (BOUNDARY - y[j]) * (tm[j + 1] - tm[j]) / (y[j + 1] - y[j])
        print(f"{k} crosses the lane boundary at {crossing:.3f} s")
        a.plot(
            crossing, BOUNDARY, marker="o", mfc=COLORS[i], mec="white", mew=0.65, ms=4.4, zorder=6
        )
    a.set(
        ylim=(-3.85, 0.43),
        yticks=[-3.5, -1.75, 0],
        yticklabels=["−3.5", "−1.75", "0"],
        ylabel="Lateral $y$ (m)",
    )
    a.tick_params(bottom=False, labelbottom=False)
    a.axhline(BOUNDARY, color="#555555", lw=0.7, ls=(0, (3, 2)), zorder=1.8)
    a.annotate(
        "Lane boundary",
        xy=((TIMES[0] + TIMES[1]) / 2, BOUNDARY),
        xytext=(0, 1.75),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color="black",
    )
    b.set(
        ylim=(-35, 19), yticks=[-30, -15, 0, 15], ylabel=r"Lead $\Delta x$ (m)", xlabel="Time (s)"
    )
    b.axhline(0, color="#666", lw=0.55, zorder=0.55)
    a.yaxis.set_label_coords(-0.127, 0.63)
    b.yaxis.set_label_coords(-0.127, 0.43)
    b.xaxis.labelpad = 1.4
    legend(fig)
    save(fig, dest, "trajectories", keyframes(fig, dat))


if __name__ == "__main__":
    dest = output_dir()
    with np.load(DATA) as dat:
        trajectories(dat, dest)
