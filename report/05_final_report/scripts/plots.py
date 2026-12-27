"""Render training curves, paired driving and observation masking results."""

import json

import numpy as np
from figure_style import (
    COLORS,
    DATA,
    HALF_FIGURE,
    HERE,
    MODELS,
    finish,
    grid,
    legend,
    output_dir,
    page,
    style,
)
from matplotlib.lines import Line2D


def training(dat, dest):
    fig = page(placed_width=HALF_FIGURE)
    ax = fig.add_axes([0.152, 0.193, 0.790, 0.67])
    grid(ax)
    x = np.arange(50, 2501, 50)
    for i, k in enumerate(MODELS):
        y = dat[k + "stat"]
        ax.fill_between(x, y.min(0), y.max(0), fc=COLORS[i], ec="none", alpha=0.19)
        ax.plot(x, y.mean(0), **style(i))
        ax.plot(50, y[:, 0].mean(), "o", ms=3, color=COLORS[i])
    ax.set(
        xticks=np.arange(0, 2501, 500),
        xlim=(0, 2500),
        ylim=(0, 103),
        yticks=[0, 20, 40, 60, 80, 100],
        xlabel="Gradient updates",
        ylabel="Successful merges (%)",
    )
    legend(fig)
    finish(fig, dest, "training")


def goal_training(dat, dest):
    fig = page(249.12, 185.76)
    success, collision = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(left=0.14, right=0.89, bottom=0.157, top=0.874, hspace=0.19)
    for ax in (success, collision):
        grid(ax)
        ax.set(xlim=(0, 100), xticks=range(0, 101, 20))
        ax.axvline(60, color="#555555", lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.tick_params(length=2.3)
    for name, color, marker, ls in [
        ("Dense", "#754b99", "o", "-"),
        ("Mixed", "#137581", "s", (0, (4, 1.4))),
    ]:
        decisions, trips, crashes = dat["goal_" + name.lower()]
        x = decisions / 1e6
        i = np.flatnonzero(x == 60).item()
        offsets = (-8, 9) if name == "Dense" else (8, 6)
        for ax, y, dy in ((success, trips, offsets[0]), (collision, crashes, offsets[1])):
            ax.plot(x, y, color=color, label=name, lw=1.1, ls=ls)
            ax.plot(x[i], y[i], marker, ms=3.8, color=color, mec="white", mew=.4, zorder=3)
            ax.annotate(f"{y[i]:.1f}%", (x[i], y[i]), xytext=(11, dy),
                        textcoords="offset points", va="center",
                        bbox=dict(fc="white", ec="none", pad=.4),
                        arrowprops=dict(arrowstyle="-", lw=.65, color=color, relpos=(0, .5), shrinkA=1))
            if name == "Mixed":
                ax.plot(x[-1], y[-1], marker, ms=3.4, color=color, clip_on=False)
                ax.annotate(f"{y[-1]:.1f}%", (x[-1], y[-1]), xytext=(4, 0),
                            textcoords="offset points", va="center")
    success.set(ylim=(0, 100), yticks=range(0, 101, 25), ylabel="Success (%)")
    collision.set(ylim=(0, 40), yticks=range(0, 41, 10), ylabel="Collisions (%)",
                  xlabel="Training decisions (millions)")
    success.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncols=2,
                   frameon=False, handlelength=1.65, handletextpad=0.45)
    finish(fig, dest, "goal_training")


def paired(dest):
    """Use the same recorded trajectories and crossing distance as Fig. 1(b)."""
    runs = json.loads((HERE / "road1782.json").read_text())
    goal_x = runs["goal_x"]
    fig = page(249.12, 185.76)
    upper, lower = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(left=0.135, right=0.97, bottom=0.157, top=0.874, hspace=0.19)
    for ax in (upper, lower):
        ax.set(xlim=(-1, 86), xticks=range(0, 81, 20))
        ax.tick_params(length=2.3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.48, color="0.87")
        ax.axvline(goal_x, color="0.4", lw=0.6, ls=":", zorder=1)
    for target, color, line, marker in [
        ("Left", "#1d5b97", "-", "o"),
        ("Right", "#ae4c1b", "--", "s"),
    ]:
        x, y, speed = np.asarray(runs[target]).T
        for ax, values in [(upper, y), (lower, speed)]:
            ax.plot(x, values, color=color, ls=line, lw=1.33, label=target + " goal")
            ax.plot(x[-1], values[-1], marker=marker, ms=3.5, color=color)
    upper.set(
        ylim=(-0.55, 7.6),
        yticks=[0, 3.5, 7],
        yticklabels=["0", "3.5", "7"],
        ylabel="Lateral $y$ (m)",
    )
    upper.text(
        0.89, 0.93, f"Goal at {goal_x:.1f} m", transform=upper.transAxes, ha="right", va="top"
    )
    upper.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncols=2,
        frameon=False,
        handlelength=1.65,
        handletextpad=0.45,
    )
    lower.set(
        ylim=(0, 13),
        yticks=[0, 4, 8, 12],
        ylabel="Speed (m/s)",
        xlabel="Distance along the road (m)",
    )
    finish(fig, dest, "paired")


def masking(dat, dest):
    # Each symbol is a mean over exactly the same observations for a fixed mask.
    points = dat["mask_points"]
    fig = page(height=157)
    axs = [fig.add_axes([0.163, 0.560, 0.769, 0.318]), fig.add_axes([0.163, 0.193, 0.769, 0.310])]
    for j, ax in enumerate(axs):
        grid(ax)
        y = points[j]
        avg = []
        for x, n in enumerate(range(4, -1, -1)):
            pts = y[[i for i in range(16) if i.bit_count() == n]]
            avg.append(pts.mean())
            if 0 < n < 4:
                ax.scatter(
                    np.full_like(pts, x),
                    pts,
                    facecolor="white",
                    edgecolor="#656565",
                    s=13,
                    linewidth=0.68,
                    zorder=3,
                )
        ax.plot(
            range(5), avg, "o-", color="#006c63", ms=3.9, mew=0.35, mec="white", lw=1.25, zorder=4
        )
        ax.set(xlim=(-0.14, 4.2), xticks=range(5), xticklabels=[4, 3, 2, 1, 0])
    axs[0].set(ylim=(-1.28, 2.49), yticks=[-1, 0, 1, 2], ylabel="Mean $a$ (m/s²)")
    axs[0].axhline(0, color="#666", ls=(0, (2, 2)), lw=0.53, zorder=0.7)
    axs[0].tick_params(labelbottom=False)
    axs[1].set(
        ylim=(-6, 108),
        yticks=[0, 50, 100],
        ylabel="Braking (%)",
        xlabel="Neighbor records retained",
    )
    fig.legend(
        [
            Line2D([0], [0], color="#006c63", marker="o", ms=3.6, lw=1.25),
            Line2D([0], [0], color="#656565", ls="", marker="o", mfc="white", mew=0.68, ms=3.6),
        ],
        ["Mean across masks", "Individual masks"],
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.527, 1.017),
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.42,
        handlelength=1.75,
    )
    for j, x, offset in [(0, 0, (2, 5)), (0, 4, (2, 14)), (1, 0, (-1, -11)), (1, 4, (4, -17))]:
        # Mask 15 keeps all four neighbors, mask 0 hides all four.
        value = points[j, 15 if x == 0 else 0]
        label = f"{value:+.2f}".replace("-", "−") if j == 0 else f"{value:.1f}%"
        axs[j].annotate(
            label,
            (x, round(value, 3)),
            xytext=offset,
            textcoords="offset points",
            ha="left" if x == 0 else "right",
            va="baseline",
        )
    finish(fig, dest, "masking")


if __name__ == "__main__":
    dest = output_dir()
    with np.load(DATA) as dat:
        training(dat, dest)
        goal_training(dat, dest)
        masking(dat, dest)
    paired(dest)
