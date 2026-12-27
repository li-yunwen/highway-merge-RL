"""Draw the three single-ramp A2C policies and their shared feedback loop in Fig. 2."""

from figure_style import COLUMN, output_dir, page
from matplotlib import rc_context
from matplotlib.patches import Circle, Polygon, Rectangle

HEIGHT = 123
TITLE = "Single-ramp merging with three A2C control architectures"
INK = "#202020"
POLICY = "#b2c8dc"
TRACKER = "#e9e8e7"


def draw(ax):
    ax.set(xlim=(0, COLUMN), ylim=(HEIGHT, 0))
    ax.set_axis_off()

    def text(x, y, string, *, bold=False, italic=False, align="center", size=8.1):
        ax.text(x, y, string, va="baseline", ha=align, color="black", fontsize=size,
                weight="bold" if bold else "normal", style="italic" if italic else "normal")

    def box(x, y, w, h, fill="white"):
        ax.add_patch(Rectangle((x, y), w, h, ec=INK, fc=fill, lw=.5))

    def wire(*points):
        ax.plot(*zip(*points), color=INK, lw=.52, solid_capstyle="butt", solid_joinstyle="miter")

    def down(x, start, end):
        wire((x, start), (x, end - 2.7))
        ax.add_patch(Polygon([(x - 1.64, end - 3.25), (x + 1.64, end - 3.25), (x, end)],
                             fc=INK, ec="none"))

    def tracker(x, kind):
        box(x - 17.4, 66.5, 34.8, 19.5, TRACKER)
        text(x, 74.94, kind, bold=True)
        text(x, 82.87, "tracker", bold=True)

    box(1.5, 1.5, 242, 12)
    text(122.5, 10.05, "21-dimensional observation", size=8.23)
    box(1.5, 98, 242, 12)
    text(122.5, 106.73, "Vehicle and traffic (10 Hz)", size=8.21)
    wire((243.5, 104), (250, 104), (250, 7.5), (246.25, 7.5))
    ax.add_patch(Polygon([(243.7, 7.5), (246.95, 5.86), (246.95, 9.14)], ec="none", fc=INK))

    for i, name in enumerate(("Slot (2 Hz)", "Hybrid (2 Hz)", "End-to-End (10 Hz)")):
        x = 2 + 82 * i
        mid = x + 38.5
        left, right = mid - 19.25, mid + 19.25
        down(mid, 13.5, 21.34)
        box(x, 21.5, 77, 30.8)
        box(x, 21.5, 77, 11.9, POLICY)
        text(mid, 30.18, name, bold=True, size=8.26)

        if i == 0:
            # Both trackers receive the same categorical action.
            text(mid, 45.55, "Wait or select a gap", size=8.19)
            wire((mid, 52.3), (mid, 58.2))
            wire((left, 58.2), (right, 58.2))
            ax.add_patch(Circle((mid, 58.2), .92, fc=INK, ec="none", zorder=3))
            down(left, 58.2, 66.32)
            down(right, 58.2, 66.32)
            tracker(left, "Gap")
            tracker(right, "Path")
        else:
            wire((mid, 33.4), (mid, 52.3))
            text(left, 45.55, "Accel.")
            if i == 1:
                text(right, 41.2, "Wait or")
                text(right, 49.18, "merge")
                down(right, 52.3, 66.32)
                tracker(right, "Path")
            else:
                text(right, 41.2, "Steering")
                text(right, 49.18, "rate")

        down(left, 86 if i == 0 else 52.3, 97.8)
        down(right, 86 if i < 2 else 52.3, 97.8)
        text(left + 5.42, 93.95, "a", italic=True, size=9.15)
        text(right + 5.42, 93.95, "u", italic=True, size=9.15)

    for x, fill, name in ((41, POLICY, "Learned policy"), (116.7, TRACKER, "Conventional controller")):
        box(x, 113.7, 9.2, 5.8, fill)
        text(x + 12.35, 118.96, name, align="left", size=7.82)


def main():
    dest = output_dir()
    fig = page(COLUMN, HEIGHT)
    draw(fig.add_axes([0, 0, 1, 1]))
    fig.savefig(dest / "Fig2_control.pdf", metadata={"Title": TITLE, "CreationDate": None})
    with rc_context({"svg.fonttype": "none", "svg.hashsalt": "control"}):
        fig.savefig(dest / "Fig2_control.svg", metadata={"Title": TITLE, "Date": None})


if __name__ == "__main__":
    main()
