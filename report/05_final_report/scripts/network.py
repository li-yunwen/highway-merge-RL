"""Draw the actor and critic networks in Fig. 3 at IEEE column size."""

from itertools import pairwise, product

from figure_style import COLUMN, output_dir, page
from matplotlib import rc_context
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, PathPatch, Rectangle
from matplotlib.path import Path

WIDTH, HEIGHT = 246, 108
TITLE = "A2C actor and critic networks"
ACTOR = ("#165d8b", "#daebf5", "#90bad4")
CRITIC = ("#007264", "#d9eee7", "#81bdb4")


def main():
    dest = output_dir()
    fig = page(WIDTH, HEIGHT, placed_width=0.96 * COLUMN)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()

    def label(x, y, text, **kwargs):
        ax.text(x, y, text, ha="center", va="center", **kwargs)

    def nodes(x, center):
        # Four representative units and an ellipsis for each wide layer.
        return [(x, center + dy) for dy in (-15, -6.5, 6.5, 15)]

    def ellipsis(x, center, color):
        for dy in (-2.2, 0, 2.2):
            ax.add_patch(Circle((x, center + dy), 0.64, fc=color, ec="none"))

    for x, heading, detail in [
        (26, "Observation", "21 or 39 inputs"),
        (81, "Dense (128)", "ReLU"),
        (141, "Dense (128)", "ReLU"),
        (194, "Output", "Linear"),
    ]:
        label(x, 5, heading, weight="bold")
        label(x, 15, detail)

    inputs = nodes(26, 64)
    for x, y in inputs:
        ax.add_patch(Rectangle((x - 2.8, y - 2.8), 5.6, 5.6, ec="#ac6205", fc="#ffe4a6", lw=0.65))
    ellipsis(26, 64, "#ac6205")
    label(12, 64, r"$o_k$")

    for center, palette, role, symbol, offsets in [
        (42, ACTOR, "Actor", r"$\pi_\theta(·\,|\,o_k)$", (-12, -4, 4, 12)),
        (86, CRITIC, "Critic", r"$V_φ(o_k)$", (0,)),
    ]:
        stroke, fill, edge = palette
        outputs = [(194, center + dy) for dy in offsets]
        layers = [inputs, nodes(81, center), nodes(141, center), outputs]
        for layer, following in pairwise(layers):
            ax.add_collection(
                LineCollection(
                    list(product(layer, following)), colors=edge, linewidths=0.38, zorder=0
                )
            )
        for layer in layers[1:3]:
            for xy in layer:
                ax.add_patch(Circle(xy, 2.85, ec=stroke, fc=fill, lw=0.68))
            ellipsis(layer[0][0], center, stroke)
        for xy in outputs:
            ax.add_patch(Circle(xy, 3.1, ec="none", fc=stroke))
        label(226, center - 5.5, role, color=stroke, weight="bold")
        label(226, center + 5.5, symbol)

    # Group the four policy distribution parameters.
    brace = Path(
        [
            (200, 27),
            (203, 27),
            (203, 29),
            (203, 33),
            (203, 39),
            (203, 42),
            (206, 42),
            (203, 42),
            (203, 45),
            (203, 51),
            (203, 55),
            (203, 57),
            (200, 57),
        ],
        [Path.MOVETO] + [Path.CURVE4] * 12,
    )
    ax.add_patch(PathPatch(brace, lw=0.7, ec=ACTOR[0], fill=False))
    fig.savefig(dest / "Fig3_network.pdf", metadata={"Title": TITLE, "CreationDate": None})
    # Outline the math labels so SVG viewers preserve subscript placement.
    with rc_context({"svg.fonttype": "path", "svg.hashsalt": "a2c-network"}):
        fig.savefig(dest / "Fig3_network.svg", metadata={"Title": TITLE, "Date": None})


if __name__ == "__main__":
    main()
