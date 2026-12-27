"""Common styles and local paths for the report figures."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA = HERE / "plotdata.npz"


def output_dir():
    parser = ArgumentParser(description="Render report figures.")
    parser.add_argument("--out-dir", type=Path, default=HERE.parent / "build" / "figures")
    dest = parser.parse_args().out_dir
    dest.mkdir(parents=True, exist_ok=True)
    return dest


# A cached Matplotlib font list can predate the local Times New Roman install.
FONT = "Times New Roman"
if FONT not in font_manager.get_font_names():
    from subprocess import check_output

    files = check_output(["fc-list", f":family={FONT}", "--format=%{file}\\n"], text=True)
    for file in {Path(f).resolve() for f in files.splitlines()}:
        font_manager.fontManager.addfont(file)
font_manager.findfont(FONT, fallback_to_default=False)

# IEEEtran conference widths in TeX points.
COLUMN = 252
HALF_FIGURE = 0.48 * 516

mpl.rcParams.update(
    {
        "font.family": FONT,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "axes.labelpad": 3,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": FONT + ":italic",
        "mathtext.cal": FONT + ":italic",
        "mathtext.bf": FONT + ":bold",
        "mathtext.fallback": None,
        "lines.solid_capstyle": "round",
    }
)
COLORS = ["#2166a5", "#b94c13", "#007260"]
MODELS = ["slot", "hybrid", "direct"]
names = ["Slot", "Hybrid", "End-to-End"]
styles = ["-", (0, (4, 1.8)), (0, (5, 1.3, 1.2, 1.3))]


def style(i):
    return {"c": COLORS[i], "lw": 1.4, "ls": styles[i]}


def legend(fig):
    fig.legend(
        [Line2D([0], [0], **style(i)) for i in range(3)],
        names,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.528, 1.006),
        handlelength=2.25,
        columnspacing=1.75,
        handletextpad=0.44,
        borderaxespad=0.22,
    )


def grid(a):
    a.set_axisbelow(True)
    a.grid(axis="y", color="#d7d7d7", linewidth=0.42)


def page(width=247, height=161, *, placed_width=COLUMN):
    # Compensate for includegraphics scaling so labels match the 8 pt captions.
    mpl.rcParams["font.size"] = 8 * width / placed_width
    return plt.figure(figsize=(width / 72, height / 72))


def finish(fig, dest, name):
    fig.savefig(dest / (name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(dest / (name + ".png"), dpi=172)
    plt.close(fig)
