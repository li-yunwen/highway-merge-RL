"""Extract cited paper figures as cropped vector PDFs using Poppler and pdfcrop.

Source manuscripts are retained in sources/. Run this script from any directory
to rebuild the figure assets and their provenance manifest. No network
access or extra Python packages are needed for extraction.
"""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
FIGURES = [
    {
        "asset": "wang2017_ramp.pdf",
        "source": "wang2017_itsc.pdf",
        "url": "https://doi.org/10.1109/ITSC.2017.8317735",
        "authors": "Pin Wang and Ching-Yao Chan",
        "figure": "4",
        "page": 5,
        "bbox_points": [45, 146, 294, 288],
        "description": "Simulated ramp and aerial image of its real-world location",
    },
    {
        "asset": "wang2017_architecture.pdf",
        "source": "wang2017_itsc.pdf",
        "url": "https://doi.org/10.1109/ITSC.2017.8317735",
        "authors": "Pin Wang and Ching-Yao Chan",
        "figure": "1",
        "page": 3,
        "bbox_points": [317, 488, 575, 647],
        "description": "History representation and Q-learning architecture",
    },
    {
        "asset": "bouton2019_trajectory.pdf",
        "source": "bouton2019_itsc.pdf",
        "url": "https://doi.org/10.1109/ITSC.2019.8916924",
        "authors": "Maxime Bouton et al.",
        "figure": "4",
        "page": 6,
        "bbox_points": [52, 568, 301, 738],
        "description": "Six snapshots of a learned merging trajectory, including legend",
    },
    {
        "asset": "triest2020_observation.pdf",
        "source": "triest2020_iv.pdf",
        "url": "https://doi.org/10.1109/IV47402.2020.9304841",
        "authors": "Samuel Triest, Adam Villaflor, and John M. Dolan",
        "figure": "2",
        "page": 3,
        "bbox_points": [54, 654, 298, 739],
        "description": "Observed vehicles and candidate merging gaps",
    },
    {
        "asset": "wang2018_qfunction.pdf",
        "source": "wang2018.pdf",
        "url": "https://arxiv.org/pdf/1803.09203",
        "authors": "Pin Wang and Ching-Yao Chan",
        "figure": "1",
        "page": 5,
        "bbox_points": [310, 500, 540, 619],
        "description": "Quadratic Q-function approximation for continuous acceleration",
    },
    {
        "asset": "chen2023_framework.pdf",
        "source": "chen2023.pdf",
        "url": "https://doi.org/10.1109/TITS.2023.3285442",
        "authors": "Dong Chen et al.",
        "figure": "2",
        "page": 3,
        "bbox_points": [323, 647, 553, 737],
        "description": "Multi-agent decisions, safety supervisor, and low-level control",
        "publication": "IEEE Transactions on Intelligent Transportation Systems, 24(11):11623-11638, 2023",
    },
]


def main():
    records = []
    with tempfile.TemporaryDirectory(prefix="highway-paper-figures-") as temporary:
        for index, figure in enumerate(FIGURES):
            source = ROOT / "sources" / figure["source"]
            output = ROOT / figure["asset"]
            if source.suffix.lower() == ".pdf":
                pattern = str(Path(temporary) / f"figure{index}-%d.pdf")
                subprocess.run(
                    ["pdfseparate", "-f", str(figure["page"]), "-l", str(figure["page"]),
                     str(source), pattern], check=True, capture_output=True,
                )
                page = pattern.replace("%d", str(figure["page"]))
                subprocess.run(
                    ["pdfcrop", "--quiet", "--clip", "--bbox",
                     " ".join(map(str, figure["bbox_points"])), page, str(output)],
                    check=True, capture_output=True,
                )
                modifications = "Cropped to figure artwork; caption excluded; original colors retained"
            else:
                shutil.copyfile(source, output)
                modifications = "Unmodified figure image from the author's arXiv manuscript"
            records.append({
                **figure,
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "modifications": modifications,
            })
            print(f"Extracted {figure['asset']} (Fig. {figure['figure']})")
    (ROOT / "provenance.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
