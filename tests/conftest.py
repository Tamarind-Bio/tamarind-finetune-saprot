import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AA = "ACDEFGHIKLMNPQRSTVWY"
HYDROPHOBIC = set("AVILMFWC")


def make_property_csv(path: Path, rows: int = 40, seed: int = 7) -> Path:
    """A synthetic sequence/property table written by the test (no data file is committed): the property is the
    hydrophobic fraction plus a charge term plus noise, so a model can learn something from it."""
    rng = random.Random(seed)
    lines = ["name,sequence,score"]
    for i in range(rows):
        n = rng.randint(55, 85)
        seq = "".join(rng.choice(AA) for _ in range(n))
        frac = sum(c in HYDROPHOBIC for c in seq) / n
        charge = (sum(c in "KR" for c in seq) - sum(c in "DE" for c in seq)) / n
        lines.append(f"toy_{i:02d},{seq},{round(2.0 * frac + charge + rng.gauss(0, 0.05), 4)}")
    path.write_text("\n".join(lines) + "\n")
    return path
