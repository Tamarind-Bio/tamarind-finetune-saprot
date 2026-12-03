"""CPU smoke through the REAL code path: train.main() (vendored SaprotHub trainer, LoRA, Lightning) on a 40-row
fixture with the real SaProt 35M base, then the real predictor on the registered checkpoint, then the conformance
checker. It needs torch and the 35M weights (public, MIT, 137 MB), so it skips when either is absent:

    SAPROT_BASE_ROOT=<dir holding SaProt_35M_AF2/>  (the Dockerfile's /opt/saprot layout)

Never run on a GPU here: TM_ALLOW_CPU=1 makes the trainer run fp32 on the CPU, which the platform path never does.
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import make_property_csv

ROOT = Path(__file__).resolve().parent.parent

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_lightning")
BASE_ROOT = Path(os.environ.get("SAPROT_BASE_ROOT", "/opt/saprot"))
pytestmark = pytest.mark.skipif(
    not (BASE_ROOT / "SaProt_35M_AF2" / "config.json").is_file(),
    reason="SaProt 35M weights not found: set SAPROT_BASE_ROOT to a directory holding SaProt_35M_AF2/",
)


@pytest.fixture
def fixture_csv(tmp_path):
    return make_property_csv(tmp_path / "toy.csv", rows=40)


@pytest.fixture
def run_dir(tmp_path, monkeypatch, fixture_csv):
    out = tmp_path / "run"
    out.mkdir()
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(out))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")
    monkeypatch.setenv("SAPROT_BASE_ROOT", str(BASE_ROOT))
    monkeypatch.setenv("SAPROT_WORKDIR", str(tmp_path / "work"))
    monkeypatch.setenv("SAPROT_NUM_WORKERS", "0")
    monkeypatch.setenv("TM_ALLOW_CPU", "1")
    monkeypatch.setenv("epochs", "2")
    monkeypatch.setenv("learningRate", "0.001")
    monkeypatch.setenv("csvFile", str(fixture_csv))
    monkeypatch.setenv("sequenceColumn", "sequence")
    monkeypatch.setenv("propertyColumn", "score")
    monkeypatch.setenv("saprotModel", "Official pretrained SaProt (35M)")
    monkeypatch.chdir(ROOT)
    from tamarind.finetune import runtime

    runtime._managed.clear()
    runtime._next_index = 0
    for name in ("TAMARIND_METRICS_FILE", "TAMARIND_OBJECTIVE"):
        monkeypatch.delenv(name, raising=False)
    return out


def _chosen(run_dir: Path) -> Path:
    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    best = min(records, key=lambda r: r["metrics"]["val/mse"])
    path = Path(best["path"])
    return path if path.is_absolute() else run_dir / path


def test_train_then_predict(run_dir, tmp_path, fixture_csv):
    import train

    train.main()

    required = ["adapter_config.json", "adapter_model.safetensors", "metadata.json", "tamarind_sidecar.json"]
    check = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/mse:min",
         *[a for f in required for a in ("--require-file", f)], "--source", "train.py", "predictor.py"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert check.returncode == 0, check.stdout + check.stderr

    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    names = {k for m in metrics for k in m}
    assert {"train/loss", "val/mse", "val/spearman", "test/mse", "final/test/mse"} <= names
    assert not any("rmse" in n for n in names)

    adapter = _chosen(run_dir)
    config = json.loads((adapter / "adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == "westlake-repl/SaProt_35M_AF2"  # the Hub id, not the baked path

    predictions = []
    for attempt in range(2):
        out = tmp_path / f"pred{attempt}.csv"
        served = subprocess.run(
            [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:SaprotRegressionPredictor",
             "--weights", str(adapter), "--input", f"csvFile={fixture_csv}", "--input", "sequenceColumn=sequence",
             "--out", str(out)],
            capture_output=True, text=True, cwd=ROOT, check=False,
            env={**os.environ, "TAMARIND_RUN_DIR": str(tmp_path / f"serve{attempt}")},
        )
        assert served.returncode == 0, served.stdout + served.stderr
        predictions.append(out.read_text())
    assert predictions[0] == predictions[1], "two predictions of the same input differ (dropout left on?)"

    rows = list(csv.DictReader(predictions[0].splitlines()))
    assert len(rows) == 40 and {"name", "sequence", "score"} <= set(rows[0])
    assert "#" not in rows[0]["sequence"]
    check = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--predictions", str(tmp_path / "pred0.csv"), "--columns", "score"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert "PASS  pred0.csv" in check.stdout
