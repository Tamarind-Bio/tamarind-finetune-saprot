"""Pure-Python checks (no torch): the split, the name map, the shim's bookkeeping, and the config.json / decorator
agreement the platform build enforces."""

import ast
import json
from pathlib import Path

import pytest

import saprot_split
from job_inputs import get_text, resolve_file

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def run_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path))
    monkeypatch.delenv("TAMARIND_METRICS_FILE", raising=False)
    monkeypatch.delenv("TAMARIND_OBJECTIVE", raising=False)
    from tamarind.finetune import runtime

    runtime._managed.clear()
    runtime._next_index = 0
    return tmp_path


def read_metrics(run_dir):
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- split and batch rules (ported unchanged)
@pytest.mark.parametrize("n,expected", [(10, (7, 1, 2)), (40, (28, 4, 8)), (100, (70, 10, 20))])
def test_stage_counts_are_70_10_20(n, expected):
    assert saprot_split.stage_counts(n) == expected


def test_too_few_rows_is_refused():
    with pytest.raises(saprot_split.TamarindInputError):
        saprot_split.stage_counts(9)


def _table(label_values):
    import pandas as pd

    return pd.DataFrame({"sequence": ["ACDE"] * len(label_values), "label": label_values})


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), "abc"])
def test_non_finite_or_non_numeric_property_values_are_refused(bad):
    labels = [0.1 * i for i in range(11)] + [bad]
    with pytest.raises(saprot_split.TamarindInputError, match=r"not finite numbers \(row 12"):
        saprot_split.stage_training_rows(_table(labels))


def test_finite_property_values_are_untouched_by_the_guard():
    out = saprot_split.stage_training_rows(_table([0.1 * i for i in range(12)]))
    assert len(out) == 12 and list(out["label"]) == [0.1 * i for i in range(12)]
    assert sorted(set(out["stage"])) == ["test", "train", "valid"]


@pytest.mark.parametrize("cell,kept", [("NA", True), ("N/A", True), ("null", True), ("ACDE", True), ("", False)])
def test_sequence_column_is_read_literally_and_only_an_empty_cell_is_missing(tmp_path, cell, kept):
    from csv_io import read_csv_keep_sequences

    path = tmp_path / "t.csv"
    path.write_text(f"name,seq,y\nr0,{cell},1.5\nr1,GGGG,N/A\n")
    df = read_csv_keep_sequences(path, "seq")
    assert (df["seq"].iloc[0] == cell) if kept else df["seq"].isna().iloc[0]
    assert df["y"].isna().iloc[1] and df["y"].iloc[0] == 1.5  # other columns keep pandas' NA handling


def test_a_sequence_named_NA_survives_input_preparation_and_the_split(tmp_path):
    import saprot_port

    rows = ["name,seq,score"] + [f"r{i},{'NA' if i == 3 else 'ACDEFG'},{0.1 * i}" for i in range(12)]
    rows += ["blank,,0.5", "nolabel,GGGG,"]  # a blank sequence and a missing label are still dropped
    csv = tmp_path / "in.csv"
    csv.write_text("\n".join(rows) + "\n")
    prepared = saprot_port.prepare_input_csv(csv, "seq", "score", tmp_path)
    _, staged = saprot_port.build_sa_dataset(prepared, tmp_path / "datasets")
    assert len(staged) == 12 and "NA" in set(staged["sequence"])
    assert set(staged["name"]) == {f"r{i}" for i in range(12)}


def test_predictor_scores_a_sequence_named_NA(tmp_path):
    torch = pytest.importorskip("torch")
    import predictor

    seen = []

    def tokenizer(text, return_tensors="pt"):
        seen.append(text)
        return {"input_ids": torch.zeros(1, 3)}

    model = predictor.SaprotRegressionPredictor()
    model.tokenizer, model.device, model.model = tokenizer, "cpu", lambda encoded: torch.tensor([0.5])
    csv = tmp_path / "q.csv"
    csv.write_text("name,seq\na,NA\nb,AC\n")
    rows = model.predict({"csvFile": str(csv), "sequenceColumn": "seq"})
    assert [r["sequence"] for r in rows] == ["NA", "AC"] and seen == ["N#A#", "A#C#"]
    csv.write_text("name,seq\na,\nb,AC\n")
    with pytest.raises(ValueError, match="empty sequence"):
        model.predict({"csvFile": str(csv), "sequenceColumn": "seq"})


def test_split_is_deterministic_and_seed_42():
    a = saprot_split.assign_stages(40)
    b = saprot_split.assign_stages(40)
    assert list(a) == list(b)
    assert sorted(set(a)) == ["test", "train", "valid"]


@pytest.mark.parametrize("entries,accumulate", [(29, 1), (150, 2), (300, 4), (700, 8), (1500, 16), (3000, 32), (5000, 64)])
def test_accumulate_rule(entries, accumulate):
    import importlib

    try:
        port = importlib.import_module("saprot_port")
    except ImportError:  # saprot_port imports torch lazily, so this should not happen
        pytest.skip("saprot_port not importable")
    assert port.accumulate_grad_samples(entries) == accumulate


def test_hub_id_from_adapter_config():
    import saprot_port

    assert saprot_port.hub_id_from("/anything/SaProt_650M_AF2") == "westlake-repl/SaProt_650M_AF2"
    assert saprot_port.hub_id_from("westlake-repl/SaProt_35M_AF2") == "westlake-repl/SaProt_35M_AF2"
    with pytest.raises(RuntimeError):
        saprot_port.hub_id_from("facebook/esm2_t6_8M_UR50D")


def test_staged_base_refuses_a_missing_directory(tmp_path, monkeypatch):
    import saprot_port

    monkeypatch.setattr(saprot_port, "BASE_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        saprot_port.staged_base("westlake-repl/SaProt_35M_AF2")
    (tmp_path / "SaProt_35M_AF2").mkdir()
    (tmp_path / "SaProt_35M_AF2" / "config.json").write_text("{}")
    assert saprot_port.staged_base("westlake-repl/SaProt_35M_AF2").endswith("SaProt_35M_AF2")


# ---------------------------------------------------------------- the reporting shim, with a fake model
class FakeModel:
    def __init__(self):
        self.step = 0
        self.epoch = 0

        class Sched:
            @staticmethod
            def get_last_lr():
                return [0.001]

        self.lr_scheduler = Sched()


def make_tracker(total_steps=10, exported=None):
    from saprot_tracking import Tracker

    def export(src, dst, base):
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "adapter_model.safetensors").write_bytes(b"x")
        (dst / "adapter_config.json").write_text("{}")
        if exported is not None:
            exported.append((src, base))

    return Tracker(total_steps=total_steps, canonical_base="westlake-repl/SaProt_35M_AF2", export=export)


def test_micro_batches_of_one_step_report_one_mean_point(run_dir):
    tracker = make_tracker()
    model = FakeModel()
    for loss in (1.0, 3.0):  # two micro-batches share optimizer step 0
        tracker.on_info(model, {"train_loss": loss})
    model.step = 1
    tracker.on_info(model, {"train_loss": 5.0})
    tracker.flush()
    points = [m for m in read_metrics(run_dir) if "train/loss" in m]
    assert [(p["step"], p["train/loss"]) for p in points] == [(0, 2.0), (1, 5.0)]
    assert points[0]["train/lr"] == 0.001


def test_validation_names_are_honest_and_mse_is_not_called_rmse(run_dir):
    tracker = make_tracker()
    model = FakeModel()
    model.step = 7
    model.epoch = 2
    tracker.on_info(model, {"valid_loss": 0.25, "valid_spearman": 0.5, "valid_R2": 0.1, "valid_pearson": None})
    (point,) = [m for m in read_metrics(run_dir) if "val/mse" in m]
    assert point["step"] == 7
    assert point["val/mse"] == 0.25 and point["val/spearman"] == 0.5 and point["val/r2"] == 0.1
    assert "val/pearson" not in point  # None is dropped, not written as a number
    assert not any("rmse" in key for key in point)


def test_checkpoint_carries_validation_metrics_and_the_final_test_lands_at_the_best_step(run_dir):
    exported = []
    tracker = make_tracker(exported=exported)
    model = FakeModel()
    model.step = 4
    tracker.on_info(model, {"valid_loss": 0.5, "valid_spearman": 0.2})
    tracker.on_saved(model, "/work/adapter")
    tracker.on_info(model, {"test_loss": 0.4, "test_spearman": 0.3, "test_R2": None, "test_pearson": 0.35})
    tracker.finish()
    ckpts = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines()]
    assert ckpts[0]["step"] == 4 and ckpts[0]["metrics"]["val/mse"] == 0.5
    assert (Path(ckpts[0]["path"]) if Path(ckpts[0]["path"]).is_absolute() else run_dir / ckpts[0]["path"]).joinpath(
        "tamarind_sidecar.json").is_file()
    sidecar = json.loads(
        ((Path(ckpts[0]["path"]) if Path(ckpts[0]["path"]).is_absolute() else run_dir / ckpts[0]["path"]) / "tamarind_sidecar.json").read_text())
    assert sidecar["baseModel"] == "westlake-repl/SaProt_35M_AF2" and sidecar["task"] == "regression"
    metrics = read_metrics(run_dir)
    at_best = [m for m in metrics if m.get("step") == 4 and "test/mse" in m]
    assert at_best and at_best[0]["test/spearman"] == 0.3 and "test/r2" not in at_best[0]
    assert any("final/test/mse" in m and "step" not in m for m in metrics)


def test_train_series_is_decimated_below_the_ui_cap(run_dir):
    tracker = make_tracker(total_steps=100_000)
    model = FakeModel()
    for step in range(5000):
        model.step = step
        tracker.on_info(model, {"train_loss": 1.0})
    tracker.flush()
    points = [m for m in read_metrics(run_dir) if "train/loss" in m]
    assert 0 < len(points) <= 5000 / tracker.stride.every + 1
    assert tracker.stride.every == 50


# ---------------------------------------------------------------- inputs
def test_get_text_prefers_inputs_json_then_environment(monkeypatch):
    monkeypatch.setenv("sequenceColumn", "from_env")
    assert get_text("sequenceColumn", {"sequenceColumn": "from_json"}) == "from_json"
    assert get_text("sequenceColumn", {}) == "from_env"
    monkeypatch.delenv("sequenceColumn")
    assert get_text("sequenceColumn", {}, default="x") == "x"


def test_resolve_file_finds_a_staged_path_not_listed_in_inputs_json(tmp_path, monkeypatch):
    staged = tmp_path / "csvFile.csv"
    staged.write_text("a,b\n1,2\n")
    monkeypatch.setattr("job_inputs.INPUTS_DIR", str(tmp_path))
    monkeypatch.delenv("csvFile", raising=False)
    assert resolve_file("csvFile", {}, ("csv",)) == staged
    monkeypatch.setenv("csvFile", "inputs/csvFile.csv")
    assert resolve_file("csvFile", {}, ("csv",)) == staged


# ---------------------------------------------------------------- config.json agrees with the decorators
def _decorator_kwargs(path, name):
    tree = ast.parse((ROOT / path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and getattr(dec.func, "attr", "") == name:
                    out = {}
                    for kw in dec.keywords:
                        try:
                            out[kw.arg] = ast.literal_eval(kw.value)
                        except ValueError:  # holds a tm.Int(...) call: not needed by these checks
                            out[kw.arg] = None
                    return out
    raise AssertionError(f"no @tm.{name} in {path}")


def test_resources_in_config_json_match_the_decorators():
    config = json.loads((ROOT / "config.json").read_text())
    train = _decorator_kwargs("train.py", "training_run")
    predictor = _decorator_kwargs("predictor.py", "predictor")
    assert (config["gpuType"], config["memory"], config["cpu"]) == (train["gpu"], train["memory"], train["cpu"])
    assert train["timeout_hours"] <= 24
    assert predictor["memory"] in {"8Gi", "12Gi", "24Gi", "32Gi", "48Gi", "64Gi", "90Gi", "96Gi", "180Gi"}


def test_predictor_declares_the_column_the_built_in_writes():
    assert _decorator_kwargs("predictor.py", "predictor")["outputs"] == {"score": "number"}


def test_form_settings_match_the_built_in():
    config = json.loads((ROOT / "config.json").read_text())
    names = {i["name"]: i for i in config["inputs"]}
    assert set(names) == {"saprotModel", "csvFile", "sequenceColumn", "propertyColumn"}
    assert names["saprotModel"]["options"] == ["Official pretrained SaProt (35M)", "Official pretrained SaProt (650M)"]
    import saprot_port

    assert list(saprot_port.BASE_MODELS) == names["saprotModel"]["options"]
