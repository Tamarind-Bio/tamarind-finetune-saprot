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


@pytest.mark.parametrize("value,fp16,refused", [
    (65504.0, True, False),    # the largest fp16 number
    (65519.0, True, False),    # rounds down to 65504
    (-65504.0, True, False),
    (65520.0, True, True),     # rounds to infinity in fp16: the target (cast to the output's dtype) and the loss turn infinite
    (100000.0, True, True),
    (-1e5, True, True),
    (100000.0, False, False),  # fp32 (the CPU smoke path) holds it
    (1e30, False, False),
])
def test_a_target_that_overflows_fp16_is_refused_only_when_training_in_fp16(value, fp16, refused):
    labels = [0.1 * i for i in range(11)] + [value]
    if refused:
        with pytest.raises(saprot_split.TamarindInputError, match=r"too large for half-precision.*row 12"):
            saprot_split.stage_training_rows(_table(labels), fp16_labels=fp16)
    else:
        assert len(saprot_split.stage_training_rows(_table(labels), fp16_labels=fp16)) == 12


def test_run_training_checks_the_target_range_for_the_precision_it_will_use(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import saprot_port

    base = tmp_path / "base" / "SaProt_35M_AF2"
    base.mkdir(parents=True)
    (base / "config.json").write_text("{}")
    monkeypatch.setattr(saprot_port, "BASE_ROOT", tmp_path / "base")
    monkeypatch.setenv("TM_ALLOW_CPU", "1")
    monkeypatch.setattr(saprot_port, "trains_in_fp16", lambda: True)  # what a GPU run reports
    csv = tmp_path / "in.csv"
    csv.write_text("\n".join(["seq,y"] + [f"ACDEFG,{100000 if i == 3 else 0.1 * i}" for i in range(12)]) + "\n")
    with pytest.raises(saprot_split.TamarindInputError, match="too large for half-precision"):
        saprot_port.run_training(base_label="Official pretrained SaProt (35M)", epochs=1, learning_rate=1e-4, csv_path=csv,
                                 sequence_column="seq", property_column="y", work=tmp_path / "work")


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


def _csv_with_extra_column(path, extra, position, n=12):
    """name, seq, score plus one more column called `extra`, placed before or after the selected ones. The extra column
    holds DIFFERENT valid data (other sequences, other numbers), so reading it by mistake changes the result."""
    columns = ["name", "seq", "score"]
    columns.insert(1 if position == "before" else 3, extra)
    other_is_sequence = extra.lower() in ("sequence", "protein")
    cell = {
        "name": lambda i: f"r{i}",
        "seq": lambda i: "ACDEFG",
        "score": lambda i: 0.1 * i,
        extra: lambda i: "WWWWWW" if other_is_sequence else 100 + i,
    }
    rows = [",".join(str(cell[c](i)) for c in columns) for i in range(n)]
    path.write_text("\n".join([",".join(columns)] + rows) + "\n")
    return path, (lambda i: "WWWWWW" if other_is_sequence else str(100 + i))


@pytest.mark.parametrize("position", ["before", "after"])
@pytest.mark.parametrize("extra", ["label", "Label", "sequence", "Sequence", "protein"])
def test_training_reads_the_selected_columns_when_another_column_has_a_reserved_name(tmp_path, extra, position):
    # pandas keeps the FIRST of two same-named columns: with the extra column first, training read it instead of `score`
    import saprot_port

    csv, other = _csv_with_extra_column(tmp_path / "in.csv", extra, position)
    prepared = saprot_port.prepare_input_csv(csv, "seq", "score", tmp_path)
    _, staged = saprot_port.build_sa_dataset(prepared, tmp_path / "datasets")
    assert set(staged["sequence"]) == {"ACDEFG"}
    assert sorted(float(v) for v in staged["label"]) == pytest.approx([0.1 * i for i in range(12)])
    carried = staged[f"{extra.lower()}.1"]  # the built-in's name for it when it came second; kept, never read as data
    assert sorted(str(v) for v in carried) == sorted(other(i) for i in range(12))


@pytest.mark.parametrize("seq_col,prop_col", [("sequence", "label"), ("label", "sequence")])
def test_selected_columns_that_carry_the_reserved_names_themselves_are_read_as_selected(tmp_path, seq_col, prop_col):
    # `sequence`/`label` selected as themselves, and swapped (the sequences live in a column called `label`)
    import saprot_port

    header = ["name"] + sorted({seq_col, prop_col})
    rows = [",".join([f"r{i}"] + [("ACDEFG" if c == seq_col else str(0.1 * i)) for c in header[1:]]) for i in range(12)]
    csv = tmp_path / "in.csv"
    csv.write_text("\n".join([",".join(header)] + rows) + "\n")
    prepared = saprot_port.prepare_input_csv(csv, seq_col, prop_col, tmp_path)
    _, staged = saprot_port.build_sa_dataset(prepared, tmp_path / "datasets")
    assert set(staged["sequence"]) == {"ACDEFG"} and sorted(float(v) for v in staged["label"]) == pytest.approx(
        [0.1 * i for i in range(12)]
    )


def test_training_refuses_one_column_selected_as_both_sequence_and_property(tmp_path):
    import saprot_port

    csv, _ = _csv_with_extra_column(tmp_path / "in.csv", "other", "after")
    with pytest.raises(ValueError, match="both name the column 'seq'"):
        saprot_port.prepare_input_csv(csv, "seq", "seq", tmp_path)


def _stub_predictor():
    torch = pytest.importorskip("torch")
    import predictor

    seen = []

    def tokenizer(text, return_tensors="pt"):
        seen.append(text)
        return {"input_ids": torch.zeros(1, 3)}

    model = predictor.SaprotRegressionPredictor()
    model.tokenizer, model.device, model.model = tokenizer, "cpu", lambda encoded: torch.tensor([0.5])
    return model, seen


@pytest.mark.parametrize("position", ["before", "after"])
@pytest.mark.parametrize("extra", ["sequence", "Sequence", "SEQUENCE", "label", "protein"])
def test_predictor_scores_the_selected_column_when_another_column_has_a_reserved_name(tmp_path, extra, position):
    # `sequence` in any case clashes (it is the name the predictor reads); `label` and `protein` are reserved only in
    # training, so they are carried through under their own name
    csv, other = _csv_with_extra_column(tmp_path / "q.csv", extra, position, n=2)
    model, seen = _stub_predictor()
    rows = model.predict({"csvFile": str(csv), "sequenceColumn": "seq"})
    assert seen == ["A#C#D#E#F#G#"] * 2 and [r["sequence"] for r in rows] == ["ACDEFG"] * 2
    carried = f"{extra.lower()}.1" if extra.lower() == "sequence" else extra
    assert [str(r[carried]) for r in rows] == [other(0), other(1)]


@pytest.mark.parametrize("text", ["name,seq\n", "name,seq\n,\n,\n"])  # header only; every row blank
def test_predictor_refuses_an_input_with_no_rows_left(tmp_path, text):
    csv = tmp_path / "q.csv"
    csv.write_text(text)
    model, _ = _stub_predictor()
    with pytest.raises(ValueError, match="no rows to predict"):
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


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), None])
def test_an_adapter_saved_on_a_non_finite_validation_loss_is_not_recorded(run_dir, bad):
    # SaprotHub's rule saves the FIRST validation whatever its value; the platform could not select such a checkpoint
    exported = []
    tracker = make_tracker(exported=exported)
    model = FakeModel()
    model.step = 3
    tracker.on_info(model, {"valid_loss": bad, "valid_spearman": 0.2})
    tracker.on_saved(model, "/work/adapter")
    assert tracker.checkpoints == 0 and tracker.skipped == 1 and exported == []
    assert tracker.best.step is None and not (run_dir / "checkpoints.jsonl").exists()
    model.step = 5  # a later finite validation that the trainer does save is recorded as before
    tracker.on_info(model, {"valid_loss": 0.4})
    tracker.on_saved(model, "/work/adapter")
    assert tracker.checkpoints == 1 and tracker.best.step == 5 and len(exported) == 1


def test_a_non_finite_validation_never_overwrites_the_last_finite_adapter_or_the_trainers_best(run_dir, tmp_path):
    # check_save_condition sets its best value to the NaN BEFORE it saves; the wrapper must refuse before touching the file
    adapter = tmp_path / "adapter_model.safetensors"
    writes = []

    def original_save(model, save_path, save_info, save_weights_only):
        writes.append(model.step)
        adapter.write_text(f"weights@{model.step}")

    exported = []
    tracker = make_tracker(exported=exported)
    model = FakeModel()

    model.step = 4  # a finite improvement: saved and recorded
    tracker.on_info(model, {"valid_loss": 0.5})
    model.best_value = 0.5
    tracker.guarded_save(original_save, model, str(tmp_path))
    assert adapter.read_text() == "weights@4" and tracker.checkpoints == 1 and tracker.best.step == 4

    model.step = 6  # NaN "improves" in the trainer's eyes: it sets best_value to NaN and calls the save
    tracker.on_info(model, {"valid_loss": float("nan")})
    model.best_value = float("nan")
    tracker.guarded_save(original_save, model, str(tmp_path))
    assert adapter.read_text() == "weights@4" and writes == [4]  # the file was never touched
    assert tracker.checkpoints == 1 and tracker.skipped == 1 and tracker.best.step == 4 and len(exported) == 1
    assert model.best_value == 0.5  # the real best is back: a later worse validation is not an improvement

    model.step = 8  # a later finite improvement still saves and records
    tracker.on_info(model, {"valid_loss": 0.4})
    model.best_value = 0.4
    tracker.guarded_save(original_save, model, str(tmp_path))
    assert adapter.read_text() == "weights@8" and tracker.checkpoints == 2 and tracker.best.step == 8


def test_a_non_finite_FIRST_validation_saves_nothing_and_leaves_the_trainers_best_unset(run_dir, tmp_path):
    adapter = tmp_path / "adapter_model.safetensors"
    tracker = make_tracker()
    model = FakeModel()
    model.step = 3
    tracker.on_info(model, {"valid_loss": float("inf")})
    model.best_value = float("inf")
    tracker.guarded_save(lambda *args: adapter.write_text("diverged"), model, str(tmp_path))
    assert not adapter.exists() and tracker.checkpoints == 0 and tracker.skipped == 1
    assert model.best_value is None  # unset again: the next finite validation is saved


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
