"""The saprot-finetune training path, ported from the built-in tool.

Ported from tamarind-utils (pin 902329d6fde8543587ff656785029af3b68cfbf8):
  run_scripts/run_saprot-finetune.py   train() and the helpers it calls (lines 225-302, 585-976), regression only
  get_inputs.py                        saprot_finetune() input preparation (lines 17933-17951)
  tool_scripts/run-saprot-finetune.sh  the flags it passes (--data_type "Multiple AA Sequences")
The notebook-derived branches that the built-in cannot reach (classification, pairs, structures, Drive downloads,
Colab widgets) are dropped. Hyperparameters, seeds, split and batch-size rules are unchanged.

What differs from the built-in is listed in README.md ("Differences from the built-in tool"). In this file:
  * the base model is read from a baked directory (SAPROT_BASE_ROOT) instead of a staged copy;
  * the work folder is a temp dir instead of the job folder;
  * a run without CUDA is refused unless TM_ALLOW_CPU=1 (the smoke test), and then runs in fp32.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from csv_io import read_csv_keep_sequences, rename_selected_columns  # noqa: E402  (after the sys.path line above)

# Form label -> Hub id (run_saprot-finetune.py:726-730). The form offers exactly these two.
BASE_MODELS = {
    "Official pretrained SaProt (35M)": "westlake-repl/SaProt_35M_AF2",
    "Official pretrained SaProt (650M)": "westlake-repl/SaProt_650M_AF2",
}
DEFAULT_BASE_LABEL = "Official pretrained SaProt (35M)"

# Where the Dockerfile bakes the weights. One function maps a Hub id to that directory, and it is used by the
# trainer AND the predictor, so the two cannot disagree about where the base lives.
BASE_ROOT = Path(os.environ.get("SAPROT_BASE_ROOT", "/opt/saprot"))

# run_saprot-finetune.py:585-600 (the "ADVANCED CONFIG" block)
SEED = 20000812
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
VAL_CHECK_INTERVAL = 0.5
TASK_NAME = "demo"
GPU_BATCH_SIZE_BY_NAME = {"Tesla T4": 2, "NVIDIA L4": 2, "NVIDIA A100-SXM4-40GB": 4}
DEFAULT_GPU_BATCH_SIZE = 2

# Names the training path reads from input.csv: `sequence` and `label`, plus `protein`, which build_sa_dataset folds
# into `sequence` (run_saprot-finetune.py get_SA_sequence_by_data_type). The selected columns win over any other column
# that carries one of them.
TRAINING_RESERVED_NAMES = ("sequence", "label", "protein")


def num_workers() -> int:
    """2 as in the built-in. SAPROT_NUM_WORKERS exists for the macOS smoke test (LMDB handles do not spawn)."""
    return int(os.environ.get("SAPROT_NUM_WORKERS", "2"))


def hub_id_from(name_or_path: str) -> str:
    """The Hub id an adapter's base_model_name_or_path names (get_base_model, run_saprot-finetune.py:459-473)."""
    if "SaProt_650M_AF2" in name_or_path:
        return "westlake-repl/SaProt_650M_AF2"
    if "SaProt_35M_AF2" in name_or_path:
        return "westlake-repl/SaProt_35M_AF2"
    raise RuntimeError('Please ensure the base model is "SaProt_650M_AF2" or "SaProt_35M_AF2"')


def staged_base(hub_id: str) -> str:
    """The baked directory of a Hub id. Raises when the weights are not there instead of reaching for the network."""
    local = BASE_ROOT / hub_id.split("/")[-1]
    if not (local / "config.json").is_file():
        raise FileNotFoundError(
            f"SaProt base model {hub_id} is not baked at {local} (expected config.json there). "
            "The image bakes it at build time; set SAPROT_BASE_ROOT to the directory that holds it."
        )
    return str(local)


# --------------------------------------------------------------------------------------------- data preparation

def prepare_input_csv(csv_path: str | os.PathLike[str], sequence_column: str, property_column: str, work: Path) -> Path:
    """get_inputs.saprot_finetune (get_inputs.py:17933-17951): rename the two columns, drop empty rows, write input.csv
    WITH the index (the built-in does, which is where an `unnamed: 0` column in its files comes from)."""
    df = read_csv_keep_sequences(csv_path, sequence_column)  # a sequence named NA is a sequence, not a missing value
    df = rename_selected_columns(df, sequence_column, property_column, reserved=TRAINING_RESERVED_NAMES)
    df = df.dropna(how="all")
    target = work / "input.csv"
    df.to_csv(target)
    return target


def trains_in_fp16() -> bool:
    """True when the run trains in half precision: the GPU path (`precision: 16`); the CPU smoke test runs fp32."""
    import torch

    return bool(torch.cuda.is_available())


def build_sa_dataset(input_csv: Path, dataset_dir: Path, fp16_labels: bool = False):
    """get_SA_sequence_by_data_type(for_training=True) for "Multiple AA Sequences" (run_saprot-finetune.py:270-302).

    Returns (dataset csv path, the staged DataFrame with AA sequences, before the '#' interleave).
    """
    import pandas as pd

    from saprot_split import require_sequence_columns, stage_training_rows, validate_label_and_stage

    df = read_csv_keep_sequences(input_csv, "sequence")  # input.csv was written with the column renamed to `sequence`
    df.columns = df.columns.str.lower()
    df = df.rename(columns={"protein_1": "sequence_1", "protein_2": "sequence_2", "protein": "sequence"})
    require_sequence_columns(list(df.columns), pair=False)

    n_rows = len(df)
    df = stage_training_rows(df, pair=False, fp16_labels=fp16_labels)
    if len(df) < n_rows:
        print(f"Skipped {n_rows - len(df)} of {n_rows} rows missing a sequence or label.")
    staged_aa = df.copy()

    for index, value in df["sequence"].items():
        sa_seq = ""
        for aa in value:
            sa_seq += aa + "#"
        df.at[index, "sequence"] = sa_seq

    dataset_dir.mkdir(parents=True, exist_ok=True)
    target = dataset_dir / "input.csv"
    df.to_csv(target, index=None)

    check = pd.read_csv(target)
    check.columns = check.columns.str.lower()
    validate_label_and_stage(check)
    return target, staged_aa


def accumulate_grad_samples(num_samples: int) -> int:
    """run_saprot-finetune.py:754-769"""
    if num_samples > 3200:
        return 64
    if 1600 < num_samples <= 3200:
        return 32
    if 800 < num_samples <= 1600:
        return 16
    if 400 < num_samples <= 800:
        return 8
    if 200 < num_samples <= 400:
        return 4
    if 100 < num_samples <= 200:
        return 2
    return 1


def steps_per_epoch(n_train: int, batch_size: int, accumulate: int) -> int:
    import math

    return max(1, math.ceil(math.ceil(n_train / batch_size) / accumulate))


# --------------------------------------------------------------------------------------------- the run

def export_adapter(src: Path, dst: Path, canonical_base: str) -> None:
    """The files the built-in copies into out/ (run_saprot-finetune.py:936-957), plus the Hub id put back in
    adapter_config.json (:959-974): PEFT recorded the local base directory, which means nothing to anyone else."""
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors", "README.md"):
        source = src / name
        if source.exists():
            shutil.copy2(source, dst / name)
        else:
            print(f"File not found: {source}")
    (dst / "metadata.json").write_text(json.dumps({"training_data_type": "AA"}, indent=4))
    config_path = dst / "adapter_config.json"
    if config_path.exists():
        cfg = json.loads(config_path.read_text())
        if cfg.get("base_model_name_or_path") != canonical_base:
            cfg["base_model_name_or_path"] = canonical_base
            config_path.write_text(json.dumps(cfg, indent=2))


def build_config(base_dir: str, canonical_base: str, work: Path, epochs: int, learning_rate: float):  # -> (config, meta)
    """The trainer config of train() (run_saprot-finetune.py:731-868)."""
    import lmdb
    import torch
    from easydict import EasyDict

    import saprot  # noqa: F401  puts saprot/ on sys.path, which is how the vendored modules import each other
    from saprot.config.config_dict import Default_config

    config = copy.deepcopy(Default_config)
    config.setting.run_mode = "train"
    config.setting.seed = SEED

    size = "650M" if canonical_base.endswith("SaProt_650M_AF2") else "35M"
    model_name = f"Model-{TASK_NAME}-{size}"

    config.model.model_py_path = "saprot/saprot_regression_model"
    config.model.kwargs.config_path = base_dir
    config.dataset.kwargs.tokenizer = base_dir
    config.model.save_path = str(work / "model" / "regression" / "Local" / model_name)

    config.model.kwargs.extra_config = {}
    config.model.kwargs.extra_config.attention_probs_dropout_prob = 0
    config.model.kwargs.extra_config.hidden_dropout_prob = 0

    config.model.kwargs.lora_kwargs = EasyDict(
        {"is_trainable": True, "num_lora": 1, "r": LORA_R, "lora_dropout": LORA_DROPOUT, "lora_alpha": LORA_ALPHA,
         "config_list": []}
    )

    lmdb_root = work / "LMDB" / TASK_NAME
    config.dataset.dataset_py_path = "saprot/saprot_regression_dataset"
    config.dataset.train_lmdb = str(lmdb_root / "train")
    config.dataset.valid_lmdb = str(lmdb_root / "valid")
    config.dataset.test_lmdb = str(lmdb_root / "test")
    config.dataset.dataloader_kwargs.num_workers = num_workers()

    # batch size: by GPU name, and accumulation by the number of LMDB entries ("Adaptive"; entries include the
    # `length` key, as in the built-in)
    if torch.cuda.is_available():
        gpu_batch = GPU_BATCH_SIZE_BY_NAME.get(torch.cuda.get_device_name(0), DEFAULT_GPU_BATCH_SIZE)
    else:
        gpu_batch = DEFAULT_GPU_BATCH_SIZE
    config.dataset.dataloader_kwargs.batch_size = gpu_batch
    env = lmdb.open(config.dataset.train_lmdb, readonly=True)
    with env.begin() as txn:
        num_samples = txn.stat()["entries"]
    env.close()
    accumulate = max(int(accumulate_grad_samples(num_samples) / gpu_batch), 1)
    config.Trainer.accumulate_grad_batches = accumulate

    config.Trainer.accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    if not trains_in_fp16():
        config.Trainer.precision = 32  # smoke test only; the built-in trains in fp16 on the GPU
    config.Trainer.max_epochs = epochs
    config.model.lr_scheduler_kwargs.init_lr = learning_rate
    config.Trainer.limit_train_batches = 1.0
    config.Trainer.limit_val_batches = 1.0
    config.Trainer.limit_test_batches = 1.0
    config.Trainer.val_check_interval = VAL_CHECK_INTERVAL
    config.Trainer.strategy = {}

    return config, {"num_samples": num_samples, "gpu_batch_size": gpu_batch}


def run_training(
    *,
    base_label: str,
    epochs: int,
    learning_rate: float,
    csv_path: str | os.PathLike[str],
    sequence_column: str,
    property_column: str,
    work: Path,
    install_tracking: Callable[[dict[str, Any]], Any] | None = None,
    log_datasets: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """Train one adapter. `install_tracking(info)` is called after the data and step budget are known, before the
    trainer starts; `log_datasets(staged_df)` once the split exists."""
    import torch

    if not torch.cuda.is_available() and os.environ.get("TM_ALLOW_CPU") != "1":
        raise RuntimeError("SaProt fine-tuning needs a GPU (set TM_ALLOW_CPU=1 for the CPU smoke test only)")
    if base_label not in BASE_MODELS:
        raise ValueError(f"saprotModel must be one of {list(BASE_MODELS)}, got {base_label!r}")

    canonical_base = BASE_MODELS[base_label]
    base_dir = staged_base(canonical_base)

    work.mkdir(parents=True, exist_ok=True)
    input_csv = prepare_input_csv(csv_path, sequence_column, property_column, work)
    dataset_csv, staged_aa = build_sa_dataset(input_csv, work / "SaprotHub" / "datasets", fp16_labels=trains_in_fp16())
    if log_datasets is not None:
        log_datasets(staged_aa)

    import saprot  # noqa: F401
    from saprot.utils.construct_lmdb import construct_lmdb

    construct_lmdb(dataset_csv, work / "LMDB", TASK_NAME, "regression")

    config, meta = build_config(base_dir, canonical_base, work, epochs, learning_rate)
    n_train = int(meta["num_samples"]) - 1  # the LMDB's entry count includes its `length` key
    gpu_batch = int(meta["gpu_batch_size"])
    if install_tracking is not None:
        install_tracking(
            {
                "canonical_base": canonical_base,
                "total_steps": epochs * steps_per_epoch(n_train, gpu_batch, int(config.Trainer.accumulate_grad_batches)),
                "n_train": n_train,
                "gpu_batch_size": gpu_batch,
                "accumulate_grad_batches": int(config.Trainer.accumulate_grad_batches),
                "save_path": config.model.save_path,
            }
        )

    print("=" * 100)
    print(f"Training task type: regression\nDataset: {work / 'LMDB' / TASK_NAME}\nBase Model: {base_dir}")
    print("=" * 100)

    from saprot.scripts.training import finetune

    finetune(config)
    return {"canonical_base": canonical_base, "save_path": config.model.save_path, "n_train": n_train}
