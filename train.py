"""SaProt fine-tuning (LoRA, regression on amino-acid sequences). Port of the built-in saprot-finetune
(tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8: run_scripts/run_saprot-finetune.py train(),
saprot_split.py, get_inputs.py saprot_finetune), reporting through tm_track.

    python train.py          # on the platform: trains. With TAMARIND_MODE=predict: serves the trained adapter
                             # through predictor.py (the SDK switches inside @tm.training_run).
"""

import os
import shutil
import tempfile
from pathlib import Path

import tamarind as tm

import tm_track
from job_inputs import get_text, resolve_file


@tm.training_run(
    gpu="T4",
    memory="24Gi",
    cpu=3,
    timeout_hours=24,
    hyperparameters={
        "epochs": tm.Int(20, 1, description="Number of epochs to train the model for"),
        "learningRate": tm.Float(0.001, description="Model learning rate (constant: the built-in has no schedule)"),
    },
    objective=("val/mse", "min"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/mse"},
        {"type": "curve", "metric": "val/spearman"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "distribution", "metric": "val/mse"},
        {"type": "distribution", "metric": "val/spearman"},
        {"type": "scatter", "metric": "val/mse", "x": "learningRate"},
    ],
)
def main():
    hp = tm.hyperparameters()
    epochs = int(hp["epochs"])
    learning_rate = float(hp["learningRate"])

    csv_path = resolve_file("csvFile", extensions=("csv",))
    if csv_path is None:
        raise FileNotFoundError("no training CSV: the csvFile input was not supplied")
    sequence_column = get_text("sequenceColumn")
    property_column = get_text("propertyColumn")
    if not sequence_column or not property_column:
        raise ValueError("sequenceColumn and propertyColumn are required (the CSV headers of the sequence and the property)")
    base_label = get_text("saprotModel", default="Official pretrained SaProt (35M)")

    import saprot_port  # imports torch lazily inside
    from saprot_tracking import Tracker

    work = Path(os.environ.get("SAPROT_WORKDIR") or tempfile.mkdtemp(prefix="saprot-"))
    holder = {}

    def log_datasets(staged):
        # The split is count-based with a fixed seed (saprot_split.SPLIT_SEED), so it does not depend on any
        # hyperparameter: runs on the same CSV are scored on the same validation and test rows.
        for stage, role in (("train", "train"), ("valid", "validation"), ("test", "test")):
            tm_track.log_dataset_safe(staged[staged["stage"] == stage], role=role, key="sequence")

    def install(info):
        tm.base_model(info["canonical_base"])  # the baked base's Hub id, e.g. westlake-repl/SaProt_650M_AF2
        holder["tracker"] = Tracker(
            total_steps=info["total_steps"],
            canonical_base=info["canonical_base"],
            export=saprot_port.export_adapter,
            sidecar_extra={
                "loraRank": saprot_port.LORA_R,
                "loraAlpha": saprot_port.LORA_ALPHA,
                "loraDropout": saprot_port.LORA_DROPOUT,
                "epochs": epochs,
                "learningRate": learning_rate,
            },
        ).install()

    try:
        saprot_port.run_training(
            base_label=base_label,
            epochs=epochs,
            learning_rate=learning_rate,
            csv_path=csv_path,
            sequence_column=sequence_column,
            property_column=property_column,
            work=work,
            install_tracking=install,
            log_datasets=log_datasets,
        )
        tracker = holder["tracker"]
        tracker.finish()
        if tracker.checkpoints == 0:
            why = ("the validation loss was not a finite number (the run diverged: try a lower learning rate)"
                   if tracker.skipped else "no validation improved")
            raise RuntimeError(f"training finished without recording a checkpoint ({why})")
    finally:
        if not os.environ.get("SAPROT_WORKDIR"):
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
