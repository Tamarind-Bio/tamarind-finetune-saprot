"""Reporting for the SaProt trainer: one shim on the funnel every metric already goes through.

SaprotHub's AbstractModel.log_info(info) is called with every training loss (once per micro-batch), every
validation dict (twice per epoch) and the test dict, and then does nothing because the config has logger: False.
`Tracker.install()` replaces it with a function that reports through tm_track, and wraps the one place the adapter is
saved (SaprotBaseModel.save_checkpoint, called by check_save_condition when the validation loss improves) so that each
improvement also becomes a tm.checkpoint holding the COMPLETE adapter.

Names. The built-in's `valid_loss` / `test_loss` are mean SQUARED error (torchmetrics.MeanSquaredError() with its
default squared=True), although its logs and model card call them RMSE. They are reported as val/mse and test/mse.

    train_loss -> train/loss    valid_loss -> val/mse        test_loss -> test/mse
    (lr)       -> train/lr      valid_spearman -> val/spearman   test_spearman -> test/spearman
    (epoch)    -> epoch         valid_R2 -> val/r2           test_R2 -> test/r2
                                valid_pearson -> val/pearson  test_pearson -> test/pearson

Selection is the built-in's: the adapter is kept when the validation loss (MSE) improves, and the final test runs on
that adapter. The objective is therefore val/mse (min): the registered checkpoint is the one that was tested.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import tm_track

VALID_NAMES = {
    "valid_loss": "val/mse",
    "valid_spearman": "val/spearman",
    "valid_R2": "val/r2",
    "valid_pearson": "val/pearson",
}
TEST_NAMES = {
    "test_loss": "test/mse",
    "test_spearman": "test/spearman",
    "test_R2": "test/r2",
    "test_pearson": "test/pearson",
}
OBJECTIVE = ("val/mse", "min")


class Tracker:
    def __init__(self, *, total_steps: int, canonical_base: str, export: Callable[[Path, Path, str], None],
                 sidecar_extra: dict[str, Any] | None = None) -> None:
        self.stride = tm_track.Stride(total_steps=total_steps, max_points=2000)
        self.best = tm_track.Best(*OBJECTIVE)
        self.canonical_base = canonical_base
        self.export = export
        self.sidecar = {
            "tool": "saprot-finetune",
            "format": 1,
            "task": "regression",
            "baseModel": canonical_base,
            "trainingDataType": "AA",
            **(sidecar_extra or {}),
        }
        self.last_valid: dict[str, float] = {}
        self.final_test: dict[str, float] = {}
        self.checkpoints = 0
        self.skipped = 0  # saves whose validation loss was not a finite number: never recorded
        self._acc: tuple[int, float, int, float | None, float | None] | None = None  # step, sum, count, lr, epoch

    # ------------------------------------------------------------------ the log_info replacement
    def on_info(self, model: Any, info: dict[str, Any]) -> None:
        if "train_loss" in info:
            self._train(model, info["train_loss"])
            return
        self.flush()
        if any(k in VALID_NAMES for k in info):
            metrics = {VALID_NAMES[k]: v for k, v in info.items() if k in VALID_NAMES}
            metrics["epoch"] = float(getattr(model, "epoch", 0))
            tm_track.log(metrics, step=int(model.step))
            self.last_valid = tm_track.numeric(metrics)
        elif any(k in TEST_NAMES for k in info):
            self.final_test = tm_track.numeric({TEST_NAMES[k]: v for k, v in info.items() if k in TEST_NAMES})

    def _train(self, model: Any, loss: Any) -> None:
        step = int(model.step)
        value = tm_track._as_float(loss)
        if value is None:
            return
        if self._acc is not None and self._acc[0] != step:
            self.flush()
        lr = None
        try:
            lr = float(model.lr_scheduler.get_last_lr()[0])
        except Exception:  # noqa: BLE001
            lr = None  # a scheduler without get_last_lr: report the loss without a learning rate
        if self._acc is None:
            self._acc = (step, value, 1, lr, float(getattr(model, "epoch", 0)))
        else:
            s, total, n, _, e = self._acc
            self._acc = (s, total + value, n + 1, lr, e)

    def flush(self) -> None:
        """Report the mean training loss of the micro-batches that share one optimizer step."""
        if self._acc is None:
            return
        step, total, n, lr, epoch = self._acc
        self._acc = None
        if not self.stride(step):
            return
        out = {"train/loss": total / n}
        if lr is not None:
            out["train/lr"] = lr
        if epoch is not None:
            out["epoch"] = epoch
        tm_track.log(out, step=step)

    # ------------------------------------------------------------------ checkpoint on a saved adapter
    def on_saved(self, model: Any, save_path: str) -> None:
        metrics = dict(self.last_valid)
        step = int(model.step)
        if OBJECTIVE[0] not in metrics:
            # The trainer saved this adapter on a validation loss that is NaN or infinite (its rule keeps the FIRST
            # validation whatever it is). A checkpoint without the objective cannot be selected, and a diverged adapter
            # must not become the registered model: record nothing, and train.py fails the run if nothing else was recorded.
            self.skipped += 1
            print(f"Not recording the adapter saved at step {step}: its validation loss is not a finite number.")
            return
        self.best.update(metrics, step)
        tm_track.save_checkpoint(
            step,
            metrics,
            lambda path: self.export(Path(save_path), path, self.canonical_base),
            sidecar=self.sidecar,
        )
        self.checkpoints += 1

    # ------------------------------------------------------------------ end of run
    def finish(self) -> None:
        self.flush()
        if self.final_test:
            tm_track.log_final(self.final_test, best_step=self.best.step)

    # ------------------------------------------------------------------ install
    def install(self) -> Tracker:
        """Patch the two SaprotHub methods (class level, so the model reloaded for the final test is covered)."""
        from model.abstract_model import AbstractModel
        from model.saprot.base import SaprotBaseModel

        import saprot  # noqa: F401  puts saprot/ on sys.path

        tracker = self
        original_save = SaprotBaseModel.save_checkpoint

        def log_info(self, info):
            tracker.on_info(self, info)

        def save_checkpoint(self, save_path, save_info=None, save_weights_only=True):
            original_save(self, save_path, save_info, save_weights_only)
            tracker.on_saved(self, save_path)

        AbstractModel.log_info = log_info
        SaprotBaseModel.save_checkpoint = save_checkpoint
        return self
