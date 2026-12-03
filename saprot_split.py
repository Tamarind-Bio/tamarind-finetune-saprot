# Vendored from tamarind-utils run_scripts/saprot_split.py @ 902329d6fde8543587ff656785029af3b68cfbf8.
# Changes: TamarindInputError is defined here instead of imported from tamarind-utils exceptions.py, and
# stage_training_rows refuses a property value that is not a finite number (the pinned version let inf and text through) and,
# for a run that trains in fp16, one that overflows fp16 (the trainer casts the target to the output's dtype).
"""Train/valid/test stage assignment and dataset checks for saprot-finetune.

Kept free of saprot/torch imports so it is unit-testable; run_saprot-finetune.py imports it
as a sibling module (sys.path[0] is run_scripts/ when the wrapper runs the script by path,
the same way it already imports models_fetch).

How SaprotHub uses each stage (saprot/scripts/training.py finetune(), and every
saprot_*_model's on_validation_epoch_end / on_test_epoch_end):
  - valid: scored every val_check_interval; check_save_condition(valid_loss, mode="min")
    decides which checkpoint is saved. It is model selection, not the reported metric.
  - test:  scored once, after the best checkpoint is reloaded. Its Spearman/Pearson/R2/RMSE
    are what process_saprot_finetune parses and what the customer sees.
Neither may be empty: an empty valid set leaves nothing to select a checkpoint on, and an
empty test set leaves nothing to report, which is why the SaprotHub dataset check refuses it.
"""

import numpy as np
import pandas as pd


class TamarindInputError(Exception):
    """A problem with the user's input data (the built-in tool's exception class; a plain Exception here)."""


STAGES = ("train", "valid", "test")

# Proportions. The previous per-row draw used train/test/valid = 75/20/5. Test stays at 20%
# because it is the customer-facing metric, and a correlation over fewer points is noisier.
# Valid goes from 5% to 10%: it picks the saved checkpoint, and at 5% it was a single row
# for every dataset under 30 rows. Train takes the remainder (70%).
TEST_FRACTION = 0.20
VALID_FRACTION = 0.10

# Minimum per held-out stage. Test needs 2 rows: Spearman/Pearson over one point is nan,
# which the job reports as "correlations unavailable" (utils.build_saprot_finetune_info).
MIN_TEST_ROWS = 2
MIN_VALID_ROWS = 1

# Smallest dataset we will split. The arithmetic floor is 4 (1 train + 1 valid + 2 test),
# but a run that small completes with metrics that mean nothing. At 10 rows the split is
# 7/1/2: every stage populated, the test correlation defined, and train at least 7.
MIN_TRAINING_ROWS = 10

SPLIT_SEED = 42


def _half_up(x):
    # Explicit half-up rounding: Python's round() is banker's rounding (round(2.5) == 2),
    # which would make the counts depend on parity in a way nobody reading the fractions
    # above would expect.
    return int(np.floor(x + 0.5))


def stage_counts(n):
    """Return (n_train, n_valid, n_test) for a dataset of n rows.

    Raises TamarindInputError when n is below MIN_TRAINING_ROWS.
    """
    if n < MIN_TRAINING_ROWS:
        raise TamarindInputError(
            f"Fine-tuning needs at least {MIN_TRAINING_ROWS} labeled rows (each with a sequence "
            f"and a property value) to split into train, valid and test sets, but the CSV has "
            f"{n}. Add more labeled sequences."
        )
    n_valid = max(MIN_VALID_ROWS, _half_up(VALID_FRACTION * n))
    n_test = max(MIN_TEST_ROWS, _half_up(TEST_FRACTION * n))
    n_train = n - n_valid - n_test
    if n_train < 1:  # unreachable at MIN_TRAINING_ROWS; kept so a lowered floor fails loudly
        raise ValueError(f"split of {n} rows left no training rows ({n_valid} valid, {n_test} test)")
    return n_train, n_valid, n_test


def assign_stages(n, seed=SPLIT_SEED):
    """Return an array of n stage labels, one per row, in the rows' original order.

    Count-based rather than a per-row draw: the rows are shuffled with a fixed seed and the
    first n_valid positions become valid, the next n_test test, the rest train. Every stage
    therefore gets exactly its count, and the same n always yields the same assignment.
    The labels are written back by position, so the CSV keeps its input row order.
    """
    _, n_valid, n_test = stage_counts(n)
    order = np.random.RandomState(seed).permutation(n)
    stages = np.empty(n, dtype=object)
    stages[order[:n_valid]] = "valid"
    stages[order[n_valid:n_valid + n_test]] = "test"
    stages[order[n_valid + n_test:]] = "train"
    return stages


def _sequence_columns(pair):
    return ("sequence_1", "sequence_2") if pair else ("sequence",)


def _present(col):
    """True where a cell holds a value: not null and not blank once stripped."""
    return col.notna() & (col.astype(str).str.strip() != "")


def stage_training_rows(df, pair=False, seed=SPLIT_SEED, fp16_labels=False):
    """Keep the usable training rows of df and assign each a stage.

    A row is usable when every sequence column and the label are present. get_inputs only
    drops rows that are empty in EVERY column, so a row with a sequence but no label (or the
    reverse) reaches here; counted into the split it could become the only valid row or one
    of the two test rows, leaving a held-out set that is empty after filtering or scores nan.
    Unusable rows are dropped, matching how the other finetune inputs treat incomplete rows
    (get_inputs balm_finetune, plm_inference), and MIN_TRAINING_ROWS applies to what is left,
    so too few usable rows is refused with the same customer-facing error as too few rows.

    `fp16_labels` is True when the run trains in half precision (a GPU run): a target the fp16 format cannot hold is refused too.

    Returns a new DataFrame, re-indexed from 0, with a stage column.
    """
    _require_label_column(df)
    usable = _present(df["label"])
    for c in _sequence_columns(pair):
        usable &= _present(df[c])
    out = df.loc[usable].reset_index(drop=True)
    require_finite_labels(out["label"], fp16=fp16_labels)
    out["stage"] = assign_stages(len(out), seed=seed)
    return out


def require_finite_labels(label, fp16=False):
    """Refuse a property column holding anything but finite numbers (inf, -inf, text).

    A row with a blank or missing value was already dropped. An infinite value would reach the loss and the validation
    metric, and a text value would fail much later inside the data loader; both are refused here with the row numbers
    (1-based, counting the rows that remain after blank ones were dropped).

    With `fp16` (the run trains in half precision), a finite value that rounds to infinity in fp16 (beyond 65504 in
    magnitude) is refused too: the regression loss casts the target to the model output's dtype, which is fp16 under
    mixed precision, so such a target became infinite and so did the loss and every reported metric. Smaller values are
    left alone (they lose precision there, as in the built-in).
    """
    numeric = pd.to_numeric(label, errors="coerce").to_numpy(dtype=float)
    bad = np.flatnonzero(~np.isfinite(numeric))
    if len(bad):
        shown = ", ".join(f"row {i + 1}: {label.iloc[i]!r}" for i in bad[:5])
        more = f" (and {len(bad) - 5} more)" if len(bad) > 5 else ""
        raise TamarindInputError(
            f"The property column has {len(bad)} value(s) that are not finite numbers ({shown}{more}). "
            "Remove or fix those rows: infinite and text values cannot be used as a regression target."
        )
    if fp16:
        with np.errstate(over="ignore"):
            too_big = np.flatnonzero(~np.isfinite(numeric.astype(np.float16)))
        if len(too_big):
            shown = ", ".join(f"row {i + 1}: {label.iloc[i]!r}" for i in too_big[:5])
            more = f" (and {len(too_big) - 5} more)" if len(too_big) > 5 else ""
            raise TamarindInputError(
                f"The property column has {len(too_big)} value(s) too large for half-precision training, which holds "
                f"magnitudes up to 65504 ({shown}{more}). Rescale the property (divide by a constant, or take a log) "
                "or remove those rows: such a target becomes infinite and so does the loss."
            )


def require_sequence_columns(columns, pair):
    """Refuse a dataset missing the sequence column(s) the job settings named."""
    cols = set(columns)
    missing = [c for c in _sequence_columns(pair) if c not in cols]
    if missing:
        raise TamarindInputError(
            "The CSV has no column matching the sequence column selected for this job "
            f"(expected {', '.join(missing)} after renaming). Columns found: {', '.join(map(str, columns))}"
        )


def _require_label_column(df):
    if "label" not in df.columns:
        raise TamarindInputError(
            "The CSV has no column matching the property column selected for this job. "
            f"Columns found: {', '.join(map(str, df.columns))}"
        )


def validate_label_and_stage(df):
    """Refuse a training dataset without a label column or without all three stages.

    Replaces two bare asserts: an AssertionError surfaces to the customer as "Internal
    Error", while a TamarindInputError reaches the job's reason.
    """
    _require_label_column(df)
    if "stage" not in df.columns:
        raise TamarindInputError(
            "The CSV has no stage column; each row needs a stage of train, valid or test."
        )
    present = set(df["stage"].dropna().unique())
    missing = [s for s in STAGES if s not in present]
    if missing:
        raise TamarindInputError(
            f"The dataset has no rows in the {', '.join(missing)} stage; train, valid and "
            "test each need at least one row."
        )
