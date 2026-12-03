# SaProt Finetuning

Finetune SaProt on your own data on Tamarind, watch the validation curves live, compare runs in Experiments, and run the
trained model. Open source; fork it to change the training.

This is the Tamarind built-in `saprot-finetune` tool, rebuilt as a custom finetuning tool so its runs report to the
Experiments page. The training algorithm, defaults and data preparation are the built-in's; the differences are listed
below.

## What it trains

A LoRA adapter (rank 8, alpha 16, dropout 0) on top of SaProt 35M or 650M that regresses one numeric property of a
protein from its amino-acid sequence. You supply a CSV with a sequence column and a property column. The tool is
regression only and structure-blind: each residue is followed by `#` (SaProt's "no structure" token), exactly as the
built-in does for its `Multiple AA Sequences` data type.

The CSV is split 70 / 10 / 20 into train / validation / test, count-based and shuffled with a fixed seed (42), so the
split depends only on the data and the row count (at least 10 usable rows are needed; rows with an empty sequence or
property are dropped first). Validation picks the adapter; test is scored once, on the adapter that was kept.

### Input format

One CSV with a header row. Any columns may be present; two are used, and you name them in the settings:

```csv
name,sequence,score
toy_00,FPCDVENWCTHCDQQDIDVQCWEIWCWWPCICVFLQFVEWLVGEWWHNEVDWCYHSVQMRWRNLI,1.0059
toy_01,DWLTSMRLYDETQGMFSQCDVWMMNYSWRDDKSDCLWRLPNARNGYESCHLFIPPSDGRPVK,0.6029
```

(`sequenceColumn` = `sequence`, `propertyColumn` = `score`.) At least 10 rows with both a sequence and a number are needed.
For predictions, the CSV needs only the sequence column.

## Settings

| Setting | Kind | Default | Meaning |
|---|---|---|---|
| `saprotModel` | input (dropdown) | `Official pretrained SaProt (35M)` | `... (35M)` or `... (650M)` |
| `csvFile` | input (file, `.csv`) | | training data |
| `sequenceColumn` | input (text) | | header of the sequence column |
| `propertyColumn` | input (text) | | header of the numeric property column |
| `epochs` | hyperparameter (int, min 1) | 20 | passes over the training rows |
| `learningRate` | hyperparameter (float) | 0.001 | constant learning rate (the built-in has no schedule) |

Fixed, as in the built-in: seed 20000812, AdamW (weight decay 0.01), batch size by GPU (2 on a T4 or L4, 4 on a 40 GB
A100), gradient accumulation by the number of training rows (1 up to 64), fp16, two validations per epoch.

## What it reports

- Live, per optimizer step (decimated to at most about 2,000 points): `train/loss` (mean of the micro-batches of the
  step), `train/lr`, `epoch`.
- Live, twice per epoch: `val/mse`, `val/spearman`, `val/pearson`, `val/r2`.
- **Objective: `val/mse`, min.** A checkpoint is recorded whenever `val/mse` improves, which is exactly when the built-in
  keeps a new adapter, so the registered model is the adapter the built-in would ship. The final test then runs on that
  adapter, so the test numbers describe the registered weights.
- Final, logged at the best checkpoint's step (so the model card carries them) and as a summary: `test/mse`,
  `test/spearman`, `test/pearson`, `test/r2`.
- Datasets (`tm.log_dataset`, keyed on the sequence): `train`, `validation`, `test`. The split does not depend on any
  hyperparameter, so runs on the same CSV are scored on the same rows and can be ranked together.

**`val/mse` and `test/mse` are mean squared error.** The built-in's logs and model card call the same number "RMSE" and
store it as `rmse`; it is `torchmetrics.MeanSquaredError()` with its default, which returns the squared error. This tool
reports it under its true name. Take a square root yourself if you want RMSE.

`val/spearman` is undefined (and not reported) when the validation set has fewer than two rows, which happens below about
20 rows; `val/mse`, the objective, is always defined.

## Serving the model

`@tm.predictor`: inputs `csvFile` (a CSV with sequences) and `sequenceColumn`; output `predictions.csv` with the
prediction in the column **`score`**, next to every column of your CSV (headers lower-cased, as the built-in does) and the
`sequence`. Models trained by this tool only. A `score` column already in your CSV is overwritten, as in the built-in.

## Differences from the built-in Tamarind tool

Only changes the platform forces or that tracking needs:

- **The `baseModel` input is called `saprotModel`.** A custom tool that serves its models cannot have a setting named `baseModel` (nor `model`, `modelId`, `trainingJob` or `task`): the platform reads a submit that sets one as attaching a finetuned model. Same dropdown, same options.
- **Memory 24Gi** (the built-in asked for 16Gi, which a custom tool cannot declare). GPU T4 and cpu 3 are unchanged.
- **`timeout_hours` 24**, the platform maximum (the built-in has no time limit). Run time is unmeasured here: a 650M model
  on a large CSV may not finish 20 epochs inside 24 hours; lower `epochs` for those.
- **`epochs` has a minimum of 1** (the form had none; 0 trained nothing and then failed to load an adapter).
- **Best adapter through `tm.checkpoint`.** The built-in copies the kept adapter into its output at the end; here every
  improvement is also a checkpoint holding the complete adapter (`adapter_config.json`, `adapter_model.safetensors`,
  `metadata.json`, `tamarind_sidecar.json`), because the platform registers exactly one checkpoint directory as the model.
- **A validation loss that is NaN or infinite never saves or registers an adapter.** SaprotHub's save rule counts NaN as an improvement
  (every comparison with NaN is false), records it as the best value, saves the adapter, and from then on treats every later validation
  as an improvement too. Here the save is refused before the adapter file is touched (the last finite adapter, the one registered, stays on
  disk and is the one the final test reloads), the trainer's best value is put back to the last finite one, and a later finite improvement
  saves as usual. If no finite validation was ever recorded the run fails with a message about divergence instead of registering an
  adapter the platform cannot rank.
- **`val/mse` / `test/mse` instead of `rmse`** (see above). The built-in's model card showed spearman, the squared error
  under the name `rmse`, r2 and pearson; they are now `test/spearman`, `test/mse`, `test/r2`, `test/pearson`.
- **Inputs:** a CSV file input plus two text inputs for the column names (custom tools have no column picker).
- **Base weights are baked in the image** at pinned revisions (35M `316cd40`, 650M `d9b9ad0`) and loaded by directory,
  instead of being staged from a private bucket at run time.
- **torch 2.2.0 / pytorch-lightning 2.1.3 / transformers 4.43.0 / peft 0.10.0**, the versions SaprotHub's `requirements.txt`
  pins. The built-in image installs torch 2.0.1 first and then those requirements; which torch it ended up with was not
  checked.
- **Prediction output:** no `unnamed: 0` index column, and `sequence` is the amino-acid sequence without the `#`s (the
  built-in's platform post-processing removed them). Rows with an empty sequence fail with the row numbers instead of an
  obscure tokenizer error.
- **A sequence named `NA` is kept.** pandas reads the string `NA` as a missing value by default (and the built-in dropped such a row in
  training and failed on it when serving); the sequence column is now read literally in training and in serving, and only an empty
  cell counts as missing there. Other columns keep pandas' handling (a missing property value is still dropped).
- **A property value that is infinite or text is refused up front** (with the row numbers) instead of reaching the loss.
- **A property value too large for half-precision training is refused up front** (GPU runs; the CPU smoke test trains in fp32). The
  trainer casts the target to the dtype of the model output, which is fp16 under mixed precision, so a finite value beyond 65504
  in magnitude (for example `100000`) became infinity, and so did the loss and every reported metric; the built-in accepts it.
  Rescale such a property (divide by a constant, or take a log) first. Smaller values are not touched: they lose precision in
  fp16 exactly as in the built-in.
- **A prediction input with no rows left** (header only, or every row blank) is refused with a message instead of producing an
  empty `predictions.csv`, which a prediction job cannot return.
- **The selected columns always win over a same-named column.** The tool reads `sequence` and `label` (and folds `protein` into
  `sequence`) from `input.csv`. When another, unselected column of the CSV has one of those names in any capitalisation, the built-in
  let pandas keep the first of the two: right when the selected column came first, but training silently read the wrong column when
  the other one did. Now the selected column is always the one read and the other is carried along as `<name>.1` (the name the
  built-in gave it when it came second); in serving only a second `sequence` column clashes. Selecting one column as both the
  sequence and the property column is refused. A CSV that already worked is read exactly as before.

Not changed on purpose (known upstream behaviour): a constant learning rate, fp16 training, serving scores a sequence of more than 1,024 residues in full while training and the test score truncate it at
1,024, one validation set that both picks the adapter and is reported as `val/*` (the test split is separate), training sequences truncated at 2044 characters.

## Upstream and licences

- Code: [westlake-repl/SaprotHub](https://github.com/westlake-repl/SaprotHub) @ `c47d374e993d121308df498e5383095c8660357b`,
  MIT. The vendored subset and the fork's changes are in [`saprot/VENDORED.md`](saprot/VENDORED.md); the licence text is in
  `THIRD_PARTY_LICENSES/`. `saprot/model/saprot/self_peft/` is Hugging Face PEFT, Apache-2.0 (headers kept).
- Weights: [westlake-repl/SaProt_35M_AF2](https://huggingface.co/westlake-repl/SaProt_35M_AF2) and
  [westlake-repl/SaProt_650M_AF2](https://huggingface.co/westlake-repl/SaProt_650M_AF2), both licence `mit` on their model
  cards. Baked into the image at build from the pinned revisions, with the SHA-256 of `pytorch_model.bin` checked.

## Develop locally (CPU, no Docker)

```bash
# unit tests (no torch)
uv run --python 3.12 --with pytest --with numpy --with pandas \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
  pytest tests/test_unit.py -q

# the real path on CPU: needs the pinned dependencies of the Dockerfile and the 35M weights in a directory laid out like
# /opt/saprot (SaProt_35M_AF2/{config.json,pytorch_model.bin,vocab.txt,...}); skipped when they are absent
SAPROT_BASE_ROOT=/path/to/saprot pytest tests/test_smoke_cpu.py -q
python dev/check_conformance.py tamarind_run --objective val/mse:min --source train.py predictor.py
```

`TM_ALLOW_CPU=1` (set by the smoke test) lets the trainer run in fp32 on a CPU; the platform path always needs a GPU.
`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
