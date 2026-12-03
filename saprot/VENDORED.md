# Vendored SaprotHub subset

Upstream: https://github.com/westlake-repl/SaprotHub, commit `c47d374e993d121308df498e5383095c8660357b`
(MIT, see `THIRD_PARTY_LICENSES/SaprotHub-MIT.txt`). Only the files the regression fine-tuning path
(`AA` sequences, LoRA, `SaprotRegressionModel`) imports are carried. The `self_peft/` files are a copy of
Hugging Face PEFT (Apache-2.0, headers kept) that SaprotHub patched.

The built-in tool runs a fork of that commit. This tree is the fork's version of each file below, so the
behaviour matches the built-in; every difference from the upstream commit is listed here.

| File | Difference from upstream `c47d374` |
|---|---|
| `model/abstract_model.py` | `get_log_dict` catches an exception from `metric.compute()` and reports `None` (a validation set of one row has no Spearman or R2). Fork patch. |
| `utils/construct_lmdb.py` | Training sequences are truncated at 2044 characters (upstream 2048), and classification labels are type-checked. Fork patch. |
| `utils/generate_lmdb.py`, `dataset/lmdb_dataset.py` | Upstream opens every LMDB with `map_size` 10 TB. The Tamarind platform (gVisor) charges a mapped file to the sandbox's memory at its full map size, so one such `lmdb.open` left 0 kB free and the watchdog killed the run (staging job `ftsweep-saprot-2`). `dump_lmdb` starts at 64 MiB and doubles on `MapFullError`; the reader maps the size of `data.mdb`. The data written and read is unchanged. `jsonl2lmdb` (not called by this tool) still uses 10 TB. Fork patch. |
| `model/saprot/base.py` | `plot_valid_metrics_curve` returns when `google.colab` is not importable (the fork applies this at image build). `data.pdb2feature` is imported lazily inside `add_bias_feature`, which this repo never calls, so the structure parser is not vendored. |
| `utils/module_loader.py` | Reduced to the regression model, the regression dataset and `load_trainer`. No wandb, no other tasks. |
| `scripts/training.py` | Reduced to `finetune()`. |
| `config/config_dict.py` | Loads `default.yaml` only. |

Not vendored (not reachable from this tool): the other tasks' models and datasets, ProtT5 and ProSST code, the
structure and foldseek utilities, notebooks, benchmark configs and the `foldseek` / `TMalign` binaries.
