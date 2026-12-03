"""Serve a SaProt adapter trained by this tool. Port of the built-in saprot-inference
(tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8: tool_scripts/run-saprot-inference.sh,
run_scripts/run_saprot-finetune.py predict() lines 1019-1160 and get_base_model() 459-473,
get_inputs.py saprot_inference() 17953-17963).

Behaviour kept from the built-in: structure-blind input (each residue is followed by '#'), one sequence per forward
pass, fp32, no output scaling, the prediction in the `score` column, every input column carried through with its
name lower-cased, and a `score` column in the input is overwritten. Not carried: the platform step that stripped the
'#' from `sequence` is done here, and the stray `unnamed: 0` index column is not written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tamarind as tm

from csv_io import read_csv_keep_sequences, rename_selected_columns
from job_inputs import get_text, read_inputs_json, resolve_file

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


@tm.predictor(
    gpu="T4",
    memory="24Gi",
    task="score",
    inputs=[
        {"name": "csvFile", "type": "file", "extension": ["csv"], "required": True,
         "displayName": "Sequences", "descr": "CSV with the amino-acid sequences to predict the property for"},
        {"name": "sequenceColumn", "type": "text", "required": True,
         "displayName": "Sequence Column", "descr": "Header of the sequence column in the CSV"},
    ],
    outputs={"score": "number"},
)
class SaprotRegressionPredictor:
    def load(self, artifact_dir):
        import torch

        import saprot_port

        adapter_dir = Path(artifact_dir)
        missing = [name for name in ADAPTER_FILES if not (adapter_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{adapter_dir} is not a SaProt adapter directory: missing {missing}")
        base_id = saprot_port.hub_id_from(json.loads((adapter_dir / "adapter_config.json").read_text())["base_model_name_or_path"])
        base_dir = saprot_port.staged_base(base_id)

        import copy

        from easydict import EasyDict
        from transformers import EsmTokenizer

        import saprot  # noqa: F401  puts saprot/ on sys.path
        from saprot.config.config_dict import Default_config
        from saprot.scripts.training import my_load_model

        config = copy.deepcopy(Default_config)
        config.model.model_py_path = "saprot/saprot_regression_model"
        config.model.kwargs.config_path = base_dir
        config.model.kwargs.lora_kwargs = EasyDict(
            {"is_trainable": False, "num_lora": 1, "config_list": [{"lora_config_path": str(adapter_dir)}]}
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = my_load_model(config.model)
        self.tokenizer = EsmTokenizer.from_pretrained(base_dir)
        self.model.to(self.device)
        self.model.eval()
        self.base_model = base_id

    def predict(self, inputs: dict[str, Any]):
        import torch

        values = dict(inputs or {})
        if not values:
            values = read_inputs_json()
        csv_path = resolve_file("csvFile", values, extensions=("csv",))
        if csv_path is None:
            raise FileNotFoundError("no input CSV: the csvFile input was not supplied")
        sequence_column = get_text("sequenceColumn", values)
        if not sequence_column:
            raise ValueError("sequenceColumn is required (the CSV header of the sequence column)")

        # get_inputs.saprot_inference: rename, drop fully empty rows; then predict() lower-cases the headers
        df = read_csv_keep_sequences(csv_path, sequence_column)  # a sequence named NA is a sequence, not a missing value
        if sequence_column not in df.columns:
            raise ValueError(f"column {sequence_column!r} is not in the CSV; columns found: {', '.join(map(str, df.columns))}")
        df = rename_selected_columns(df, sequence_column, reserved=("sequence",))
        df = df.dropna(how="all").reset_index(drop=True)
        if df.empty:
            raise ValueError("the CSV has no rows to predict (it is empty, or every row is blank)")
        df.columns = df.columns.str.lower()
        if "sequence" not in df.columns:
            raise ValueError("the CSV has no sequence column after renaming")
        empty = [int(i) + 2 for i, v in df["sequence"].items() if not isinstance(v, str) or not v.strip()]
        if empty:
            raise ValueError(f"empty sequence in CSV row(s) {empty[:10]} (line numbers, header = 1)")

        scores = []
        for aa_sequence in df["sequence"]:
            sa_sequence = "".join(aa + "#" for aa in aa_sequence.strip())
            encoded = self.tokenizer(sa_sequence, return_tensors="pt")
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.no_grad():
                output = self.model(encoded)
            scores.append(float(output.cpu().item()))

        df["score"] = scores
        records = df.astype(object).where(df.notna(), None).to_dict(orient="records")
        return records
