# Vendored from westlake-repl/SaprotHub @ c47d374e993d121308df498e5383095c8660357b (MIT, Copyright (c) 2024 Zhikai Li;
# THIRD_PARTY_LICENSES/SaprotHub-MIT.txt). Source file: saprot/config/config_dict.py.
# Changes from upstream (including Tamarind's deployment patches): saprot/VENDORED.md.
import yaml
from easydict import EasyDict
from pathlib import Path

current_file_path = Path(__file__).resolve()
current_dir_path = current_file_path.parent

with open(current_dir_path / 'default.yaml', 'r', encoding='utf-8') as r:
        Default_config = EasyDict(yaml.safe_load(r))
