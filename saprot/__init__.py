# Vendored from westlake-repl/SaprotHub @ c47d374e993d121308df498e5383095c8660357b (MIT, Copyright (c) 2024 Zhikai Li;
# THIRD_PARTY_LICENSES/SaprotHub-MIT.txt). Source file: saprot/__init__.py.
# Changes from upstream (including Tamarind's deployment patches): saprot/VENDORED.md.
import sys
import os
current_file = os.path.abspath(__file__)
saprot_dir = os.path.dirname(current_file)
sys.path.append(saprot_dir)