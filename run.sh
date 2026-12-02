#!/bin/bash
# Runs under set -u. The same script serves training and prediction: the SDK reads TAMARIND_MODE=predict and
# @tm.training_run then serves the trained adapter (predictor.py) instead of training one.
# Every declared input has a fallback here; train.py reads them from the environment.
set -euo pipefail
cd /app
export saprotModel="${saprotModel:-Official pretrained SaProt (35M)}"
export csvFile="${csvFile:-}"
export sequenceColumn="${sequenceColumn:-}"
export propertyColumn="${propertyColumn:-}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}"
python train.py
