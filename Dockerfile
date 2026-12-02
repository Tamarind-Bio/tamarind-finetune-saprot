# SaProt fine-tuning. Public base image only. torch 2.2.0 / pytorch-lightning 2.1.3 / transformers 4.43.0 /
# peft 0.10.0 are the versions of the upstream requirements.txt that the built-in tool's image installs.
FROM pytorch/pytorch:2.2.0-cuda11.8-cudnn8-runtime

ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    PYTHONUNBUFFERED=1

# The SDK from a pinned commit of the public repo (PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter),
# then the training dependencies at the versions the built-in tool runs. setuptools stays below 82 because
# pytorch-lightning 2.1.3 imports pkg_resources, which setuptools 82 stopped shipping.
RUN pip install --no-cache-dir \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
    numpy==1.26.4 pytorch-lightning==2.1.3 torchmetrics==0.9.3 transformers==4.43.0 huggingface_hub==0.23.2 \
    peft==0.10.0 accelerate==1.8.1 safetensors==0.5.3 pandas==2.2.2 scipy==1.15.1 scikit-learn==1.4.0 \
    lmdb==1.4.1 easydict==1.13 biopython==1.83 matplotlib==3.9.1 pyyaml tqdm "setuptools<82"

# Bake both base models at build time (the runtime has no network), OUTSIDE /app, as plain directories at pinned
# revisions: the code loads them by path (saprot_port.staged_base), never by Hub id, so there is no Hub cache to
# miss offline. The duplicate SaProt_*.pt files are not fetched. Licence of both: MIT.
ENV SAPROT_BASE_ROOT=/opt/saprot
RUN python -c "from huggingface_hub import snapshot_download as d; \
[d(repo_id='westlake-repl/'+n, revision=r, local_dir='/opt/saprot/'+n, local_dir_use_symlinks=False, \
allow_patterns=['config.json','pytorch_model.bin','vocab.txt','tokenizer_config.json','special_tokens_map.json']) \
for n, r in [('SaProt_35M_AF2','316cd4017d29f4657b959365f24b57f1ee278912'), ('SaProt_650M_AF2','d9b9ad00ef61c0990e611b2b43f2231c7de24b38')]]" \
 && echo "612d676d22c52953e27e923f8d402cd412548965539516d0c3ec98248e612f7f  /opt/saprot/SaProt_35M_AF2/pytorch_model.bin" | sha256sum -c - \
 && echo "513c39088804b74309d961174d5fc7aeabfb9b79d2814cdc7e465d4fe4b9f216  /opt/saprot/SaProt_650M_AF2/pytorch_model.bin" | sha256sum -c - \
 && rm -rf /opt/saprot/*/.cache /opt/saprot/*/.huggingface /root/.cache/huggingface
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

WORKDIR /app
COPY . /app
