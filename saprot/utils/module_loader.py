# Vendored from westlake-repl/SaprotHub @ c47d374e993d121308df498e5383095c8660357b (MIT, Copyright (c) 2024 Zhikai Li;
# THIRD_PARTY_LICENSES/SaprotHub-MIT.txt). Source file: saprot/utils/module_loader.py.
# Changes from upstream (including Tamarind's deployment patches): saprot/VENDORED.md.
import copy
import pytorch_lightning as pl

################################################################################
################################ load model ####################################
################################################################################
def my_load_model(config):
    model_config = copy.deepcopy(config)
    model_type = model_config.pop("model_py_path")

    if "kwargs" in model_config.keys():
        kwargs = model_config.pop('kwargs')
    else:
        kwargs = {}

    model_config.update(kwargs)

    if model_type == "saprot/saprot_regression_model":
      if 'num_labels' in model_config: del model_config['num_labels']
      from model.saprot.saprot_regression_model import SaprotRegressionModel
      return SaprotRegressionModel(**model_config)

    raise ValueError(f"model {model_type!r} is not vendored: this repo trains the regression task only")


################################################################################
################################ load dataset ##################################
################################################################################
def my_load_dataset(config):
    dataset_config = copy.deepcopy(config)
    dataset_type = dataset_config.pop("dataset_py_path")
    kwargs = dataset_config.pop('kwargs')
    dataset_config.update(kwargs)

    if dataset_type == "saprot/saprot_regression_dataset":
      from dataset.saprot.saprot_regression_dataset import SaprotRegressionDataset
      return SaprotRegressionDataset(**dataset_config)

    raise ValueError(f"dataset {dataset_type!r} is not vendored: this repo trains the regression task only")


# Initialize a pytorch lightning trainer
def load_trainer(config):
    trainer_config = copy.deepcopy(config.Trainer)

    # The upstream wandb logger is not vendored; logger is False in every config this repo builds.
    if trainer_config.logger:
        raise ValueError("a Trainer logger is not supported here; metrics are reported through tm_track")
    trainer_config.logger = False

    # Strategy is not used in Colab
    trainer_config.pop('strategy')

    return pl.Trainer(**trainer_config, callbacks=[], use_distributed_sampler=False)
