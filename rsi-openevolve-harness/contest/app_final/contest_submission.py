"""Select the requested version once per SDK training or prediction process."""
from functools import lru_cache
from importlib import import_module

TASKS = ("classification", "regression")


@lru_cache(maxsize=3)
def application(dataset):
    modules = {"A":"image6.contest_submission", "B":"image7_submission", "C":"current_c.contest_submission"}
    return import_module(modules[dataset])


def train(rnd):
    return application(rnd.dataset_key).train(rnd)


def predict(sample, model_dir):
    key = getattr(sample,"dataset_key",None)
    if key is None:
        if sample.task == "classification":
            key = "A"
        else:
            key = "C" if "sensors" in sample.inputs and "settings" in sample.inputs else "B"
    return application(key).predict(sample,model_dir)
