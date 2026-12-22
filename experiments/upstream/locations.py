"""External projects stay in separate checkouts. Run from the ProxFill repository."""
from pathlib import Path
import os
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
UCN = Path(os.environ.get("UCN_ROOT", REPO/"external/UnseenObjectClustering")).resolve()
MODEL = "seg_resnet34_8s_embedding_cosine_rgbd_add_sampling_epoch_16.checkpoint.pth"
WEIGHTS = Path(os.environ.get("UCN_WEIGHTS", REPO/"data"/MODEL)).resolve()
CONFIG = UCN/"experiments/cfgs/seg_resnet34_8s_embedding_cosine_rgbd_add_tabletop.yml"
UOIS = Path(os.environ.get("UOIS_ROOT", REPO/"external/uois")).resolve()
MSM = Path(os.environ.get("MSM_ROOT", REPO/"external/UnseenObjectsWithMeanShift")).resolve()
sys.path.append(str(REPO/"experiments"))  # binary PCD fallback
for name, value in (("int", int), ("float", float), ("bool", bool)):
    if name not in np.__dict__:
        setattr(np, name, value)


def cfg_from_file(path):
    """Support the !!python/tuple tag used by UCN without an unrestricted loader."""
    import yaml
    from easydict import EasyDict
    from fcn.config import cfg, _merge_a_into_b

    class ConfigLoader(yaml.SafeLoader):
        pass

    ConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple",
                                 lambda loader, node: tuple(loader.construct_sequence(node)))
    _merge_a_into_b(EasyDict(yaml.load(Path(path).read_text(encoding="utf-8"), Loader=ConfigLoader)), cfg)
    cfg.TRAIN.EMBEDDING_PRETRAIN = False
