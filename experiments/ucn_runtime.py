"""Frozen UCN inference adapter for the local CUDA environment.

Network and metrics come from the archived NVlabs source. Compatibility changes
are limited to loading YAML tuples explicitly and NumPy scalar aliases. Both
NumPy and torch random streams are reset for every paired inference. All model
state entries must match the verified checkpoint; partial loading is rejected.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("UCN_ROOT", ROOT/"external/UnseenObjectClustering")).resolve()
if not (SOURCE/"lib/networks/SEG.py").is_file():
    raise FileNotFoundError("Set UCN_ROOT to the upstream checkout. See docs/inference.md")
sys.path.insert(0, str(SOURCE/"lib"))

import cv2
import numpy as np
from PIL import Image
import torch
import yaml

for name, value in [('bool', bool), ('float', float), ('int', int)]:
    if name not in np.__dict__:
        setattr(np, name, value)

from easydict import EasyDict
from fcn.config import cfg, _merge_a_into_b
from utils.evaluation import multilabel_metrics
import utils.mean_shift as mean_shift_module

CHECKPOINT = Path(os.environ.get('UCN_WEIGHTS', ROOT/'data/seg_resnet34_8s_embedding_cosine_rgbd_add_sampling_epoch_16.checkpoint.pth')).resolve()
CKPT_SHA256 = '33c5467f317173745d3e380ab1c16232123d60e544a161e04de39c030f4f09ea'
CONFIG = SOURCE/'experiments/cfgs/seg_resnet34_8s_embedding_cosine_rgbd_add_tabletop.yml'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def portable_mean_shift(x):
    """Official cosine mean shift with explicit scalar/device conversions only."""
    seeds, selected = mean_shift_module.select_smart_seeds(x, 100, return_selected_indices=True, metric='cosine')
    seed_labels, centers = mean_shift_module.mean_shift_with_seeds(x, seeds, kappa=20, max_iters=10, metric='cosine')
    distances = .5*(1-torch.mm(x, centers.t()))
    closest = torch.argmin(distances, dim=1)
    labels = seed_labels[closest]
    num = len(torch.unique(seed_labels))
    # These are integer counts. Moving them to Python changes no arithmetic.
    counts = torch.tensor([int((labels == i).sum().item()) for i in range(num)], dtype=torch.long)
    largest = int(torch.argmax(counts).item())
    if largest != 0:
        first = labels == 0
        second = labels == largest
        labels[first] = largest
        labels[second] = 0
    return labels, selected


class FrozenUCN:
    def __init__(self, seed=20260917, device=None):
        if sha(CHECKPOINT) != CKPT_SHA256:
            raise ValueError("Unexpected checkpoint SHA-256. See docs/inference.md")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        device = device or os.environ.get('PROXFILL_DEVICE', 'cuda:0' if torch.cuda.is_available() else 'cpu')
        if device.startswith('npu'):
            import torch_npu
            torch.npu.set_option({'ACL_PRECISION_MODE': 'must_keep_origin_dtype'})
        self.device = torch.device(device)
        loader = type('ConfigLoader', (yaml.SafeLoader,), {})
        loader.add_constructor('tag:yaml.org,2002:python/tuple',
                               lambda loader, node: tuple(loader.construct_sequence(node)))
        conf = yaml.load(CONFIG.read_text(), Loader=loader)
        _merge_a_into_b(EasyDict(conf), cfg)
        cfg.MODE = 'TEST'
        cfg.device = self.device
        # All parameters are loaded below; avoid an unnecessary ImageNet download.
        cfg.TRAIN.EMBEDDING_PRETRAIN = False
        from networks.SEG import SEGNET
        self.net = SEGNET(in_channels=3, network_name='Resnet34_8s', num_units=cfg.TRAIN.NUM_UNITS)
        weights = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
        if 'model' in weights:
            weights = weights['model']
        state = {k.removeprefix('module.'): v for k, v in weights.items()}
        actual = self.net.state_dict()
        if set(state) != set(actual):
            raise ValueError(f'Checkpoint mismatch: missing={set(actual)-set(state)}, extra={set(state)-set(actual)}')
        self.net.load_state_dict(state, strict=True)
        self.net = self.net.to(self.device).eval()
        self.mean = torch.tensor(cfg.PIXEL_MEANS/255, dtype=torch.float32)
        self.seed = seed
        # The archived implementation keeps cluster IDs on CPU. Run only the
        # 100-seed connectivity operation on CPU to avoid cross-device indexing.
        original_components = mean_shift_module.connected_components
        mean_shift_module.connected_components = lambda z, epsilon, metric='cosine': original_components(z.cpu(), epsilon, metric)
        original_shift = mean_shift_module.mean_shift_with_seeds
        def compatible_shift(*args, **kwargs):
            labels, centers = original_shift(*args, **kwargs)
            return labels.to(centers.device), centers
        mean_shift_module.mean_shift_with_seeds = compatible_shift
        self.protocol = {
            'torch': torch.__version__, 'numpy': np.__version__, 'opencv': cv2.__version__,
            'device': str(self.device),
            'accelerator': torch.cuda.get_device_name() if device.startswith('cuda') else (
                torch.npu.get_device_name() if device.startswith('npu') else 'CPU'),
            'checkpoint_sha256': sha(CHECKPOINT),
            'config_sha256': sha(CONFIG), 'runtime_sha256': sha(__file__),
            'network_sha256': sha(SOURCE/'lib/networks/SEG.py'),
            'clustering_sha256': sha(SOURCE/'lib/utils/mean_shift.py'),
            'evaluator_sha256': sha(SOURCE/'lib/utils/evaluation.py'),
            'clustering_seed': seed, 'numpy_seed_also_reset': True,
            'tf32': False, 'weights_strictly_loaded': True,
            'compatibility': 'YAML tuple loader; NumPy scalar aliases; 100-seed connectivity on CPU; explicit integer scalar conversion for background relabeling; same cosine mean-shift equations',
            'npu_precision': 'must_keep_origin_dtype' if device.startswith('npu') else None,
            'timing_scope': 'New hardware; not comparable to archived A800 timings'}

    def infer(self, bgr, xyz, threshold=0.8):
        image = (torch.from_numpy(bgr.copy()).float()/255-self.mean).permute(2, 0, 1).unsqueeze(0).to(self.device)
        depth = torch.from_numpy(np.ascontiguousarray(xyz)).float().unsqueeze(0).to(self.device)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(self.seed)
        elif self.device.type == 'npu':
            torch.npu.manual_seed_all(self.seed)
        with torch.inference_mode():
            features = self.net(image, None, depth)
            x = features[0].reshape(features.shape[1], -1).T
            labels, _ = portable_mean_shift(x)
        raw = labels.reshape(xyz.shape[1:]).cpu().numpy()
        filtered = raw.copy()
        for ident in np.unique(raw):
            if ident == 0:
                continue
            region = raw == ident
            if (xyz[2, region] > 0).mean() < threshold:
                filtered[region] = 0
        return {'off': raw, 'on': filtered}
