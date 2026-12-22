"""Paired whole-cluster resampling used for OCID."""
from collections import Counter
import numpy as np


def cluster_ci(delta, groups, resamples=20000, seed=20261111):
    delta = np.asarray(delta, dtype=np.float64) * 100
    assert delta.size and np.isfinite(delta).all()
    labels, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=delta)
    sizes = np.bincount(inverse)
    means = sums / sizes
    rng = np.random.default_rng(seed)
    frame_draws, scene_draws = [], []
    for start in range(0, resamples, 1000):
        ids = rng.integers(0, len(labels), size=(min(1000, resamples-start), len(labels)))
        frame_draws.extend((sums[ids].sum(1)/sizes[ids].sum(1)).tolist())
        scene_draws.extend(means[ids].mean(1).tolist())
    return {
        'frames': len(delta), 'clusters': len(labels),
        'frame_weighted_delta_pp': float(delta.mean()),
        'frame_weighted_ci95_pp': np.percentile(frame_draws, [2.5, 97.5]).tolist(),
        'equal_cluster_delta_pp': float(means.mean()),
        'equal_cluster_ci95_pp': np.percentile(scene_draws, [2.5, 97.5]).tolist(),
        'cluster_size_counts': {str(k): int(v) for k, v in Counter(sizes).items()},
        'clusters_with_positive_delta': int((means > 0).sum()),
        'clusters_with_negative_delta': int((means < 0).sum()),
        'per_cluster_delta_pp': dict(zip(labels.tolist(), means.tolist())),
    }
