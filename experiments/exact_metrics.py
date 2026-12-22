"""Evaluate only boundary pairs selected by the original overlap assignment.

The published evaluator computes boundary overlaps for all GT/prediction pairs,
but its assignment depends only on object overlap F. Its returned boundary
metrics read only assigned entries. Deferring these computations changes no
arithmetic used by any returned metric. The original Munkres and all formulas
are retained, including tie behavior and empty-scene conventions.
"""
import inspect
import numpy as np

from utils import evaluation

original_metrics = evaluation.multilabel_metrics
_source = inspect.getsource(original_metrics)
_old = 'boundary_stuff[i,j] = boundary_overlap(pred_j_mask, gt_i_mask)'
assert _source.count(_old) == 1
_source = _source.replace(_old, 'pass  # Deferred until assignment; unassigned entries are never read.')
_anchor = 'idx = tuple(np.array(assignments).T)'
assert _source.count(_anchor) == 1
_source = _source.replace(_anchor, _anchor + '''
    for i, j in assignments:
        boundary_stuff[i,j] = boundary_overlap(prediction == labels_pred[j], gt == labels_gt[i])
''')
_namespace = dict(vars(evaluation))
exec(compile(_source, __file__, 'exec'), _namespace)
_deferred_metrics = _namespace['multilabel_metrics']
_last = None


def multilabel_metrics(prediction, gt, obj_detect_threshold=0.75):
    # On/off often yields literally identical label maps. Keep one entry only;
    # equality of both arrays and the threshold is required for reuse.
    global _last
    if (_last is not None and _last[2] == obj_detect_threshold
            and np.array_equal(prediction, _last[0]) and np.array_equal(gt, _last[1])):
        return dict(_last[3])
    result = _deferred_metrics(prediction, gt, obj_detect_threshold)
    _last = (prediction.copy(), gt.copy(), obj_detect_threshold, dict(result))
    return result
