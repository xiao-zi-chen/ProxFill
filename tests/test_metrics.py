import numpy as np
import pytest

from proxfill.metrics import score_subset


@pytest.mark.parametrize("gt,pred,kept,want", [([], [], [], 1.), ([], [4], [0], 0.), ([4], [], [], 0.)])
def test_empty_scene_conventions(gt, pred, kept, want):
    result = score_subset([], gt, pred, kept)
    assert result["Objects F-measure"] == want


def test_instance_assignment_and_strict_threshold():
    # Swapped instance IDs. Both matched pairs have exactly .75 F.
    a = np.array([[0, 3], [3, 0]])
    scores = score_subset(a, [4, 4], [4, 4], [0, 1])
    assert scores["Objects F-measure"] == .75
    assert scores["obj_detected_075_percentage"] == 0
    subset = score_subset(a, [4, 4], [4, 4], [1])
    assert subset["Objects Precision"] == .75
    assert subset["Objects Recall"] == .375
