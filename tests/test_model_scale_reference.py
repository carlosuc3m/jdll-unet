import numpy as np
import pytest

from jdll_unet.semantic_scale import box_distribution, semantic_finetune_factor, source_box_median


def test_distinct_regions_and_source_weighting():
    mask = np.zeros((40, 50), np.int32)
    mask[2:12, 3] = 1
    mask[11, 3:13] = 1
    mask[2:4, 25:27] = 1
    mask[20:23, 30:35] = 2
    assert source_box_median(mask) == 15
    stats = box_distribution([15, 15, 15])
    assert stats["p10"] == stats["p50"] == stats["p90"] == 15
    assert len(stats["counts"]) == 32 and sum(stats["counts"]) == 3


@pytest.mark.parametrize("old,new,expected",[
    ((100,400,1600),(400,625,900),.8), ((100,400,1600),(100,900,1200),1.),
    ((100,400,1600),(400,1600,6400),.5), ((100,400,1600),(100,800,6400),1.),
])
def test_semantic_transfer(old,new,expected):
    def summary(v):
        return dict(unit="xy_box_area_px2",sources=3,p10=v[0],p50=v[1],p90=v[2])
    assert semantic_finetune_factor(summary(old),summary(new)) == pytest.approx(expected)


def test_partial_validation_class_coverage_counts_empty_field_false_positives():
    import torch
    from jdll_unet.metrics import SemanticDice
    scores = SemanticDice()
    logits = torch.zeros(1,4,1,3)
    logits[:,1] = 1
    scores.update(logits, torch.ones((1,1,3),dtype=torch.long))
    scores.update(logits, torch.zeros((1,1,3),dtype=torch.long))
    result = scores.result()
    assert result.keys() == {"dice_class_1","mean_dice"}
    assert result["mean_dice"] == pytest.approx(2/3)
