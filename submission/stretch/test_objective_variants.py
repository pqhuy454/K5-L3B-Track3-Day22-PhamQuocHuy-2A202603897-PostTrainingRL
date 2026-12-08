import pytest

from objective_variants import dr_grpo_aggregate
from rlvr.objectives import aggregate_loss, group_advantages

TOY = [[-1], [1, 1, 1]]
ALL_ONES = [[1], [1, 1, 1]]


def test_hand_calculated_example():
    assert aggregate_loss(TOY, ALL_ONES, "grpo") == 0.0
    assert aggregate_loss(TOY, ALL_ONES, "dapo") == 0.5
    assert dr_grpo_aggregate(TOY, ALL_ONES, 4) == 0.25


def test_equals_dapo_when_all_completions_full_length():
    tokens = [[1.0, -2.0, 3.0, 0.5], [0.0, 2.0, 2.0, -1.0]]
    mask = [[1, 1, 1, 1], [1, 1, 1, 1]]
    assert dr_grpo_aggregate(tokens, mask, 4) == pytest.approx(aggregate_loss(tokens, mask, "dapo"))


def test_masked_tokens_and_empty_batch():
    assert dr_grpo_aggregate([[3, 100], [2]], [[1, 0], [1]], 4) == pytest.approx((3 + 2) / 8)
    assert dr_grpo_aggregate([], [], 4) == 0.0


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        dr_grpo_aggregate(TOY, ALL_ONES, 0)
    with pytest.raises(ValueError):
        dr_grpo_aggregate(TOY, [[1], [1, 1]], 4)


def test_dr_grpo_removes_std_scaling():
    plain, _ = group_advantages([1, 0, 0, 1], 4, scale="none")
    scaled, _ = group_advantages([1, 0, 0, 1], 4, scale="group")
    assert plain == [0.5, -0.5, -0.5, 0.5]
    assert scaled[0] == pytest.approx(0.8658754, abs=1e-6)
