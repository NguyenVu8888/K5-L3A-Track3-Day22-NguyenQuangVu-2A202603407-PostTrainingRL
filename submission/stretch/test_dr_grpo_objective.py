"""Kiểm thử tính tay cho Bonus S4: Dr. GRPO so với GRPO và DAPO."""

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.dr_grpo_objective import dr_grpo_advantages, dr_grpo_aggregate_loss


def test_hand_worked_advantages_vs_grpo():
    # Ví dụ tính tay nhóm G=4: rewards = [1, 0, 0, 1] -> mean = 0.5
    # - GRPO (scale='group'): std mẫu = sqrt(1/3), adv = ±0.5 / (sqrt(1/3) + 1e-4) ≈ ±0.86587543
    # - Dr. GRPO (scale='none'): không chia std -> adv = [+0.5, -0.5, -0.5, +0.5]
    rewards = [1.0, 0.0, 0.0, 1.0]
    grpo_adv, grpo_z = group_advantages(rewards, 4, scale="group")
    dr_adv, dr_z = dr_grpo_advantages(rewards, 4)

    assert dr_adv == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert dr_z == 0.0 and grpo_z == 0.0
    # Với nhóm có chênh lệch nhỏ [0.1, 0.0, 0.0, 0.0] (mean=0.025):
    # GRPO phóng đại biên độ lên ~1.498, còn Dr. GRPO giữ đúng biên độ [+0.075, -0.025, -0.025, -0.025]
    small_rewards = [0.1, 0.0, 0.0, 0.0]
    grpo_small, _ = group_advantages(small_rewards, 4, scale="group")
    dr_small, _ = dr_grpo_advantages(small_rewards, 4)
    assert dr_small == pytest.approx([0.075, -0.025, -0.025, -0.025])
    assert abs(grpo_small[0]) > 10 * abs(dr_small[0])


def test_hand_worked_loss_aggregation_comparison():
    # Batch B=2 completion, max_completion_length L_max=4:
    #   Completion 0 (1 token hợp lệ): [-1.0], mask [1]
    #   Completion 1 (3 token hợp lệ, 1 token bị mask): [1.0, 1.0, 1.0, 5.0], mask [1, 1, 1, 0]
    # Tính tay:
    #   - GRPO:     ((-1.0)/1 + (1.0+1.0+1.0)/3) / 2 = (-1.0 + 1.0) / 2 = 0.0
    #   - DAPO:     (-1.0 + 1.0 + 1.0 + 1.0) / (1 + 3) = 2.0 / 4 = 0.5
    #   - Dr. GRPO: (-1.0 + 1.0 + 1.0 + 1.0) / (2 * 4) = 2.0 / 8 = 0.25
    per_token = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]

    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(per_token, mask, max_completion_length=4) == pytest.approx(0.25)


def test_hand_worked_end_to_end_step_with_clip():
    # Ví dụ trọn vẹn 1 bước (G=2, B=2, L_max=4, eps=0.2):
    #   rewards = [1.0, 0.0] -> Dr. GRPO adv = [+0.5, -0.5]
    #   ratios  = [[1.25, 1.0], [0.75]] (completion 0 dài 2 token, completion 1 dài 1 token)
    #   Token losses với clipped_token_loss (eps=0.2):
    #     comp 0, t=0: ratio=1.25, adv=+0.5 -> clipped=1.2 -> -min(0.625, 0.6) = -0.6
    #     comp 0, t=1: ratio=1.0,  adv=+0.5 -> -0.5
    #     comp 1, t=0: ratio=0.75, adv=-0.5 -> clipped=0.8 -> -min(-0.375, -0.4) = +0.4
    #   Tổng loss giữ lại = -0.6 - 0.5 + 0.4 = -0.7
    #   Dr. GRPO loss = -0.7 / (2 * 4) = -0.0875
    advs, _ = dr_grpo_advantages([1.0, 0.0], G=2)
    per_token = [
        [clipped_token_loss(1.25, advs[0], 0.2), clipped_token_loss(1.0, advs[0], 0.2)],
        [clipped_token_loss(0.75, advs[1], 0.2)],
    ]
    mask = [[1, 1], [1]]
    assert dr_grpo_aggregate_loss(per_token, mask, max_completion_length=4) == pytest.approx(-0.0875)