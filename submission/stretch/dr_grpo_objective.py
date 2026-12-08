"""Bonus S4: Biến thể objective Dr. GRPO (Liu et al., 2025).

Khác biệt so với GRPO chuẩn và DAPO:
1. Advantage không chia cho độ lệch chuẩn nhóm (scale='none'): A_i = r_i - mean(r_group),
   tránh phóng đại nhiễu ở các câu hỏi quá dễ hoặc quá khó (difficulty bias).
2. Gộp loss chia cho hằng số B * max_completion_length thay vì chia cho độ dài từng completion
   (GRPO) hay tổng số token thực sinh (DAPO), loại bỏ thiên lệch độ dài (length bias):
       L_DrGRPO = (sum_{i=1..B} sum_{t} mask[i][t] * per_token[i][t]) / (B * max_completion_length)
"""

import math

from rlvr.objectives import group_advantages


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Tính advantage Dr. GRPO (chỉ trừ trung bình nhóm, không chia std)."""
    return group_advantages(rewards, G, scale="none")


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_completion_length: int,
) -> float:
    """Gộp per-token loss theo công thức chuẩn hóa hằng số của Dr. GRPO."""
    if not _is_strict_int(max_completion_length) or max_completion_length < 1:
        raise ValueError("max_completion_length phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng số hàng.")

    total_loss = 0.0
    for row_t, row_m in zip(per_token, mask):
        if not isinstance(row_t, list) or not isinstance(row_m, list) or len(row_t) != len(row_m):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        for v in row_t:
            if not _is_finite_number(v):
                raise ValueError("Token loss phải là số hữu hạn.")
        for m in row_m:
            if not _is_strict_int(m) or m not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")
        for v, m in zip(row_t, row_m):
            if m == 1:
                total_loss += float(v)

    if not per_token:
        return 0.0
    return float(total_loss / (len(per_token) * max_completion_length))