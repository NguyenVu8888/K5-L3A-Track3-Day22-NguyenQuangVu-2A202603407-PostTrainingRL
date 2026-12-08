"""Scalar exercises for grouped policy objectives."""

import math


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(variance)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57."""
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list số hữu hạn.")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là int dương.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải là group, batch hoặc none.")
    if not _is_finite_number(eps) or eps < 0:
        raise ValueError("eps phải là số hữu hạn không âm.")

    vals: list[float] = []
    for r in rewards:
        if not _is_finite_number(r):
            raise ValueError("Mỗi phần tử trong rewards phải là số hữu hạn.")
        vals.append(float(r))

    if not vals:
        return [], 0.0

    eps_f = float(eps)
    batch_std = _sample_std(vals) if scale == "batch" else 0.0

    advantages: list[float] = []
    zero_std_groups = 0
    num_groups = len(vals) // G

    for start in range(0, len(vals), G):
        group = vals[start : start + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)

        ref_std = batch_std if scale == "batch" else std_g
        if ref_std <= 1e-8:
            zero_std_groups += 1

        if scale == "group":
            denom = std_g + eps_f
        elif scale == "batch":
            denom = batch_std + eps_f
        else:
            denom = 1.0

        if denom == 0.0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend(float((r - mean_g) / denom) for r in group)

    return advantages, float(zero_std_groups / num_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61."""
    if not _is_finite_number(ratio) or ratio < 0:
        raise ValueError("ratio phải là số hữu hạn không âm.")
    if not _is_finite_number(adv):
        raise ValueError("adv phải là số hữu hạn.")
    if not _is_finite_number(eps_low) or eps_low < 0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    if eps_high is None:
        hi = float(eps_low)
    else:
        if not _is_finite_number(eps_high) or eps_high < 0:
            raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")
        hi = float(eps_high)

    r = float(ratio)
    a = float(adv)
    lo = float(eps_low)
    clipped = min(max(r, 1.0 - lo), 1.0 + hi)
    loss = -min(r * a, clipped * a)
    return 0.0 if loss == 0.0 else float(loss)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63."""
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là grpo hoặc dapo.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng số hàng.")

    for row_t, row_m in zip(per_token, mask):
        if not isinstance(row_t, list) or not isinstance(row_m, list) or len(row_t) != len(row_m):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        for v in row_t:
            if not _is_finite_number(v):
                raise ValueError("Token loss phải là số hữu hạn.")
        for m in row_m:
            if not _is_strict_int(m) or m not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")

    if not per_token:
        return 0.0

    if loss_type == "grpo":
        comp_means: list[float] = []
        for row_t, row_m in zip(per_token, mask):
            kept = [float(v) for v, m in zip(row_t, row_m) if m == 1]
            comp_means.append(sum(kept) / len(kept) if kept else 0.0)
        return float(sum(comp_means) / len(per_token))

    total_loss = 0.0
    total_tokens = 0
    for row_t, row_m in zip(per_token, mask):
        for v, m in zip(row_t, row_m):
            if m == 1:
                total_loss += float(v)
                total_tokens += 1
    return 0.0 if total_tokens == 0 else float(total_loss / total_tokens)