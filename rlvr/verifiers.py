"""Integer and final-line verifiers."""

import re

_CANONICAL_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)", re.ASCII)
_FINAL_LINE_RE = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)", re.ASCII)


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def verify_integer(text: str, answer: str) -> float:
    """Chấm hợp đồng C0, xem slide 70."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    s = text.strip()
    if _CANONICAL_INT_RE.fullmatch(s) is None:
        return 0.0
    return 1.0 if s == answer else 0.0


def parse_final_line(text: str) -> int | None:
    """Đọc định dạng C1 và trả int hoặc None, xem slide 70 và 73."""
    if not isinstance(text, str):
        return None
    lines = text.splitlines()
    non_empty = [line for line in lines if line.strip() != ""]
    if not non_empty:
        return None
    label_count = sum(1 for line in lines if line.lstrip().startswith("Đáp số:"))
    if label_count != 1:
        return None
    final_line = non_empty[-1]
    match = _FINAL_LINE_RE.fullmatch(final_line)
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm hợp đồng C1, xem slide 70 và 73."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated:
        return 0.0
    if _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    value = parse_final_line(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    """Xét completion thô đã cắt padding sau EOS, xem slide 64."""
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")
    for tok in completion_ids:
        if not _is_strict_int(tok) or tok < 0:
            raise ValueError("Mỗi token ID phải là int không âm.")
    if not _is_strict_int(eos_token_id) or eos_token_id < 0:
        raise ValueError("eos_token_id phải là int không âm.")
    if not _is_strict_int(max_len) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    return len(completion_ids) >= max_len and eos_token_id not in completion_ids