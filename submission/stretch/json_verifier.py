"""Bonus S3: Verifier chặt cho đầu ra JSON chứa trường net_quantity."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)", re.ASCII)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Khóa JSON bị trùng: {key!r}")
        obj[key] = value
    return obj


def _reject_nonstandard_constant(token: str):
    raise ValueError(f"Không chấp nhận hằng số JSON không chuẩn: {token!r}")


def parse_net_quantity_json(text: str) -> int | None:
    """Đọc JSON object chuẩn có duy nhất khóa 'net_quantity' là số nguyên (không phải bool).

    Chặn: khóa trùng (duplicate keys) ở mọi cấp, giá trị bool/float/str/None,
    thừa hoặc thiếu khóa, hằng số NaN/Infinity, hoặc chuỗi không phải JSON hợp lệ.
    """
    if not isinstance(text, str):
        return None
    raw = text.strip()
    if not raw:
        return None
    try:
        data = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonstandard_constant,
        )
    except (json.JSONDecodeError, ValueError):
        return None

    if not isinstance(data, dict) or set(data.keys()) != {"net_quantity"}:
        return None

    value = data["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm đầu ra JSON với đáp án chuẩn C0 và cờ truncated."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    parsed = parse_net_quantity_json(text)
    if parsed is None:
        return 0.0
    return 1.0 if str(parsed) == answer else 0.0