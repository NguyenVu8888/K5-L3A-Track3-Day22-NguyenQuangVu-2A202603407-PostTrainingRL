"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash

_VALID_SPLITS = {"train_pool", "dev", "heldout"}
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _tokenize_expr(expr: str) -> list[tuple[str, str, int, int]]:
    tokens: list[tuple[str, str, int, int]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif "0" <= ch <= "9":
            start = i
            while i < n and "0" <= expr[i] <= "9":
                i += 1
            tokens.append(("INT", expr[start:i], start, i))
        elif ch in "+-*":
            tokens.append(("OP", ch, i, i + 1))
            i += 1
        elif ch == "(":
            tokens.append(("LPAREN", ch, i, i + 1))
            i += 1
        elif ch == ")":
            tokens.append(("RPAREN", ch, i, i + 1))
            i += 1
        else:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88."""
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")

    tokens = _tokenize_expr(expr)
    if not tokens:
        raise ValueError("Biểu thức rỗng.")

    pos = 0

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while pos < len(tokens) and tokens[pos][0] == "OP" and tokens[pos][1] in ("+", "-"):
            op = tokens[pos][1]
            pos += 1
            right = parse_term()
            if op == "+":
                a, b = sorted((left, right))
                left = f"({a}+{b})"
            else:
                left = f"({left}-{right})"
        return left

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while pos < len(tokens) and tokens[pos][0] == "OP" and tokens[pos][1] == "*":
            pos += 1
            right = parse_factor()
            a, b = sorted((left, right))
            left = f"({a}*{b})"
        return left

    def parse_factor() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Thiếu toán hạng trong biểu thức.")
        kind, val, _, end = tokens[pos]
        if kind == "INT":
            pos += 1
            return str(int(val))
        if kind == "OP" and val == "-":
            if pos + 1 < len(tokens) and tokens[pos + 1][0] == "INT" and tokens[pos + 1][2] == end:
                num_val = -int(tokens[pos + 1][1])
                pos += 2
                return str(num_val)
            raise ValueError("Dấu âm chỉ được đặt liền trước literal số nguyên.")
        if kind == "LPAREN":
            pos += 1
            inner = parse_expr()
            if pos >= len(tokens) or tokens[pos][0] != "RPAREN":
                raise ValueError("Thiếu dấu ngoặc đóng ')'.")
            pos += 1
            return inner
        raise ValueError(f"Token không hợp lệ ở vị trí toán hạng: {val!r}")

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError("Dư token ở cuối biểu thức.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95."""
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách dict.")
    if isinstance(heldout_families, (str, bytes)) or not hasattr(heldout_families, "__iter__"):
        raise ValueError("heldout_families phải là tập hợp tên họ.")

    heldout_set: set[str] = set()
    for fam in heldout_families:
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Tên họ trong heldout_families phải là str khác rỗng.")
        heldout_set.add(fam)

    prepared: list[tuple[tuple[str, int, str], str, str, str, dict]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        raw_split = row.get("split")

        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        if raw_split not in _VALID_SPLITS:
            raise ValueError(f"split không hợp lệ: {raw_split!r}")
        if (
            not isinstance(prompt, list)
            or not prompt
            or not all(
                isinstance(msg, dict)
                and isinstance(msg.get("role"), str)
                and bool(msg["role"])
                and isinstance(msg.get("content"), str)
                for msg in prompt
            )
        ):
            raise ValueError("prompt phải là danh sách message hợp lệ.")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if raw_split not in ("train_pool", "dev"):
                raise ValueError(f"Họ ngoài heldout_families không thể có split {raw_split!r}.")
            target_split = raw_split

        fp = expr_fingerprint(expr)
        p_hash = prompt_hash(prompt)
        try:
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Dòng dữ liệu không thể tuần tự hóa JSON.") from exc

        sort_key = (row_id, _SPLIT_PRIORITY[target_split], canonical_json)
        prepared.append((sort_key, target_split, p_hash, fp, row))

    prepared.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, target_split, p_hash, fp, row in prepared:
        row_id = row["id"]
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62."""
    if not _is_finite_number(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    pf = float(p)
    if G == 1 or pf == 0.0 or pf == 1.0:
        return 1.0
    return float((pf ** G) + ((1.0 - pf) ** G))


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là danh sách dict.")
    seen_ids: set[str] = set()
    validated: list[dict] = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong passrates phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("id phải là str khác rỗng.")
        if row_id in seen_ids:
            raise ValueError(f"Trùng id trong passrates: {row_id!r}")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family phải là str khác rỗng.")
        if not _is_strict_int(c) or not (0 <= c <= 8):
            raise ValueError("c phải là int từ 0 đến 8.")
        if "n" in row:
            n_val = row["n"]
            if not _is_strict_int(n_val) or n_val != 8:
                raise ValueError("Trường n nếu có phải bằng 8.")
        seen_ids.add(row_id)
        validated.append(row)
    return validated


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95."""
    if not _is_strict_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    validated = _validate_passrates(passrates)
    eligible = [row for row in validated if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, nhỏ hơn n={n}.")
    if n == 0:
        return []

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))

    if not per_family:
        return [row["id"] for row in eligible[:n]]

    buckets: dict[str, deque[str]] = {}
    for row in eligible:
        fam = row["family"]
        if fam not in buckets:
            buckets[fam] = deque()
        buckets[fam].append(row["id"])

    family_names = sorted(buckets.keys())
    selected: list[str] = []
    while len(selected) < n:
        for fam in family_names:
            if buckets[fam]:
                selected.append(buckets[fam].popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57."""
    validated = _validate_passrates(passrates)
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là danh sách str.")

    by_id = {row["id"]: row["c"] for row in validated}
    seen: set[str] = set()
    for task_id in ids:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Mỗi id trong ids phải là str khác rỗng.")
        if task_id in seen:
            raise ValueError(f"Trùng id trong ids: {task_id!r}")
        if task_id not in by_id:
            raise ValueError(f"Thiếu id trong passrates: {task_id!r}")
        seen.add(task_id)

    if not ids:
        return 0.0

    total = sum(zero_std_prob(by_id[task_id] / 8.0, G) for task_id in ids)
    return float(total / len(ids))