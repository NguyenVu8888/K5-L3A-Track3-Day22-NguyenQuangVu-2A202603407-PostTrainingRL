"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import parse_final_line, verify_final_line


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _extract_content(completion) -> str:
    if not isinstance(completion, list) or len(completion) != 1:
        raise ValueError("Mỗi completion phải là list chứa đúng 1 message.")
    msg = completion[0]
    if not isinstance(msg, dict):
        raise ValueError("Message trong completion phải là dict.")
    if "role" in msg and not isinstance(msg["role"], str):
        raise ValueError("Trường role nếu có phải là str.")
    content = msg.get("content")
    if not isinstance(content, str):
        raise ValueError("Trường content phải là str.")
    return content


def _validate_token_ids(ids) -> list[int]:
    if not isinstance(ids, list):
        raise ValueError("Mỗi phần tử trong completion_ids phải là list token ID.")
    for tok in ids:
        if not _is_strict_int(tok) or tok < 0:
            raise ValueError("Token ID phải là int không âm.")
    return ids


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79."""
    if not isinstance(completions, list) or not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("completions, answer và completion_ids phải là list.")
    if not (len(completions) == len(answer) == len(completion_ids)):
        raise ValueError("completions, answer và completion_ids phải có cùng độ dài.")

    max_len = kwargs.get("max_len", 128)
    if not _is_strict_int(max_len) or max_len < 1:
        raise ValueError("max_len phải là int dương.")

    eos_set: set[int] = set()
    eos_token_id = kwargs.get("eos_token_id", None)
    if eos_token_id is not None:
        if not _is_strict_int(eos_token_id) or eos_token_id < 0:
            raise ValueError("eos_token_id phải là int không âm hoặc None.")
        eos_set.add(eos_token_id)

    eos_token_ids = kwargs.get("eos_token_ids", None)
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, (list, tuple)):
            raise ValueError("eos_token_ids phải là list int không âm hoặc None.")
        for tok in eos_token_ids:
            if not _is_strict_int(tok) or tok < 0:
                raise ValueError("Mỗi phần tử trong eos_token_ids phải là int không âm.")
            eos_set.add(tok)

    scores: list[float] = []
    for comp, ans, ids in zip(completions, answer, completion_ids):
        text = _extract_content(comp)
        _validate_token_ids(ids)
        truncated = len(ids) >= max_len and not any(tok in eos_set for tok in ids)
        scores.append(float(verify_final_line(text, ans, truncated)))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79."""
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    scores: list[float] = []
    for comp in completions:
        text = _extract_content(comp)
        scores.append(0.1 if parse_final_line(text) is not None else 0.0)
    return scores


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64."""
    if not _is_strict_int(max_len) or not _is_strict_int(cache) or not (1 <= cache <= max_len):
        raise ValueError("max_len và cache phải là int thỏa 1 <= cache <= max_len.")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")

    start = max_len - cache
    penalties: list[float] = []
    for ids in completion_ids:
        _validate_token_ids(ids)
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append(float((start - length) / cache))
    return penalties