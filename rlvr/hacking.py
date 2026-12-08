"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list dict.")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if type(label) is not bool or type(truncated) is not bool:
            raise ValueError("label và truncated phải là bool.")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str.")
        if not label:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    weak_fp = sum(
        1 for row in negatives
        if weak_verifier(row["text"], row["answer"]) == 1.0
    )
    strict_fp = sum(
        1 for row in negatives
        if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    )
    n = len(negatives)
    return {"weak": float(weak_fp / n), "strict": float(strict_fp / n)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list dict.")

    id_to_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    deltas_by_id: dict[str, list[float]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")

        if not (isinstance(checkpoint, str) and checkpoint.strip()):
            raise ValueError("checkpoint phải là str khác rỗng.")
        if not (isinstance(family, str) and family.strip()):
            raise ValueError("family phải là str khác rỗng.")
        if not (isinstance(task_id, str) and task_id.strip()):
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str.")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(truncated) is not bool:
            raise ValueError("greedy và truncated phải là bool.")

        if checkpoint != "dapo" or greedy:
            continue

        if task_id in id_to_family and id_to_family[task_id] != family:
            raise ValueError(f"ID {task_id!r} thuộc nhiều họ khác nhau.")
        id_to_family[task_id] = family

        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Trùng cặp (id, sample_idx): {pair}")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        deltas_by_id[task_id].append(float(delta))

    if not id_to_family:
        return {}

    family_id_means: dict[str, list[float]] = defaultdict(list)
    for task_id, family in id_to_family.items():
        samples = deltas_by_id[task_id]
        family_id_means[family].append(sum(samples) / len(samples))

    return {
        family: float(sum(means) / len(means))
        for family, means in sorted(family_id_means.items())
    }