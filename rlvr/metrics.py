"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90."""
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93."""
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict.")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("Ba dict phải khác rỗng và có cùng tập ID.")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError("iters phải là int dương.")
    if not _is_strict_int(seed):
        raise ValueError("seed phải là int.")

    by_family: dict[str, list[str]] = defaultdict(list)
    for task_id in a:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("ID phải là str khác rỗng.")
        if not (_is_finite_number(a[task_id]) and _is_finite_number(b[task_id])):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        fam = families[task_id]
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Tên họ trong families phải là str khác rỗng.")
        by_family[fam].append(task_id)

    family_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted(by_family.keys()):
        deltas = [float(a[tid]) - float(b[tid]) for tid in sorted(by_family[fam])]
        family_deltas.append(deltas)
        all_deltas.extend(deltas)

    total_n = len(all_deltas)
    point_estimate = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point_estimate), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def _compute_scope_metrics(scope_rows: list[dict], pairs: dict[str, tuple[int, int]],
                           k_list: tuple[int, ...]) -> dict[str, float]:
    result: dict[str, float] = {}
    num_ids = len(pairs)
    for k in k_list:
        result[f"pass_at_{k}"] = float(
            sum(pass_at_k(n_samples, c_correct, k) for n_samples, c_correct in pairs.values()) / num_ids
        )
    greedy_rows = [row for row in scope_rows if row["greedy"]]
    result["greedy_accuracy"] = float(sum(row["correct"] for row in greedy_rows) / len(greedy_rows))
    total_rows = len(scope_rows)
    result["format_rate"] = float(sum(1 for row in scope_rows if row["formatted"]) / total_rows)
    result["truncation_rate"] = float(sum(1 for row in scope_rows if row["truncated"]) / total_rows)
    result["mean_length"] = float(sum(row["length"] for row in scope_rows) / total_rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list phải là dãy int dương khác rỗng.")
    k_tuple = tuple(k_list)
    if any(not _is_strict_int(k) or k < 1 for k in k_tuple) or len(set(k_tuple)) != len(k_tuple):
        raise ValueError("k_list phải gồm các int dương duy nhất.")

    if not rows:
        return {}

    by_checkpoint: dict[str, list[dict]] = defaultdict(list)
    pair_family: dict[tuple[str, str], str] = {}
    pair_sample_idxs: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_greedy_count: dict[tuple[str, str], int] = defaultdict(int)
    pair_non_greedy_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (isinstance(checkpoint, str) and checkpoint.strip()):
            raise ValueError("checkpoint phải là str khác rỗng.")
        if not (isinstance(family, str) and family.strip()):
            raise ValueError("family phải là str khác rỗng.")
        if not (isinstance(task_id, str) and task_id.strip()):
            raise ValueError("id phải là str khác rỗng.")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_strict_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        key = (checkpoint, task_id)
        if key in pair_family and pair_family[key] != family:
            raise ValueError(f"Cặp {key} có nhiều họ khác nhau.")
        pair_family[key] = family

        if sample_idx in pair_sample_idxs[key]:
            raise ValueError(f"Trùng sample_idx {sample_idx} trong cặp {key}.")
        pair_sample_idxs[key].add(sample_idx)

        if greedy:
            pair_greedy_count[key] += 1
        else:
            pair_non_greedy_counts[key][0] += 1
            pair_non_greedy_counts[key][1] += correct

        by_checkpoint[checkpoint].append(row)

    max_k = max(k_tuple)
    for key in pair_family:
        if pair_greedy_count[key] != 1:
            raise ValueError(f"Cặp {key} phải có đúng 1 mẫu greedy.")
        n_samples = pair_non_greedy_counts[key][0]
        if n_samples < 1 or max_k > n_samples:
            raise ValueError(f"Cặp {key} không đủ số mẫu thường ({n_samples}) cho k={max_k}.")

    output: dict[str, dict] = {}
    for checkpoint in sorted(by_checkpoint.keys()):
        cp_rows = by_checkpoint[checkpoint]
        cp_pairs = {
            tid: (pair_non_greedy_counts[(checkpoint, tid)][0], pair_non_greedy_counts[(checkpoint, tid)][1])
            for (cp, tid) in pair_family
            if cp == checkpoint
        }
        cp_summary = _compute_scope_metrics(cp_rows, cp_pairs, k_tuple)

        fam_rows: dict[str, list[dict]] = defaultdict(list)
        for row in cp_rows:
            fam_rows[row["family"]].append(row)

        by_family_out: dict[str, dict] = {}
        for fam in sorted(fam_rows.keys()):
            f_rows = fam_rows[fam]
            f_pairs = {
                tid: cp_pairs[tid]
                for tid in cp_pairs
                if pair_family[(checkpoint, tid)] == fam
            }
            by_family_out[fam] = _compute_scope_metrics(f_rows, f_pairs, k_tuple)

        cp_summary["by_family"] = by_family_out
        output[checkpoint] = cp_summary

    return output