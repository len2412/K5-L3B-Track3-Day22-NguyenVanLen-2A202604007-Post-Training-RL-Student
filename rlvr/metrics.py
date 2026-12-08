"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from collections.abc import Sequence
from math import ceil, comb, fsum, isfinite
from random import Random
from statistics import fmean


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần các số nguyên 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    total = comb(n, k)
    return (total - comb(n - c, k)) / total


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters phải là số nguyên dương và seed phải là số nguyên.")
    if not all(isinstance(mapping, dict) for mapping in (a, b, families)):
        raise ValueError("a, b và families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b và families phải có cùng tập ID khác rỗng.")

    by_family = defaultdict(list)
    for task_id, family in families.items():
        if not all(isinstance(label, str) and label for label in (task_id, family)):
            raise ValueError("ID và tên họ phải là chuỗi khác rỗng.")
        left, right = a[task_id], b[task_id]
        if not all(type(value) is int or (type(value) is float and isfinite(value))
                   for value in (left, right)):
            raise ValueError("Điểm của các cặp phải là số hữu hạn.")
        by_family[family].append(task_id)

    deltas = [
        [a[task_id] - b[task_id] for task_id in sorted(by_family[family])]
        for family in sorted(by_family)
    ]
    original_mean = fmean(delta for group in deltas for delta in group)
    rng = Random(seed)
    draws = sorted(
        fsum(group[rng.randrange(len(group))] for group in deltas for _ in group) / len(a)
        for _ in range(iters)
    )
    return original_mean, draws[ceil(0.025 * iters) - 1], draws[ceil(0.975 * iters) - 1]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")
    if not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes, bytearray)):
        raise ValueError("k_list phải là dãy số nguyên dương.")
    if any(type(k) is not int or k < 1 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải chứa các số nguyên dương khác nhau.")

    by_checkpoint = defaultdict(lambda: defaultdict(list))
    for row in rows:
        _validate_scored_row(row)
        by_checkpoint[row["checkpoint"]][row["id"]].append(row)

    largest_k = max(k_list, default=1)
    summaries = {}
    for checkpoint in sorted(by_checkpoint):
        by_family = defaultdict(list)
        groups = by_checkpoint[checkpoint]
        for task_id, group in groups.items():
            family = group[0]["family"]
            if any(row["family"] != family for row in group):
                raise ValueError(f"Có nhiều họ cho {checkpoint}/{task_id}.")
            if len({row["sample_idx"] for row in group}) != len(group):
                raise ValueError(f"Trùng sample_idx trong {checkpoint}/{task_id}.")
            if sum(row["greedy"] for row in group) != 1 or len(group) - 1 < largest_k:
                raise ValueError(f"Số mẫu greedy hoặc mẫu thường không hợp lệ cho {checkpoint}/{task_id}.")
            by_family[family].append(group)

        summaries[checkpoint] = _summarize_groups(groups.values(), k_list)
        summaries[checkpoint]["by_family"] = {
            family: _summarize_groups(by_family[family], k_list) for family in sorted(by_family)
        }
    return summaries


def _validate_scored_row(row):
    if not isinstance(row, dict):
        raise ValueError("Mỗi completion đã chấm phải là dict.")
    for field in ("checkpoint", "family", "id"):
        value = row.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{field} phải là chuỗi khác rỗng.")
    for field in ("sample_idx", "correct", "length"):
        value = row.get(field)
        if type(value) is not int or value < 0:
            raise ValueError(f"{field} phải là số nguyên không âm.")
    if row["correct"] > 1:
        raise ValueError("correct phải bằng 0 hoặc 1.")
    for field in ("greedy", "formatted", "truncated"):
        if type(row.get(field)) is not bool:
            raise ValueError(f"{field} phải là bool.")


def _summarize_groups(groups, k_list):
    sampled_counts = []
    for group in groups:
        sampled_correct = sum(row["correct"] for row in group if not row["greedy"])
        sampled_counts.append((len(group) - 1, sampled_correct))

    rows = [row for group in groups for row in group]
    summary = {
        f"pass_at_{k}": fmean(pass_at_k(n, c, k) for n, c in sampled_counts) for k in k_list
    }
    summary.update(
        greedy_accuracy=fmean(row["correct"] for row in rows if row["greedy"]),
        format_rate=fmean(row["formatted"] for row in rows),
        truncation_rate=fmean(row["truncated"] for row in rows),
        mean_length=fmean(row["length"] for row in rows),
    )
    return summary
