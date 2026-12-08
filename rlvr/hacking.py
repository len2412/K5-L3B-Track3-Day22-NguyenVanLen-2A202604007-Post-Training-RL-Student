"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import fmean

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")

    negatives = weak_hits = strict_hits = 0
    for row in rows:
        if not isinstance(row, dict) or type(row.get("label")) is not bool:
            raise ValueError("Mỗi ca phải là dict có label kiểu bool.")
        text, answer, truncated = _scoring_fields(row)
        if not row["label"]:
            negatives += 1
            weak_hits += weak_verifier(text, answer) == 1.0
            strict_hits += verify_final_line(text, answer, truncated) == 1.0

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {"weak": weak_hits / negatives, "strict": strict_hits / negatives}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")

    tasks = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str):
            raise ValueError("Mỗi dòng phải là dict có checkpoint kiểu str.")
        if row["checkpoint"] != "dapo":
            continue
        if type(row.get("greedy")) is not bool:
            raise ValueError("greedy phải là bool.")
        if row["greedy"]:
            continue

        task_id, family, sample_idx = row.get("id"), row.get("family"), row.get("sample_idx")
        if not isinstance(task_id, str) or not isinstance(family, str) or type(sample_idx) is not int:
            raise ValueError("id và family phải là str, sample_idx phải là int.")
        text, answer, truncated = _scoring_fields(row)
        task_family, samples = tasks.setdefault(task_id, (family, {}))
        if task_family != family or sample_idx in samples:
            raise ValueError(f"ID {task_id} thuộc nhiều họ hoặc có mẫu trùng.")
        samples[sample_idx] = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)

    by_family = defaultdict(list)
    for family, samples in tasks.values():
        by_family[family].append(fmean(samples.values()))
    return {family: fmean(by_family[family]) for family in sorted(by_family)}


def _scoring_fields(row):
    text, answer, truncated = row.get("text"), row.get("answer"), row.get("truncated")
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        raise ValueError("text và answer phải là str, truncated phải là bool.")
    return text, answer, truncated
