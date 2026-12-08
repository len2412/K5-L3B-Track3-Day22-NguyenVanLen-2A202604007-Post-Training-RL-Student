"""Split tasks and calibrate offline group sampling."""

from itertools import islice, zip_longest
import json
import re
from statistics import mean

from .prompting import prompt_hash


_PRECEDENCE = {"+": 1, "-": 1, "*": 2}
_SPLIT_PRIORITY = {"train_pool": 2, "dev": 1, "heldout": 0}


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là chuỗi.")

    tokens = iter(re.finditer(r"[0-9]+|\S", expr))
    token = next(tokens, None)

    def parse_atom():
        nonlocal token
        if token is None:
            raise ValueError("Thiếu toán hạng.")
        if token.group() == "(":
            token = next(tokens, None)
            result = parse_expression()
            if token is None or token.group() != ")":
                raise ValueError("Thiếu dấu đóng ngoặc.")
            token = next(tokens, None)
            return result

        negative = token.group() == "-"
        if negative:
            sign_end = token.end()
            token = next(tokens, None)
            if token is None or token.start() != sign_end:
                raise ValueError("Dấu âm phải liền trước số nguyên.")
        if re.fullmatch(r"[0-9]+", token.group()) is None:
            raise ValueError("Toán hạng phải là số nguyên ASCII.")

        digits = token.group().lstrip("0") or "0"
        token = next(tokens, None)
        return f"-{digits}" if negative and digits != "0" else digits

    def parse_expression(min_precedence=1):
        nonlocal token
        left = parse_atom()
        while token is not None:
            operator = token.group()
            precedence = _PRECEDENCE.get(operator, 0)
            if precedence < min_precedence:
                break
            token = next(tokens, None)
            right = parse_expression(precedence + 1)
            if operator != "-" and right < left:
                left, right = right, left
            left = f"({left}{operator}{right})"
        return left

    result = parse_expression()
    if token is not None:
        raise ValueError("Có ký tự thừa hoặc toán tử không hợp lệ.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")

    candidates = []
    for row in rows:
        task_id, family = _task_identity(row)
        expr = row.get("expr")
        prompt = row.get("prompt")
        original_split = row.get("split")
        if not isinstance(expr, str) or original_split not in ("train_pool", "dev", "heldout"):
            raise ValueError(f"Biểu thức hoặc split không hợp lệ cho {task_id}.")
        if not isinstance(prompt, list) or any(
            not isinstance(message, dict)
            or not isinstance(message.get("role"), str)
            or not isinstance(message.get("content"), str)
            for message in prompt
        ):
            raise ValueError(f"Prompt không hợp lệ cho {task_id}.")

        split = "heldout" if family in heldout_families else original_split
        if split == "heldout" and family not in heldout_families:
            raise ValueError(f"Họ {family} không thuộc held-out.")
        try:
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
            prompt_digest = prompt_hash(prompt)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Dòng {task_id} không thể ghi dưới dạng JSON.") from error
        order = (task_id, _SPLIT_PRIORITY[split], canonical_row)
        candidates.append((order, split, prompt_digest, expr_fingerprint(expr), row))

    splits = {name: [] for name in _SPLIT_PRIORITY}
    seen_ids, seen_prompts, seen_expressions = set(), set(), set()
    for order, split, prompt_digest, fingerprint, row in sorted(
        candidates, key=lambda candidate: candidate[0]
    ):
        task_id = order[0]
        if task_id in seen_ids or prompt_digest in seen_prompts or fingerprint in seen_expressions:
            continue
        splits[split].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(prompt_digest)
        seen_expressions.add(fingerprint)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError("p phải nằm trong [0, 1].")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    return float(p) ** G + (1.0 - p) ** G


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if type(n) is not int or n < 0 or type(per_family) is not bool:
        raise ValueError("n phải là số nguyên không âm và per_family phải là bool.")
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8 với lo và hi là số nguyên.")

    rates = _passrates_by_id(passrates)
    eligible = sorted(
        (row for row in rates.values() if lo <= row["c"] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError("Không đủ ID đáp ứng ngưỡng calibration.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])
    family_ids = [by_family[family] for family in sorted(by_family)]
    ordered_ids = (
        task_id for round_ids in zip_longest(*family_ids)
        for task_id in round_ids if task_id is not None
    )
    return list(islice(ordered_ids, n))


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    if not isinstance(ids, list) or any(not isinstance(task_id, str) for task_id in ids):
        raise ValueError("ids phải là danh sách chuỗi.")

    rates = _passrates_by_id(passrates)
    if len(set(ids)) != len(ids) or any(task_id not in rates for task_id in ids):
        raise ValueError("ID thiếu hoặc trùng trong danh sách yêu cầu.")
    if not ids:
        return 0.0
    return mean(zero_std_prob(rates[task_id]["c"] / 8, G) for task_id in ids)


def _task_identity(row):
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là một dict.")
    task_id = row.get("id")
    family = row.get("family")
    if not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family:
        raise ValueError("id và family phải là chuỗi khác rỗng.")
    return task_id, family


def _passrates_by_id(passrates):
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là danh sách.")
    rates = {}
    for row in passrates:
        task_id, _ = _task_identity(row)
        correct = row.get("c")
        samples = row.get("n", 8)
        if type(correct) is not int or not 0 <= correct <= 8:
            raise ValueError(f"Giá trị c không hợp lệ cho {task_id}.")
        if type(samples) is not int or samples != 8 or task_id in rates:
            raise ValueError(f"Số mẫu không hợp lệ hoặc ID trùng: {task_id}.")
        rates[task_id] = row
    return rates
