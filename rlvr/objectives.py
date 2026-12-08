"""Scalar exercises for grouped policy objectives."""

from math import isfinite
from statistics import mean, stdev


def _is_finite_number(value):
    return type(value) is int or (type(value) is float and isfinite(value))


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    if scale not in ("group", "batch", "none") or not _is_finite_number(eps) or eps < 0:
        raise ValueError("scale hoặc eps không hợp lệ.")
    if not isinstance(rewards, list) or len(rewards) % G or any(
        not _is_finite_number(reward) for reward in rewards
    ):
        raise ValueError("rewards phải chứa số hữu hạn và có độ dài là bội của G.")
    if not rewards:
        return [], 0.0

    batch_std = None
    if scale == "batch":
        batch_std = stdev(rewards) if len(rewards) > 1 else 0.0

    advantages = []
    zero_std_groups = 0
    for start in range(0, len(rewards), G):
        group = rewards[start:start + G]
        group_mean = mean(group)
        std = batch_std
        if std is None:
            std = stdev(group) if G > 1 else 0.0
        zero_std_groups += std <= 1e-8
        denominator = 1.0 if scale == "none" else std + eps
        if denominator == 0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend((reward - group_mean) / denominator for reward in group)
    return advantages, zero_std_groups / (len(rewards) // G)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if eps_high is None:
        eps_high = eps_low
    if any(not _is_finite_number(value) for value in (ratio, adv, eps_low, eps_high)):
        raise ValueError("Ratio, advantage và epsilon phải là số hữu hạn.")
    if ratio < 0 or eps_low < 0 or eps_high < 0:
        raise ValueError("Ratio và epsilon phải không âm.")

    clipped_ratio = min(max(ratio, 1 - eps_low), 1 + eps_high)
    return float(-min(ratio * adv, clipped_ratio * adv))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là grpo hoặc dapo.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai danh sách cùng kích thước.")
    if not per_token:
        return 0.0

    kept_rows = []
    for losses, flags in zip(per_token, mask, strict=True):
        if not isinstance(losses, list) or not isinstance(flags, list) or len(losses) != len(flags):
            raise ValueError("Token loss và mask phải cùng độ dài trong mỗi completion.")
        if any(not _is_finite_number(loss) for loss in losses):
            raise ValueError("Token loss phải là số hữu hạn.")
        if any(type(flag) is not int or flag not in (0, 1) for flag in flags):
            raise ValueError("Giá trị mask phải là số nguyên 0 hoặc 1.")
        kept_rows.append([loss for loss, flag in zip(losses, flags, strict=True) if flag == 1])

    if loss_type == "grpo":
        return float(mean(mean(row) if row else 0.0 for row in kept_rows))
    kept_tokens = [loss for row in kept_rows for loss in row]
    return float(mean(kept_tokens)) if kept_tokens else 0.0
