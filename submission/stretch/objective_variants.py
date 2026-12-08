"""Biến thể objective Dr. GRPO (bonus S4): chia loss theo hằng số thay vì độ dài từng completion."""

import math


def dr_grpo_aggregate(per_token, mask, max_len):
    """Tổng loss token mask=1 chia cho (số completion * max_len); rỗng trả 0.0."""
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len <= 0:
        raise ValueError("max_len phải là int dương")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng số hàng")
    kept = []
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(flags, list) or len(losses) != len(flags):
            raise ValueError("Mỗi hàng phải là list cùng độ dài")
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in losses):
            raise ValueError("Token loss phải là số hữu hạn")
        if not all(type(f) is int and f in (0, 1) for f in flags):
            raise ValueError("Mask chỉ nhận int 0 hoặc 1")
        kept.extend(x for x, f in zip(losses, flags) if f == 1)
    if not per_token:
        return 0.0
    return math.fsum(kept) / (len(per_token) * max_len)
