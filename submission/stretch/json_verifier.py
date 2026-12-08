"""Verifier C1 cho đầu ra JSON {"net_quantity": <số nguyên>} (bonus S3)."""

import json
import re

_CANON = re.compile(r"0|-?[1-9][0-9]*")
_KEY = "net_quantity"


def _no_duplicates(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"Khóa trùng: {key}")
        seen[key] = value
    return seen


def _parse_int(token):
    if token == "-0":
        raise ValueError("-0 không hợp lệ")
    return int(token)


def _reject_float(token):
    raise ValueError(f"Số không nguyên: {token}")


def _reject_constant(token):
    raise ValueError(f"Hằng không hợp lệ: {token}")


def parse_net_quantity(text):
    """Trả int của trường net_quantity, hoặc None nếu đầu ra sai hợp đồng."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text, object_pairs_hook=_no_duplicates, parse_int=_parse_int,
                           parse_float=_reject_float, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or _KEY not in value:
        return None
    number = value[_KEY]
    return number if type(number) is int else None


def verify_json(text, answer, truncated=False):
    """Trả 1.0 khi JSON hợp lệ và net_quantity bằng answer, ngược lại 0.0."""
    if (not isinstance(text, str) or not isinstance(answer, str) or not _CANON.fullmatch(answer)
            or type(truncated) is not bool or truncated):
        return 0.0
    value = parse_net_quantity(text)
    return 1.0 if value is not None and str(value) == answer else 0.0
