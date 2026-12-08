import pytest

from json_verifier import verify_json


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 12}', "12"),
    ('{"net_quantity": -12}', "-12"),
    ('{"net_quantity": 0}', "0"),
    ('  {"net_quantity": 12}\n', "12"),
    ('{"net_quantity": 12, "note": "ok"}', "12"),
])
def test_valid_outputs_accepted(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 1, "net_quantity": 12}', "12"),               # khóa trùng, giá trị cuối đúng
    ('{"net_quantity": 12, "net_quantity": 1}', "12"),               # khóa trùng, giá trị đầu đúng
    ('{"a": {"x": 1, "x": 2}, "net_quantity": 12}', "12"),           # khóa trùng ở tầng lồng
    ('{"net_quantity": true}', "1"),                                  # bool
    ('{"net_quantity": false}', "0"),
    ('{"net_quantity": 13}', "12"),                                   # giá trị sai
    ('{"net_quantity": 12.0}', "12"),                                 # số thực
    ('{"net_quantity": 1.2e1}', "12"),
    ('{"net_quantity": "12"}', "12"),                                 # chuỗi
    ('{"net_quantity": 012}', "12"),                                  # số 0 đầu, JSON sai
    ('{"net_quantity": -0}', "0"),
    ('{"net_quantity": NaN}', "0"),
    ('{"quantity": 12}', "12"),                                       # thiếu khóa
    ('[12]', "12"),                                                   # không phải object
    ('```json\n{"net_quantity": 12}\n```', "12"),                     # hàng rào markdown
    ('Đáp số: 12', "12"),                                             # không phải JSON
    ('{"net_quantity": 12', "12"),                                    # JSON cắt dở
])
def test_bad_outputs_rejected(text, answer):
    assert verify_json(text, answer) == 0.0


def test_truncated_and_bad_arguments():
    assert verify_json('{"net_quantity": 12}', "12", True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json(None, "12") == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0
    assert verify_json('{"net_quantity": 12}', "12", 1) == 0.0
