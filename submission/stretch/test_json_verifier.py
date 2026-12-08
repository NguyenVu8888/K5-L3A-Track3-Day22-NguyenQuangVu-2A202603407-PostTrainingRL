"""Kiểm thử cho Bonus S3: verifier JSON net_quantity."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity_json, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 135}', "135", 1.0),
        ('  {"net_quantity": -24}\n', "-24", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
    ],
)
def test_valid_json_net_quantity(text, answer, expected):
    assert verify_json_net_quantity(text, answer) == expected
    assert parse_net_quantity_json(text) == int(answer)


def test_rejects_duplicate_keys():
    # JSON chuẩn của Python nếu không có object_pairs_hook sẽ lấy khóa sau cùng (12) và chấm nhầm 1.0
    dup = '{"net_quantity": 999, "net_quantity": 12}'
    assert parse_net_quantity_json(dup) is None
    assert verify_json_net_quantity(dup, "12") == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),   # bool True == 1 trong Python nhưng phải bị chặn
        ('{"net_quantity": false}', "0"),  # bool False == 0 trong Python nhưng phải bị chặn
    ],
)
def test_rejects_booleans(text, answer):
    assert parse_net_quantity_json(text) is None
    assert verify_json_net_quantity(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        ('{"net_quantity": 13}', "12", False),                    # sai giá trị
        ('{"net_quantity": 12.0}', "12", False),                  # float thay vì int
        ('{"net_quantity": "12"}', "12", False),                  # string thay vì int
        ('{"net_quantity": null}', "0", False),                   # null
        ('{"net_quantity": 12, "extra": 1}', "12", False),        # thừa khóa
        ('{"answer": 12}', "12", False),                          # sai tên khóa
        ('[12]', "12", False),                                    # root không phải object
        ('Lời giải: {"net_quantity": 12}', "12", False),          # có văn bản rác ngoài JSON
        ('{"net_quantity": 12}', "12", True),                     # completion bị cắt ngang
    ],
)
def test_rejects_wrong_values_and_schema(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated) == 0.0