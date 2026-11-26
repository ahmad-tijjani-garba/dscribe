import pytest

from dscribe_ad.thai import bad_chars, is_thai, problem


@pytest.mark.parametrize("text", ["ฝนสาดกระจกร้านกาแฟยามค่ำคืน", "เธอยิ้ม 2 ครั้ง", "เขาเดินออกไป, ประตูปิด."])
def test_thai_lines_pass(text):
    assert is_thai(text) and problem(text) is None


@pytest.mark.parametrize("text, why", [
    ("เขาสวมฮู้ด兜", "non-Thai characters: 兜"),           # the v0.5 failure
    ("เธอเปิด laptop", "non-Thai characters"),
    ("", "empty"),
    ("123 ...", "no Thai letters"),
    ("เธอยิ้มค่ะ", "polite particle"),
])
def test_problems_are_named(text, why):
    assert not is_thai(text) or problem(text) is not None
    assert why in problem(text)


def test_bad_chars_lists_each_once():
    assert bad_chars("กabaข兜兜") == "ab兜"
