import pytest

from dscribe_ad.thai import bad_chars, clean_thai, is_thai, problem, script_problem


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


# Misspellings from the third Replicate run (2026-11-26): tone mark before the vowel, doubled tone mark
@pytest.mark.parametrize("raw, fixed", [
    ("หญิงสาวเดินในตรอกแคบ ท่ีมีซากปรักหักพัง", "หญิงสาวเดินในตรอกแคบ ที่มีซากปรักหักพัง"),
    ("ชายชราเคราขาวนั่่งในห้องมืด", "ชายชราเคราขาวนั่งในห้องมืด"),
    ("ก๊๊าซ", "ก๊าซ"),
    ("เธอ  ยิ้ม​", "เธอ ยิ้ม"),
])
def test_clean_thai_repairs_mark_order_and_doubled_marks(raw, fixed):
    assert clean_thai(raw) == fixed and problem(clean_thai(raw)) is None


@pytest.mark.parametrize("text", ["น้ำตาริน", "ที่นี่", "กำลังใจ", "เธอยิ้ม 2 ครั้ง", "ขึ้นข้อความว่า มูลนิธิเบลนเดอร์นำเสนอ"])
def test_clean_thai_leaves_correct_lines_alone(text):
    assert clean_thai(text) == text


def test_a_mark_with_no_letter_is_a_hard_problem():
    assert "malformed" in script_problem("่เธอเดิน") and "malformed" in script_problem("เธอ ิเดิน")
