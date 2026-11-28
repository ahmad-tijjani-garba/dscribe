import pytest

from dscribe_ad.config import Settings
from dscribe_ad.pauses import Gap, Slot
from dscribe_ad.scheduler import WordRate, fit_check, schedule_lines, token
from dscribe_ad.writer import Candidate

S = Settings()


class FakeVoice:
    """Thai at 11 characters per second (spaces ignored), sped up by `speed`."""
    name = "fake"

    def __init__(self, cps=11.0, honour_speed=True):
        self.cps, self.honour_speed, self.calls = cps, honour_speed, []

    def seconds(self, text, speed=1.0):
        self.calls.append((text, speed))
        base = len(text.replace(" ", "")) / self.cps
        return round(base / speed if self.honour_speed else base, 3)


def th(n, ch="ก"):
    return ch * n                       # n characters = n / 11 seconds


def _setup(gaps, slot_specs):
    """gaps: [(start, end)]; slot_specs: [(slot_start, slot_end, gap_index)]"""
    G = [Gap(a, b, (a - 0.25, b + 0.25), k, k + 1) for k, (a, b) in enumerate(gaps)]
    sl = [Slot(f"s{k + 1:04d}", a, b, (a, b), (G[g].before, G[g].after), g, [], [k + 1])
          for k, (a, b, g) in enumerate(slot_specs)]
    return G, sl


def _run(cands, gaps, slots, voice=None, s=S):
    voice = voice or FakeVoice()
    res = schedule_lines({c.slot_id: c for c in cands}, slots, gaps, voice, s)
    return fit_check(res, gaps, voice, s)


def test_two_lines_in_one_pause_never_overlap_and_keep_a_breath():
    gaps, slots = _setup([(10.0, 16.0)], [(10.0, 13.0, 0), (13.3, 16.0, 0)])
    cands = [Candidate("s0001", 2, [th(22)], ["A man sits."]), Candidate("s0002", 2, [th(22, "ข")], ["He reads."])]
    res = _run(cands, gaps, slots)
    a, b = sorted(res.choices, key=lambda c: c.start)
    assert (a.text, b.text) == (th(22), th(22, "ข")) and a.text_en == "A man sits."
    assert 10.0 - 1e-9 <= a.start and a.end + S.breath_sec <= b.start + 1e-9 and b.end <= 16.0 + 1e-9
    assert a.limit <= b.start and b.limit == 16.0 and res.fit["fitted"] == 2


def test_speeds_up_when_only_that_fits():
    gaps, slots = _setup([(10.0, 14.2)], [(10.0, 14.2, 0)])
    res = _run([Candidate("s0001", 3, [th(48)], ["x"])], gaps, slots)          # 4.36 s; 3.79 s at 1.15x
    (c,) = res.choices
    assert c.speed == S.max_speed and c.seconds == pytest.approx(48 / 11 / 1.15, abs=0.002)
    assert res.fit == {"fitted": 1, "shortened": 0, "sped_up": 1, "dropped": 0}


def test_takes_the_short_wording_when_the_full_one_cannot_fit():
    gaps, slots = _setup([(10.0, 13.0)], [(10.0, 13.0, 0)])
    res = _run([Candidate("s0001", 3, [th(80), th(20)], ["long", "short"])], gaps, slots)
    (c,) = res.choices
    assert c.variant == 1 and c.text == th(20) and c.text_en == "short" and c.speed == 1.0
    assert res.fit["shortened"] == 1


def test_prefers_the_full_wording_when_it_fits():
    gaps, slots = _setup([(10.0, 20.0)], [(10.0, 20.0, 0)])
    res = _run([Candidate("s0001", 2, [th(60), th(20)], ["long", "short"])], gaps, slots)
    assert res.choices[0].variant == 0 and res.choices[0].speed == 1.0


def test_never_the_same_line_twice_in_a_row():
    gaps, slots = _setup([(10.0, 14.0), (16.0, 20.0)], [(10.0, 14.0, 0), (16.0, 20.0, 1)])
    same = th(22)
    res = _run([Candidate("s0001", 2, [same], ["x"]), Candidate("s0002", 2, [same], ["x"])], gaps, slots)
    assert len(res.choices) == 1 and len(res.not_chosen) == 1


def test_density_cap_drops_the_least_important():
    specs, imps = [], [3, 1, 3, 2, 3, 1, 3, 3]
    gaps_ = [(10.0 + 7 * k, 14.0 + 7 * k) for k in range(8)]                  # 8 pauses within 60 s
    gaps, slots = _setup(gaps_, [(a, b, k) for k, (a, b) in enumerate(gaps_)])
    cands = [Candidate(f"s{k + 1:04d}", imps[k], [th(20, chr(0x0E01 + k))], ["x"]) for k in range(8)]
    res = _run(cands, gaps, slots, s=Settings(max_lines_per_min="standard:6"))
    assert len(res.choices) == 6 and sorted(res.density_dropped) == ["s0002", "s0006"]
    assert len(_run(cands, gaps, slots).choices) == 8                         # default standard cap is 10


def test_scheduler_measures_each_speed_instead_of_dividing():
    gaps, slots = _setup([(10.0, 14.2)], [(10.0, 14.2, 0)])
    voice = FakeVoice()
    schedule_lines({"s0001": Candidate("s0001", 3, [th(48)], ["x"])}, slots, gaps, voice, S)
    assert (th(48), 1.0) in voice.calls and (th(48), S.max_speed) in voice.calls


def test_fit_check_drops_a_line_whose_real_length_overruns():
    gaps, slots = _setup([(10.0, 14.2)], [(10.0, 14.2, 0)])
    voice = FakeVoice(honour_speed=False)          # the scheduler expects 1.15x to be shorter; this voice is not
    res = schedule_lines({"s0001": Candidate("s0001", 3, [th(48)], ["x"])}, slots, gaps, FakeVoice(), S)
    res = fit_check(res, gaps, voice, S)
    assert res.choices == [] and res.does_not_fit == ["s0001"] and res.fit["dropped"] == 1


def test_lines_stay_near_their_event():
    gaps, slots = _setup([(10.0, 60.0)], [(50.0, 53.0, 0)])
    res = _run([Candidate("s0001", 2, [th(22)], ["x"])], gaps, slots)
    c = res.choices[0]
    mid = (c.start + c.end) / 2
    assert abs(mid - 51.5) <= S.wwh_delta_sec + 1e-6 and c.start >= 10.0


def test_english_estimate_and_tokens():
    assert WordRate(2.5).seconds("A woman walks in.") == pytest.approx(4 / 2.5, abs=0.001)
    assert token("ฝน ตก") == token("ฝน  ตก") != token("ฝนตก") and token("ฝน").isascii()
    gaps, slots = _setup([(10.0, 14.0)], [(10.0, 14.0, 0)])
    res = schedule_lines({"s0001": Candidate("s0001", 2, [], ["A woman walks in."])}, slots, gaps,
                         WordRate(2.5), S, primary="en")
    assert res.choices[0].text == "A woman walks in."


def test_lines_per_min_setting():
    assert Settings(density="sparse").lines_per_min() == 3 and Settings().lines_per_min() == 10
    assert Settings.from_env({"AD_WWH_CENTRE": "false"}).wwh_centre is False


# from the fourth Replicate run (2026-11-26): the title said twice in a row with slightly different wording
TITLE, TITLE_AGAIN = "ชื่อเรื่อง ซินเทล", "ชื่อเรื่อง ซินเทล บนหน้าจอ"
CREDITS = "ข้อความว่า โปรเจกต์หนังเปิดดูเรียน นำเสนอ ซินเทล"


def test_near_repeat_is_dropped_but_new_information_stays():
    gaps, slots = _setup([(10.0, 14.0), (15.0, 19.0), (20.0, 25.0)],
                         [(10.0, 14.0, 0), (15.0, 19.0, 1), (20.0, 25.0, 2)])
    cands = [Candidate("s0001", 3, [TITLE], ["Title."]), Candidate("s0002", 3, [TITLE_AGAIN], ["Title again."]),
             Candidate("s0003", 3, [CREDITS], ["Credits."])]
    res = _run(cands, gaps, slots)
    assert [c.slot_id for c in res.choices] == ["s0001", "s0003"] and res.repeat_dropped == ["s0002"]


def test_the_more_important_of_two_repeats_stays():
    gaps, slots = _setup([(10.0, 14.0), (15.0, 19.0)], [(10.0, 14.0, 0), (15.0, 19.0, 1)])
    cands = [Candidate("s0001", 1, [TITLE], ["x"]), Candidate("s0002", 3, [TITLE_AGAIN], ["y"])]
    res = _run(cands, gaps, slots)
    assert [c.slot_id for c in res.choices] == ["s0002"] and res.repeat_dropped == ["s0001"]


def test_repeats_far_apart_or_with_the_check_off_are_kept():
    gaps, slots = _setup([(10.0, 14.0), (80.0, 84.0)], [(10.0, 14.0, 0), (80.0, 84.0, 1)])
    cands = [Candidate("s0001", 3, [TITLE], ["x"]), Candidate("s0002", 3, [TITLE_AGAIN], ["y"])]
    assert len(_run(cands, gaps, slots).choices) == 2                         # over 60 s apart: a reminder is fine
    gaps, slots = _setup([(10.0, 14.0), (15.0, 19.0)], [(10.0, 14.0, 0), (15.0, 19.0, 1)])
    assert len(_run(cands, gaps, slots, s=Settings(repeat_similarity=0)).choices) == 2


def test_repeat_about_27_s_later_is_dropped():
    # Thai drama pilot (2026-11-28): this line was read twice about 27 s apart with the old 20 s window
    line = "ชายสวมเสื้อกล้ามสีขาวถือไฟฉายเดินลงบันได"
    gaps, slots = _setup([(10.0, 16.0), (37.0, 43.0)], [(10.0, 16.0, 0), (37.0, 43.0, 1)])
    cands = [Candidate("s0001", 2, [line], ["x"]), Candidate("s0002", 2, [line + "ช้าๆ"], ["y"])]
    res = _run(cands, gaps, slots)
    assert [c.slot_id for c in res.choices] == ["s0001"] and res.repeat_dropped == ["s0002"]
    assert S.repeat_window_sec == 60.0


@pytest.mark.parametrize("a, b", [
    ("หญิงสาวเดินในตรอกแคบที่เต็มไปด้วยเศษอิฐ", "หญิงสาวยื่นมือไปหามังกร"),
    ("มังกรบินอยู่เหนือทะเลทราย", "มังกรบินอยู่ในท้องฟ้าสีส้ม"),
    ("หญิงสาวผมแดงยื่นมือออก", "หญิงสาวผมแดงหยุดมองซากปรักหักพังรอบตัว"),
])
def test_lines_about_the_same_person_or_thing_are_not_repeats(a, b):
    from dscribe_ad.scheduler import near_repeat
    assert not near_repeat(a, b, S.repeat_similarity)
