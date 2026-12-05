import re

from dscribe_ad.config import Settings
from dscribe_ad.contracts import load_transcript_file, parse_transcript
from dscribe_ad.llm import LLMClient, LLMConfig
from dscribe_ad.pauses import Slot
from dscribe_ad.service import llm_clients
from dscribe_ad.writer import REPLY_SCHEMA, budget, system_prompt, target, write

from fake_llm import FakeLLM, completion

CFG = LLMConfig("https://openrouter.ai/api/v1", "sk-test", "qwen/qwen3.8-27b", retries=1)
S = Settings(write_parallel=1)          # one call at a time: most tests script the replies in order


def _slots(n, start=10.0, length=3.0):
    out = []
    for k in range(n):
        a = start + k * (length + 2)
        out.append(Slot(f"s{k + 1:04d}", a, a + length, (a - 1, a + length), (None, None), k))
    return out


def _grids(tmp_path, slots):
    g = {}
    for sl in slots:
        p = tmp_path / f"{sl.id}.jpg"
        p.write_bytes(b"\xff\xd8jpeg")
        g[sl.id] = p
    return g


def _line(sid, imp=2, th="ผู้หญิงเดินเข้ามา", th_s="เธอเข้ามา", en="A woman walks in.", en_s="She enters."):
    return {"slot_id": sid, "importance": imp, "th_full": th, "th_short": th_s, "en_full": en, "en_short": en_s}


def _answer_all(body):
    """Reply with one good line per slot named in the prompt."""
    ids = re.findall(r"SLOT (s\d{4})", body["messages"][1]["content"][0]["text"])
    return completion({"lines": [_line(i) for i in ids], "characters": ["Mali: woman in a yellow raincoat"]})


def _write(fake, slots, grids, transcript=None, s=S):
    t = transcript or parse_transcript({"language": "th", "segments": []})
    return write(slots, grids, t, s, LLMClient(CFG, fake.client(), sleep=lambda x: None))


def test_batches_and_images(tmp_path):
    slots = _slots(20)
    fake = FakeLLM([_answer_all])
    res = _write(fake, slots, _grids(tmp_path, slots))
    assert len(fake.requests) == 2                                         # 15 + 5 slots
    assert [FakeLLM.images(b) for b in fake.requests] == [15, 5]
    assert len(res.candidates) == 20 and res.thai_check == {"passed": 20, "retried": 0, "failed": 0}
    c = res.candidates["s0001"]
    assert c.th == ["ผู้หญิงเดินเข้ามา", "เธอเข้ามา"] and c.en == ["A woman walks in.", "She enters."] and c.importance == 2
    assert res.usage.calls == 2 and fake.requests[0]["response_format"]["json_schema"]["schema"] == REPLY_SCHEMA


def test_each_grid_comes_right_after_its_slot_label(tmp_path):
    slots = _slots(3)
    fake = FakeLLM([_answer_all])
    _write(fake, slots, _grids(tmp_path, slots))
    content = fake.requests[0]["messages"][1]["content"]
    labels = [c["text"] for c in content[1:] if c["type"] == "text"]
    assert labels == ["image 1 = SLOT s0001 (pause 10.0-13.0 s)", "image 2 = SLOT s0002 (pause 15.0-18.0 s)",
                      "image 3 = SLOT s0003 (pause 20.0-23.0 s)"]
    kinds = [c["type"] for c in content[1:]]
    assert kinds == ["text", "image_url"] * 3                     # label, then its image
    assert "image 2" in content[0]["text"]                       # the timeline still names the image


def test_system_prompt_says_describe_your_own_image():
    p = system_prompt(S)
    assert "image N = SLOT <id>" in p and "never a neighbouring slot's" in p


def test_context_carries_into_the_next_batch(tmp_path):
    slots = _slots(16)
    fake = FakeLLM([_answer_all])
    _write(fake, slots, _grids(tmp_path, slots))
    second = FakeLLM.user_text(fake.requests[1])
    assert "Characters so far: Mali: woman in a yellow raincoat" in second
    assert "Lines already written" in second and "ผู้หญิงเดินเข้ามา" in second


def test_prompt_has_dialogue_slots_limits_and_images(tmp_path, contracts_dir):
    t = load_transcript_file(contracts_dir / "asr_input.example.json")
    slots = [Slot("s0001", 8.45, 15.25, (4.45, 15.25), (2, 3), 0, [11.2], [2, 3])]
    fake = FakeLLM([_answer_all])
    _write(fake, slots, _grids(tmp_path, slots), t)
    text = FakeLLM.user_text(fake.requests[0])
    th_chars, en_words = budget(slots[0].seconds, S)
    assert "DIALOGUE 4.1-6.4 [SPEAKER_1]: ขอโทษนะคะ ที่นี่มีคนนั่งไหมคะ" in text
    assert "(6.8 s) | image 1" in text
    assert f"at most {th_chars} Thai characters" in text and f"at most {en_words} words" in text
    assert f"th_full about {target(slots[0].seconds, S)}, at most {th_chars}" in text     # 6.8 s: a target
    assert "shot changes at 11.2" in text
    assert text.index("DIALOGUE 4.1") < text.index("DIALOGUE 7.0") < text.index("SLOT s0001")
    assert "DIALOGUE 15.5" not in text                       # dialogue after the batch's last pause is left out


def test_skips_importance_zero_missing_and_slots_without_images(tmp_path):
    slots = _slots(3)
    grids = _grids(tmp_path, slots[:2])                      # third slot has no frame grid
    fake = FakeLLM([completion({"lines": [_line("s0001", imp=0, th="", th_s="", en="", en_s=""), _line("s0003")],
                                "characters": []})])
    res = _write(fake, slots, grids)
    assert res.skipped == {"s0001": "no_line", "s0002": "no_line"} and list(res.candidates) == ["s0003"]
    assert FakeLLM.images(fake.requests[0]) == 2 and "no image" in FakeLLM.user_text(fake.requests[0])


def test_non_thai_line_is_fixed(tmp_path):
    slots = _slots(2)
    fake = FakeLLM([
        completion({"lines": [_line("s0001", th="เขาสวมฮู้ด兜"), _line("s0002")], "characters": []}),
        completion({"lines": [{"slot_id": "s0001", "th_full": "เขาสวมเสื้อฮู้ด", "th_short": "เขาสวมฮู้ด"}]}),
    ])
    res = _write(fake, slots, _grids(tmp_path, slots))
    assert res.candidates["s0001"].th == ["เขาสวมเสื้อฮู้ด", "เขาสวมฮู้ด"]
    assert res.thai_check == {"passed": 1, "retried": 1, "failed": 0}
    fix = fake.requests[1]
    assert FakeLLM.images(fix) == 0 and "non-Thai characters: 兜" in FakeLLM.user_text(fix)


def test_thai_that_never_passes_is_dropped(tmp_path):
    slots = _slots(1)
    bad = completion({"lines": [_line("s0001", th="She walks in")], "characters": []})
    still_bad = completion({"lines": [{"slot_id": "s0001", "th_full": "She walks in", "th_short": "in"}]})
    fake = FakeLLM([bad, still_bad])
    res = _write(fake, slots, _grids(tmp_path, slots))
    assert res.skipped == {"s0001": "thai_check_failed"} and res.thai_check["failed"] == 1
    assert len(fake.requests) == 1 + S.thai_retries


def test_nbtc_style_problem_is_fixed(tmp_path):
    slots = _slots(1)
    fake = FakeLLM([
        completion({"lines": [_line("s0001", th="เธอกำลังเดินเข้ามา", th_s="เธอเข้ามา")], "characters": []}),
        completion({"lines": [{"slot_id": "s0001", "th_full": "เธอเดินเข้ามา", "th_short": "เธอเข้ามา"}]}),
    ])
    res = _write(fake, slots, _grids(tmp_path, slots))
    assert res.candidates["s0001"].th == ["เธอเดินเข้ามา", "เธอเข้ามา"]
    assert res.nbtc["fixed"] == 1 and res.nbtc["flagged"] == 0 and res.thai_check["passed"] == 1
    assert "กำลัง" in FakeLLM.user_text(fake.requests[1]) and "NBTC 3.3" in FakeLLM.user_text(fake.requests[1])


def test_nbtc_style_problem_that_stays_is_kept_and_counted(tmp_path):
    slots = _slots(1)
    same = {"lines": [_line("s0001", th="เธอกำลังเดินเข้ามา", th_s="เธอเข้ามา")], "characters": []}
    fix_same = {"lines": [{"slot_id": "s0001", "th_full": "เธอกำลังเดินเข้ามา", "th_short": "เธอเข้ามา"}]}
    fake = FakeLLM([completion(same), completion(fix_same)])
    res = _write(fake, slots, _grids(tmp_path, slots))
    assert "s0001" in res.candidates and res.skipped == {}           # wording problems never cost the line
    assert res.nbtc["flagged"] == 1 and res.nbtc["flags"] == {"กำลัง": 1}
    assert len(fake.requests) == 1 + S.thai_retries


def test_video_talk_that_stays_is_trimmed_to_the_clean_wording(tmp_path):
    slots = _slots(1)
    blur = "หน้าจอเบลอแล้วเปลี่ยนเป็นห้องเรียน"
    first = {"lines": [_line("s0001", th=blur, th_s="ครูยืนหน้าห้อง", en="Blur to a classroom.", en_s="A teacher.")],
             "characters": []}
    fix_same = {"lines": [{"slot_id": "s0001", "th_full": blur, "th_short": "ครูยืนหน้าห้อง"}]}
    fake = FakeLLM([completion(first), completion(fix_same)])
    res = _write(fake, slots, _grids(tmp_path, slots))
    c = res.candidates["s0001"]
    assert c.th == ["ครูยืนหน้าห้อง"] and c.en == ["A teacher."]          # the blur wording is never read
    assert res.nbtc["trimmed"] == 1 and res.nbtc["flagged"] == 0 and res.skipped == {}


def test_video_talk_in_every_wording_drops_the_line(tmp_path):
    slots = _slots(1)
    bad = {"lines": [_line("s0001", th="หน้าจอเบลอแล้วเปลี่ยนเป็นตลาด", th_s="ซูมเข้าไปที่ตลาด")], "characters": []}
    fix_same = {"lines": [{"slot_id": "s0001", "th_full": "หน้าจอเบลอแล้วเปลี่ยนเป็นตลาด",
                           "th_short": "ซูมเข้าไปที่ตลาด"}]}
    fake = FakeLLM([completion(bad), completion(fix_same)])
    res = _write(fake, slots, _grids(tmp_path, slots))
    assert "s0001" not in res.candidates and res.skipped == {"s0001": "thai_check_failed"}
    assert res.nbtc["dropped"] == 1 and res.nbtc["flagged"] == 0


def test_new_scene_is_marked(tmp_path):
    slots = [Slot("s0001", 10.0, 13.0, (9.0, 13.0), (None, None), 0), Slot("s0002", 20.0, 23.0, (20.0, 23.0), (None, None), 1)]
    fake = FakeLLM([_answer_all])
    write(slots, _grids(tmp_path, slots), parse_transcript({"language": "th", "segments": []}), S,
          LLMClient(CFG, fake.client(), sleep=lambda x: None), scene_starts=[0.0, 9.5])
    text = FakeLLM.user_text(fake.requests[0])
    first, second = [l for l in text.splitlines() if l.startswith("SLOT")]
    assert "new scene" in first and "new scene" not in second


def test_cut_off_reply_splits_the_batch(tmp_path):
    slots = _slots(4)
    calls = []

    def reply(body):
        ids = re.findall(r"SLOT (s\d{4})", FakeLLM.user_text(body))
        calls.append(len(ids))
        if len(ids) > 2:
            return completion('{"lines": [', finish="length")
        return completion({"lines": [_line(i) for i in ids], "characters": []})

    res = _write(FakeLLM([reply]), slots, _grids(tmp_path, slots))
    assert calls == [4, 2, 2] and len(res.candidates) == 4


def test_model_error_marks_the_batch_and_continues(tmp_path):
    slots = _slots(16)
    fake = FakeLLM([(400, {"error": {"message": "image too large"}}), _answer_all])
    res = _write(fake, slots, _grids(tmp_path, slots))
    assert sum(v == "model_error" for v in res.skipped.values()) == 15 and len(res.candidates) == 1
    assert "image too large" in res.errors[0]


def test_text_model_setting_gives_a_second_client():
    s = Settings(llm_api_key="k", text_model="qwen/qwen3-32b")
    vlm, text = llm_clients(s)
    assert vlm.cfg.model == "qwen/qwen3.5-397b-a17b" and text.cfg.model == "qwen/qwen3-32b"
    same_v, same_t = llm_clients(Settings(llm_api_key="k"))
    assert same_v is same_t
    assert "llm_api_key" not in repr(s)                       # the key never appears when settings are printed


def test_system_prompt_has_density_and_thai_rules():
    p = system_prompt(Settings(density="sparse"))
    assert "2-3 lines per minute" in p and "Thai script only" in p and '{"lines"' in p


def test_time_limit_marks_the_slots_left_as_model_errors(tmp_path):
    from test_llm import Clock

    slots = _slots(20)
    clock = Clock()

    def slow_answer(body):                  # each call takes 100 s on the fake clock (under the 120 s limit)
        clock.now += 100
        return _answer_all(body)

    fake = FakeLLM([slow_answer])
    llm = LLMClient(CFG, fake.client(), sleep=lambda x: None, clock=clock)
    llm.deadline = 104.0                    # after the first call only 4 s are left: under the 5 s minimum
    res = write(slots, _grids(tmp_path, slots), parse_transcript({"language": "th", "segments": []}), S, llm)
    assert len(fake.requests) == 1 and len(res.candidates) == 15            # the first batch still counts
    assert [v for v in res.skipped.values()] == ["model_error"] * 5 and "time limit" in res.errors[0]


def test_system_prompt_translates_on_screen_words_and_spells_only_names():
    p = system_prompt(S)
    assert "translate ordinary words into Thai" in p and "นำเสนอ" in p and "never the whole credit card" in p
    assert "Read on-screen text exactly as written" not in p                 # made the model spell out English


def test_misordered_thai_marks_are_repaired_without_a_retry(tmp_path):
    slots = _slots(1)
    raw = "เธอเดินในตรอกท่ีมืด"                       # tone mark before the vowel
    fake = FakeLLM([completion({"lines": [_line("s0001", th=raw, th_s="เธอนั่่ง")], "characters": []})])
    res = _write(fake, slots, _grids(tmp_path, slots))
    assert res.candidates["s0001"].th == ["เธอเดินในตรอกที่มืด", "เธอนั่ง"]
    assert len(fake.requests) == 1 and res.thai_check == {"passed": 1, "retried": 0, "failed": 0}


def test_target_length_only_in_longer_slots(tmp_path):
    # Thai drama pilot (2026-11-28): lines used 30-45% of pauses over 6 s, so slots of 3 s or more get a target
    assert target(2.5, S) == 0 and target(6.0, S) == int(budget(6.0, S)[0] * S.fill_share) > 0
    assert S.thai_chars_per_sec == 15.0                     # VachanaTTS th_f_1 reads about 15.6 characters/s
    slots = _slots(2, length=2.0)
    fake = FakeLLM([_answer_all])
    _write(fake, slots, _grids(tmp_path, slots))
    text = FakeLLM.user_text(fake.requests[0])
    assert "th_full about" not in text and "th_full at most 30 Thai characters" in text
    assert target(6.0, Settings(fill_share=0)) == 0


def test_parallel_waves_keep_slot_order_and_carry_context(tmp_path):
    slots = _slots(50)                                       # batches of 15, 15, 15, 5: waves of 3 and 1
    fake = FakeLLM([_answer_all])
    res = _write(fake, slots, _grids(tmp_path, slots), s=Settings(write_parallel=3))
    prompts = [FakeLLM.user_text(b) for b in fake.requests]
    last = [p for p in prompts if "SLOT s0046" in p]
    first_wave = [p for p in prompts if "SLOT s0046" not in p]
    assert len(prompts) == 4 and len(last) == 1 and len(first_wave) == 3
    assert not any("Lines already written" in p for p in first_wave)
    assert "Lines already written" in last[0] and "Characters so far: Mali" in last[0]
    assert list(res.candidates) == [sl.id for sl in slots]                  # slot order, whoever answers first
    assert res.usage.calls == 4


def test_made_up_name_is_rejected_and_rewritten(tmp_path):
    # Thai drama pilot (2026-11-28): names in neither the dialogue nor the professional AD (จิ๋ม, มุก, ป๊ะป๋า)
    t = parse_transcript({"language": "th", "segments": [{"id": 1, "start": 1.0, "end": 2.0, "text": "น้อย มานี่เร็ว"}]})
    slots = _slots(16)                                       # two batches, one after the other

    def reply(body):
        text = FakeLLM.user_text(body)
        if text.startswith("Rewrite th_full"):
            ids = re.findall(r"^(s\d{4}) \|", text, re.M)
            return completion({"lines": [{"slot_id": i, "th_full": "เด็กหญิงผมสั้นยิ้มให้น้อย",
                                          "th_short": "เด็กหญิงยิ้ม"} for i in ids]})
        ids = re.findall(r"SLOT (s\d{4})", text)
        return completion({"lines": [_line(i, th="จิ๋มยิ้มให้น้อย", th_s="จิ๋มยิ้ม") for i in ids],
                           "characters": ["จิ๋ม: เด็กหญิงผมสั้น", "น้อย: เด็กชายหมวกแดง", "ครูผู้หญิง: เสื้อชมพู"]})

    fake = FakeLLM([reply])
    s = Settings(write_parallel=1, names_near_sec=60.0)        # off by default since 2026-11-29
    res = write(slots, _grids(tmp_path, slots), t, s, LLMClient(CFG, fake.client(), sleep=lambda x: None),
                known_names=["น้อย — เด็กชายที่เพื่อนเรียก"])
    assert "จิ๋ม" in res.names["rejected"] and res.names["known"] == ["น้อย — เด็กชายที่เพื่อนเรียก"]
    assert len(res.candidates) == 16 and all("จิ๋ม" not in w for c in res.candidates.values() for w in c.th)
    assert res.characters == ["น้อย: เด็กชายหมวกแดง", "ครูผู้หญิง: เสื้อชมพู"]       # generic labels are not checked
    texts = [FakeLLM.user_text(b) for b in fake.requests]
    assert "KNOWN NAMES" in texts[0] and "น้อย — เด็กชายที่เพื่อนเรียก" in texts[0]
    assert "NAMES HEARD NEARBY (within 60 s of these slots): 0:01 น้อย: «น้อย มานี่เร็ว»" in texts[0]
    assert any("not heard in the dialogue" in x for x in texts if x.startswith("Rewrite"))
    second = next(x for x in texts if "SLOT s0016" in x)
    assert "never use: จิ๋ม" in second


def test_default_naming_is_pilot_run_3s(tmp_path):
    # the user's choice (2026-11-29): run 3's naming, the most accurate in the pilot; looks and names-nearby off
    assert S.names_near_sec == 0.0 and not S.name_looks
    t = parse_transcript({"language": "th", "segments": [{"id": 1, "start": 1.0, "end": 2.0, "text": "น้อย มานี่เร็ว"}]})
    slots = _slots(2)
    fake = FakeLLM([_answer_all])
    write(slots, _grids(tmp_path, slots), t, S, LLMClient(CFG, fake.client(), sleep=lambda x: None),
          known_names=["น้อย — เด็กชายที่เพื่อนเรียก"])
    text = FakeLLM.user_text(fake.requests[0])
    assert "KNOWN NAMES" in text and "NAMES HEARD NEARBY" not in text
    p = system_prompt(S)
    assert "Give a known name to someone only when the dialogue or the screen makes clear who it is" in p
    assert "looks:" not in p and "WRONG NAME" not in p
