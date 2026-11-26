# NBTC (กสทช.) audio-description standard: how the service applies it

Source: "มาตรฐานการให้บริการเสียงบรรยายภาพ" (Standards for Audio Description Services), Thai original
[`nbtc_ad_standard_TH.md`](nbtc_ad_standard_TH.md) and English translation [`nbtc_ad_standard_EN.md`](nbtc_ad_standard_EN.md),
received 2026-11-26.

**Enforcement levels:**
- **Code (hard):** guaranteed by code whatever the model writes. A line that breaks it is never read.
- **Code (style):** checked in code. A flagged Thai line is sent back to the model with the reason (up to 3 times). If
  it is still flagged, it is kept and counted in `meta.nbtc_flags`, so nothing important is lost over wording.
- **Prompt:** an instruction to the model (`writer.py`, `NBTC_RULES`).
- **Not applied:** outside what this service controls, with the reason.

## 1. General principles

| Clause | What it says | How it is applied |
|---|---|---|
| 1(1) | Describe in pauses; do not cover dialogue, narration, or meaningful music and sound effects | **Code (hard):** slots exist only in speech pauses (0.25 s margin); scheduler and fit check keep every line inside its pause. **Not applied:** music and sound effects, because the transcript only marks speech. If DScribe can send sound-event times, they can be treated like speech. |
| 1(2) | Choose what matters most; a change of place is described first | **Prompt:** priority order (below). **Code:** slots where a new scene starts are marked `new scene` for the model, with "describe the new place first". |
| 1(3) | Balance understanding and enjoyment; do not overload short pauses | **Code:** density cap (lines per 60 s), breath after each line, short wording offered for every line, speed-up limited to 1.15×. **Prompt:** importance levels; leave a slot empty when nothing new matters. |
| 1(4) | Blend with the original's tone | **Prompt.** |
| 1(5) | Decode the original faithfully; do not depart from it | **Prompt:** describe only what is shown; never invent. |
| 6.1 | Necessary: story items, place / space / direction, time changes, characters (who speaks, new important characters), actions and expressions, on-screen text (logos, titles, credits, phone numbers) | **Prompt:** priority list, mapped to importance 3 and 2. |
| 6.2 | Less necessary: exact sizes (round them), complex colours, difficult words, familiar sounds, cultural background / skin colour / race / religion unless it matters | **Prompt.** **Code (style):** decimals with units of measure; mixed colours (สี…อม…, ขี้ม้า). |
| 6.3 | Never: spoilers, motives / judgement, filmmaking terms (pan, zoom, fade, angle) | **Prompt.** **Code (style):** filmmaking terms (มุมกล้อง, ซูม, แพน, เฟด, โคลสอัพ, ภาพตัด …). **Code (hard):** a line cannot start before the shot it describes (slots are split at cuts and never look ahead). |
| Genre note | What matters depends on the programme type (cooking: food and technique; fashion: clothing) | **Prompt.** |

## 2. What to describe

| Clause | How it is applied |
|---|---|
| Titles and credits | **Prompt:** Thai text and numbers read exactly; for credits, only the main information (title, who presents), never the whole card. |
| Characters: body type, complexion, hair, name, expressions; new important characters | **Prompt**, with 2 "physical characteristics": never mocking or demeaning. |
| Clothing | **Prompt.** |
| Positions and movement | **Prompt.** |
| Scenes and places | **Prompt** + the `new scene` mark. |
| Colours: common names, light/dark allowed, no complex shades | **Prompt** + **Code (style)**. |
| Directions: left / right / front / back; not compass; clock-face only after left/right | **Prompt** + **Code (style):** compass directions (ทิศเหนือ / ใต้ / ตะวันออก / ตะวันตก). |
| Time of day, flashbacks ("ย้อนอดีต …") | **Prompt.** |
| Sizes: whole numbers | **Prompt** + **Code (style)**. |

## 3. Language

| Clause | How it is applied |
|---|---|
| 3.1 Semi-formal spoken Thai, no slang; simple, concise; grammatical sentences, phrases only when time is very short | **Prompt.** The short wording is the "phrase" form for short pauses. |
| 3.1 Correct Thai pronunciation and tones | **Not applied** to the text (a voice matter). The voice (VachanaTTS) is DScribe's choice as well as ours. |
| 3.2 Specific verbs (เดินกร่าง, สาวเท้า, นั่งเหม่อ, น้ำตาเอ่อ …) | **Prompt**, with the standard's examples. |
| 3.3 Present tense; no "กำลัง" | **Prompt** + **Code (style):** "กำลัง". |
| 3.4 Nouns first, then เขา / เธอ / มัน; "เรา" only when the presenter addresses the viewer | **Prompt.** |
| 3.5 Adjectives and adverbs that clarify, not wordy | **Prompt.** |
| 3.6 Short sentences; conjunctions (ขณะที่) only as needed | **Prompt.** |
| 3.7 Unknown characters by appearance; once named, "Name, appearance" once, then the name only; one name throughout | **Prompt** + the character list carried between batches. |
| 3.8 Common vocabulary, consistent level | **Prompt.** |
| 3.9 Foreign text: Thai translation if there is one, otherwise Thai transliteration | **Prompt:** ordinary words are translated ("presents" → นำเสนอ); only names, brands and titles are written in Thai letters. The standard's written form "นวร์ก (Newark)" is for scripts; our lines are spoken by TTS and must pass the Thai-script check, so only the Thai form is used. **Code (style):** ordinary English words spelt out in Thai letters as separate words (เดอะ, วิธ, เพรสเซนต์, ครีเอท …) are sent back once more (added 2026-11-26 after the first Replicate runs spelt out "presents" and "created with"). |
| 3.10 Never "เห็น", "ภาพ", "ปรากฏ" (say "หน้าจอ"); no filmmaking terms; no metaphors, similes, slang, dialect | **Code (style):** เห็น, ภาพ, ปรากฏ. "คำบรรยายใต้ภาพ" (the standard's own phrase for subtitles) is allowed. **Prompt** for the rest. |
| Subtitles of foreign speech ("ขึ้นคำบรรยายใต้ภาพว่า…", "ข้อความ…") | **Prompt.** |
| Polite particles (ครับ / ค่ะ) | **Code (style):** not in AD (from avdesc v0.5). |
| Thai script only | **Code (hard):** other scripts make the TTS fail or mispronounce. |

## 4–5. Narration voice

| Clause | How it is applied |
|---|---|
| 4.1 AD voice of a different gender (or clearly different tone) from the programme's main voice | **Not automatic.** The `voice` input (th_f_1, th_f_2, th_m_1, th_m_2) lets the caller choose. The transcript's speaker labels carry no gender, so the service cannot choose by itself. **Recommendation to DScribe:** pick the voice per programme by this rule, and use the same voice in their TTS so our timing holds. |
| 4.2 Natural voice, not acted | The voice is a fixed TTS voice. |
| 5 Two narrators, gender by genre, emphasis, pace matching the programme, tone matching sad content, distinct delivery for subtitles | **Not applied** (voice production, DScribe's TTS). Pace: our speed is 1.0× except when a line needs up to 1.15× to fit. |
