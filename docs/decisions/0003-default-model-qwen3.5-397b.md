# Decision 0003: Qwen3.5-397B-A17B becomes the default model

| | |
|---|---|
| **Status** | Decided by CODIA-Lab-KMUTT, 2026-11-27 |
| **Replaces** | The default of [Decision 0001](0001-ad-model-qwen3.8-27b.md) (Qwen3.8-27B). Qwen3.8-27B stays in the model dropdown. |
| **Model** | `qwen/qwen3.5-397b-a17b` on OpenRouter (`Qwen/Qwen3.5-397B-A17B`, open weights; 397B parameters, 17B active) |
| **Backup** | `qwen/qwen3.7-plus` (closed, served by Alibaba only) |
| **Evidence** | 19 real runs of the deployed Replicate service on one test video, 2026-11-26/27: [`data/sintel_runs_2026-11-26.csv`](data/sintel_runs_2026-11-26.csv) (summary) and [`data/sintel_runs_2026-11-26/`](data/sintel_runs_2026-11-26/) (every output) |

## Why the default changed
Decision 0001 chose Qwen3.8-27B from published benchmarks, speed and price, before any Thai AD had been written with
it. On the deployed service it **misspelt common Thai words in every one of five runs**: เปลี่น (เปลี่ยน, "change"),
หน่าจอ (หน้าจอ, "screen"), สีกดำ (สีดำ, "black"), and misordered or doubled marks (ท่ี, นั่่ง).

Code fixes helped but could not remove the problem:
- mark order and doubled marks are now repaired in code;
- a lower temperature (0.4) and no presence penalty made runs consistent.

Misspelt words still came through, and narration read aloud to blind viewers cannot carry spelling mistakes.
So we tested every other model the service can use.

## How the models were tested
- **The service:** the deployed private Replicate model (CPU), with the vision model on OpenRouter through
  NECTEC-A-MED's key. Each run is a real prediction.
  - Runs 01–05: Qwen3.8-27B, one fix later each time.
  - Runs 06–17: the same build (63abf50), model only changing.
  - Runs 18–19: the thinking option (ff62fad), so Gemini could run.
- **The video:** the Sintel trailer (52 s, 1280×720, Blender Foundation, CC BY 3.0).
  - It has no dialogue, so all 13 pauses could carry narration.
  - It has three kinds of on-screen text: the "Blender Foundation presents" card, the "Sintel" title and the credits.
  - The transcript was empty (no speech).
- **The settings:** Thai + English, standard density, voice th_f_1, thinking off unless stated.
- **What we read**, line by line, for each run (CODIA-Lab-KMUTT; no native Thai reviewer yet):
  - **Thai spelling:** misspelt or malformed words.
  - **On-screen text:** NBTC lists titles, logos and credits among what must be described (6.1). NBTC 3.9 asks that
    foreign words be translated, with only names spelt in Thai letters.
  - **Accuracy:** for example, whether the dragon is called a dragon.
  - **NBTC style:**
    - no invented names: the film never names her in the trailer;
    - เธอ after the first mention (2, 3.7);
    - no interpretation (6.3);
    - one point per line (1(3)).
  - **Time and cost,** from the run's own log and `meta`.

## Results (one run per model; Qwen3.8-27B five)
| Model | Ran | Misspelt Thai | On-screen text read | Main issue | Total s | Cost $ |
|---|---|---|---|---|---|---|
| **qwen3.5-397b-a17b** | yes | **0** | **Blender card (translated), title, credits** | one line packs three things into 6.2 s | 50.5 | 0.0118 |
| qwen3.7-plus | yes | 0 | none | no on-screen text | 39.5 | 0.0044 |
| qwen3.8-27b (5 runs) | yes | **1–6 per run** | Blender card, title, credits (from run 03) | misspellings; Foundation as "database"; a scorpion | ~20 | ~0.004 |
| qwen3-vl-235b-a22b-instruct | yes | 0 | title, credits | ผู้หญิงผมแดง starts 7 of 10 lines; slow | 97.1 | 0.0068 |
| gemini-3.8-flash (thinking on) | yes | 0 | Blender card (Foundation not translated), title, logo | most expensive; not Qwen | 59.9 | 0.0339 |
| gemini-3.8-flash (thinking low) | yes | 0 | title | interprets (memory, snatched, mirage) | 29.4 | 0.0189 |
| deepseek-v4.1-flash-1017 | yes | 0 | title, probably on the wrong card | not Qwen; best at using เธอ | 27.5 | 0.0019 |
| qwen3.8-flash | yes | 0 | Blender card | the dragon called a giant bird; no title | 37.2 | 0.0020 |
| nemotron-3.5-super-vl | yes | 0 | title | very brief; says "ฉากใหม่" aloud; not Qwen | 16.5 | 0.0019 |
| gemma-4-31b-it | yes | 0 | none | names her before anything does; not Qwen | 21.9 | 0.0056 |
| qwen3.6-35b-a3b | yes | 0 | none | names her too early; thin | 43.8 | 0.0022 |
| qwen3-vl-30b-a3b-instruct | yes | 0 | none | never says dragon; repetitive | 52.0 | 0.0021 |
| qwen3.6-27b | yes | 0 | none | only 6 of 13 lines read | 20.8 | 0.0092 |
| qwen3.5-122b-a10b | **no** | — | — | HTTP 400 from its provider | — | 0 |
| gemini-3.8-flash (thinking off) | **no** | — | — | "Reasoning is mandatory" | — | 0 |

Time and cost are for the 52 s trailer. The voice step took 399 s in run 01 only, before a thread fix; every later run
measured lines in 5–11 s.

## Why Qwen3.5-397B-A17B
1. **It was the only model that both spelt Thai correctly and read all three kinds of on-screen text.** It also gave
   the one correct translation of "Blender Foundation" (มูลนิธิเบลนเดอร์). Qwen3.8-27B also read the text, but
   misspelt it.
2. **It covered the whole trailer in order:** the snowy peak, the masked climber, the title card, the woman, the
   alley, the ruined city with dragons, the dragon swooping down, the desert, the logo and the credits. It used no
   invented names.
3. **It is a Qwen model, as NECTEC-A-MED's DScribe design asks** (Decision 0001), and its weights are public.
   Seven providers serve it on OpenRouter, so one provider's outage or refusal does not stop the service.
4. **The cost is affordable:** about 1.4 US cents per video-minute. The $30 key covers roughly 35 hours of video.

## Costs of this choice
- **Slower:** about real time (50 s for a 52 s video), against about 20 s for Qwen3.8-27B.
- **About 3 times the cost of Qwen3.8-27B** per minute.
- **Style points remain:** one overloaded line, and "เสนอ" where "นำเสนอ" is usual.

## Backup: Qwen3.7-Plus
- Every line passed all checks at the first attempt, the Thai is the least repetitive, and it costs a third as much.
- It read none of the on-screen text.
- It is closed and served by Alibaba only, so there is no other provider to fall back to.
- Choose it in the dropdown when cost or speed matters more than on-screen text.

## Limits of this evidence
- **One run per model,** on **one 52 s video with no dialogue.** Runs of the same model vary: Qwen3.8-27B's five
  runs ranged from 1 to 6 misspellings.
- **The Thai was read by us, not by a native Thai reviewer.**
- **Not yet tested with dialogue,** where narration has to fit between speech.

## To confirm
1. Two or three more Qwen3.5-397B runs on Sintel, to see whether it stays consistent.
2. One clip with Thai dialogue.
3. A native Thai reviewer, reading a set of lines against the NBTC checklist.
