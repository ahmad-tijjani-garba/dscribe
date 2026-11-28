# DScribe AD generation service: system design

| | |
|---|---|
| **Status** | Design 2026-11-26; pipeline built (M1–M3) with the NBTC rules; Replicate packaging (M4) written (docs/REPLICATE.md). |
| **Authors** | CODIA-Lab-KMUTT |
| **Funder** | NECTEC-A-MED: the Assistive Technology and Medical Devices Research Group (A-MED) of the National Electronics and Computer Technology Center (NECTEC), National Science and Technology Development Agency (NSTDA), Thailand |
| **Decisions** | [0001 first model choice](decisions/0001-ad-model-qwen3.8-27b.md), [0002 final decisions](decisions/0002-ad-service-final-decisions.md), [0003 default model: Qwen3.5-397B-A17B](decisions/0003-default-model-qwen3.5-397b.md) |
| **Data formats** | [contracts/](contracts/README.md) |

## 1. What it does

The service takes a video and its transcript and returns timed audio description (AD) in Thai (output `dscribe.ad/v2`,
times in milliseconds, since 2026-11-27).
The timing is final: every Thai line has already been measured with the same voice the downstream TTS uses, so it fits
its pause.

It is one worker in NECTEC-A-MED's DScribe system:

```
 DScribe (NECTEC-A-MED)                    this service                                  DScribe (NECTEC-A-MED)
┌─────────────────┐  video URL (720p) ┌──────────────────────────────────────────┐  AD JSON  ┌──────────────┐
│ VAD + ASR       │ ────────────────► │ shots → pauses → frames → Qwen3.5-397B   │ ────────► │ TTS (reads   │
│ (transcript)    │  asr URL (JSON)   │ (OpenRouter) → Thai check → measure with │           │ text + speed │
└─────────────────┘ ────────────────► │ VachanaTTS → WWH schedule → fit → JSON   │           │ as given)    │
                                      └──────────────────────────────────────────┘           └──────────────┘
```

**Not part of this service:**
- VAD, ASR and the final TTS audio (NECTEC-A-MED runs these);
- model hosting (OpenRouter);
- rendering a described video.

## 2. Interfaces

### 2.1 Replicate (first delivery)
- One prediction per video.
- CPU only, built from this private GitHub repo.

| Input | Type | Default | Meaning |
|---|---|---|---|
| `video_url` | string | required | Signed S3 link to the MP4 (720p H.264; 480p minimum) |
| `asr_url` | string | required | Signed link to the transcript, `dscribe.asr/v1` |
| `languages` | string | `th` | Narration language: Thai (`en` possible, timing estimated) |
| `density` | string | `standard` | `sparse` / `standard` / `dense` |
| `voice` | string | `th_f_1` | VachanaTTS voice used to measure timing (`th_f_1`, `th_f_2`, `th_m_1`, `th_m_2`) |
| `openrouter_api_key` | Secret | required | Never logged, never stored |

**Output:** one JSON file, `dscribe.ad/v2` (see [contracts/ad_output.example.json](contracts/ad_output.example.json)).

### 2.2 Same core, other entry points (later)
- `dscribe-ad run --video … --asr … -o ad.json`: CLI for tests and batch runs.
- `POST /v1/describe` (FastAPI) with the same inputs, returning the same JSON. This is for the supervisor's
  docker-compose / microservice setup. It is a thin wrapper around the same core.

## 3. Pipeline

Each stage is a pure function from the previous stage's data, so stages can be tested and cached separately. The
cache key is the content hash of the inputs plus the prompt/model/settings that affect the result.

| # | Stage | Input → output | How |
|---|---|---|---|
| 1 | **Fetch** | URLs → local video + transcript | HTTP download with retries; size limit; transcript validated against `dscribe.asr/v1` (pydantic). A wrong format fails early with a clear message. |
| 2 | **Probe** | video → duration, fps, size | OpenCV. Transcript `duration` is checked against the video. |
| 3 | **Shots / scenes** | video → `shots[]`, `scenes[]` | PySceneDetect ContentDetector, threshold 27, for shots. Scenes come from a second, coarser pass; the threshold is still to be tuned. |
| 4 | **Pauses** | transcript → `gaps[]` → `slots[]` | Gaps between speech segments (word times if given). Margin 0.25 s each side. Pauses shorter than the minimum go to `skipped_gaps`. Long pauses are split at shot cuts, so each slot shows one shot. |
| 5 | **Frames** | slots → one frame grid per slot | 3 frames per slot, tiled into one JPEG (reuse of the avdesc frame code). |
| 6a | **Names** | transcript (+ `names`) → known names | One text-only call reads the whole transcript and lists the character names spoken in it; a name is kept only if it occurs in the transcript. Given names come first. While writing, a Thai name that is not known and not in the transcript is rejected and its lines rewritten (`cast.py`). |
| 6b | **Looks** (off by default) | known names + video → how each looks | For each known name, frames at the moments it is spoken (one grid per name); the vision model says who in them has that name and their look. Off since 2026-11-29: the frames mostly show the speaker, so looks went to the wrong people (`looks.py`, `name_looks`). |
| 6 | **Write** | grids + context → candidate lines | Qwen3.5-397B-A17B through OpenRouter (decision 0003; any model in the dropdown can be chosen), about 15 slots per call. For each slot it returns JSON: full and short Thai wording, matching English, and importance 1–3. Context: the known names, dialogue around each pause, previous lines, a `new scene` mark, the NBTC rules in the prompt. Thinking off. Up to 3 calls at once (`write_parallel`), Parasail preferred on OpenRouter. |
| 7 | **Thai check** | Thai lines → checked lines | Thai script only (plus digits and punctuation). If a line fails, only that line is asked again, up to 3 times. After that it is dropped and counted in `meta.thai_check`. |
| 8 | **Measure** | Thai variants → seconds | VachanaTTS synthesises each variant at speed 1.0. The length is read from the audio, the audio itself is discarded, and lengths are cached. |
| 9 | **Schedule** | lines + lengths + gaps → placed lines | WWH exact scheduler with **measured** lengths as variants (full, short, and each at 1.15× speed). It maximises importance × seconds subject to: inside one pause, close to the event, in order, no repeated wording, plus the density limit. |
| 10 | **Fit check** | placed lines → final lines | Synthesise each chosen line at its chosen speed and confirm it ends by `end`. A line that still overruns is shortened (one LLM call) or dropped. |
| 11 | **Output** | → `dscribe.ad/v2` JSON (start / end in milliseconds) | Segments, `tts` block (voice and settings), `skipped_gaps`, shots, scenes, `meta` (model, rules version, counts, time, cost). Validated before return. |

**One step or two?**
- Stage 6 is "one step": the model looks at the frames and writes directly.
- A two-step variant (describe the image first, then write) stays possible behind a setting.
- The choice waits for the one-model comparison on validation clips.

## 4. Rules

There are two layers:
1. Instructions in the prompt, so the model writes in the right style.
2. Code checks, so the result is guaranteed regardless of what the model writes.

| Rule | Prompt | Code |
|---|---|---|
| Never over dialogue | | Slots exist only inside pauses; the scheduler keeps every line inside one pause |
| Fits the pause | short variant offered | Measured lengths; fit check at stage 10 |
| Importance | importance 1–3 per line | Scheduler maximises importance × seconds |
| Spacing / density | | Minimum distance between lines; lines per minute per `density` |
| No repeats | | Two lines in a row may not have the same wording; a line that mostly repeats one read up to 60 s before is dropped (`repeat_similarity`, `repeat_window_sec`) |
| Present tense, objective, no interpretation | ✓ | |
| Name characters only when known | ✓ | |
| Read on-screen text exactly | ✓ | |
| NBTC (กสทช.) AD standard (received 2026-11-26) | ✓ 10 rule groups (`rules.NBTC_RULES`) | ✓ banned words (เห็น, ภาพ, ปรากฏ, กำลัง), filmmaking terms, compass directions, mixed colours, decimal sizes, polite particles; `new scene` mark. Clause-by-clause mapping: [nbtc/README.md](nbtc/README.md) |

## 5. Model access

- **One OpenAI-compatible client** (`httpx`). The endpoint and model come from settings, so OpenRouter, a vLLM server
  or Ollama work without code changes.
- **OpenRouter request options:**
  - `response_format` with a JSON schema;
  - `provider: {"data_collection": "deny", "sort": "throughput"}`;
  - `chat_template_kwargs: {"enable_thinking": false}`;
  - sampling tuned for Thai: temperature 0.4, top_p 0.8, top_k 20, presence_penalty 0. The model card's 0.7 and
    1.5 gave misspelt Thai and run-to-run drift on Replicate (2026-11-26).
- **Reliability:**
  - timeout per call;
  - up to 3 retries with back-off on 429/5xx;
  - OpenRouter fails over between providers by itself;
  - a bad JSON reply is retried once with a repair instruction.
- **Cost tracking:** tokens and cost from each response's `usage` are summed into `meta.llm_cost_usd`.

| Setting (env) | Default | |
|---|---|---|
| `AD_LLM_ENDPOINT` | `https://openrouter.ai/api/v1` | Any OpenAI-compatible endpoint |
| `AD_LLM_API_KEY` | — | Replicate passes the secret input here |
| `AD_VLM_MODEL` | `qwen/qwen3.5-397b-a17b` | Writes the lines (decision 0003) |
| `AD_TEXT_MODEL` | (same as VLM) | Shortening and Thai retries |
| `AD_SLOTS_PER_CALL` | 15 | Slots per model call |
| `AD_MAX_SPEED` | 1.15 | Largest speed-up |
| `AD_MIN_PAUSE` | 1.2 s | Shorter pauses are skipped |
| `AD_MARGIN` | 0.25 s | Kept clear on each side of speech |

## 6. Repository layout

```
dscribe/
├── cog.yaml                  Replicate build (CPU, Python 3.11)
├── predict.py                Replicate entry point → dscribe_ad.service.run()
├── pyproject.toml
├── src/dscribe_ad/
│   ├── service.py            run(video, asr, options) → ADResult: stages 1–11 in order
│   ├── contracts.py          pydantic models for dscribe.asr/v1 and dscribe.ad/v2
│   ├── fetch.py              signed-URL download, retries, limits
│   ├── media.py              probe, frames, grids            (from avdesc media.py)
│   ├── shots.py              PySceneDetect shots + scenes    (from avdesc scenes.py)
│   ├── pauses.py             gaps from the transcript, slots (from avdesc gaps.py, planner.py)
│   ├── llm.py                OpenAI-compatible client, JSON schema, retries, cost
│   ├── cast.py               names spoken in the dialogue, check against made-up names
│   ├── looks.py              how each named character looks, from the frames when the name is spoken
│   ├── writer.py             prompts, batching, candidate lines (from avdesc describe/base.py)
│   ├── thai.py               Thai script check, retries; VachanaTTS length measurement (from avdesc v0.5 thai.py)
│   ├── wwh_schedule.py       exact scheduler                 (from avdesc wwh_schedule.py; faster, same result)
│   ├── rules.py              density, spacing, NBTC checks
│   └── cli.py                dscribe-ad run …
├── tests/                    no network: contracts, pauses, Thai check, scheduler, service with a fake LLM and fake TTS
└── docs/                     this design, decisions, contracts
```

**Reused from avdesc** (the author's own code), copied and trimmed rather than imported, so the container carries
no Whisper, Demucs, PyTorch or web app:

| avdesc | dscribe_ad | Change |
|---|---|---|
| `media.py` | `media.py` | Keep as is |
| `scenes.py` | `shots.py` | Add the scenes pass |
| `gaps.py`, `planner.py` | `pauses.py` | Gaps from the transcript, not from VAD |
| `describe/base.py`, `ollama_backend.py` | `writer.py`, `llm.py` | OpenAI-compatible client; full + short Thai + English per slot |
| `wwh_schedule.py` | `wwh_schedule.py` | Unchanged; lengths come in measured |
| `selector.py` | `rules.py` | Density and spacing rules only |
| v0.5 `thai.py` | `thai.py` | Keep the script check and VachanaTTS; drop the translation step (the model writes Thai directly) |

## 7. Replicate packaging

- **`cog.yaml`:** `gpu: false`, Python 3.11.
- **Packages:** opencv-python-headless, scenedetect, numpy, pillow, httpx, pydantic, pythainlp, pythaitts,
  vachanatts, onnxruntime.
- **The chosen voice file** (`th_f_1.onnx`, 63.5 MB, MIT) is downloaded at **build** time, so predictions never
  wait for a download. The other three voices download on first use.
- **Expected image size:** about 1 GB, compared with several GB for the GPU versions.
- **Secrets:** the OpenRouter key is a `Secret` input. It goes only into the request header and is never printed.
- **Build:** Replicate's GitHub integration (or a GitHub Action running `cog push`) from this private repo.

## 8. Limits and failure handling

| Case | Behaviour |
|---|---|
| Signed URL expired or unreachable | Fail fast with the HTTP status |
| Transcript not `dscribe.asr/v1` | Fail fast, naming the field that is wrong |
| Video longer than the limit (to agree with NECTEC-A-MED) | Refuse with a clear message (long films need a job queue, which is phase 2) |
| OpenRouter error after retries | That batch of slots gets no lines; listed in `meta.errors`, and the rest still returns |
| Thai line fails the script check 3 times | Dropped, counted in `meta.thai_check.failed` |
| Line cannot fit even short at 1.15× | Dropped, counted in `meta.tts_fit.dropped` |

## 9. Testing

- **Unit tests (no network, no models):**
  - contract parsing against the example files;
  - pauses and margins;
  - Thai script check;
  - WWH (the tests copied with it);
  - the whole service with a fake LLM and a fake TTS that returns fixed lengths.
- **Integration (CPU):** a real VachanaTTS length measurement and a short clip end to end, with the LLM faked.
- **Live:** a few clips with the real model, only with the owner's OK, because it uses credit.
- **Evaluation:** validation clips with the official scorer; Thai check pass rate; seconds and cost per video-minute.

## 10. Security, privacy, licences

- **The OpenRouter key:** a secret input only. Not in code, image, logs or the repo.
- **OpenRouter data:** only providers that do not collect data (`data_collection: deny`). NECTEC-A-MED agreed to use
  OpenRouter.
- **No test videos or research data in this repo.** Examples are invented. Benchmark clips are research-only and
  stay out.
- **Licences:**
  - Qwen3.8-27B: Apache-2.0. Qwen3.5-397B-A17B (default since decision 0003): open weights; licence to confirm on its model card before production.
  - VachanaTTS voice files: MIT.
  - The `vachanatts` code package declares no licence and is based on Piper (GPL): to check before production.

## 11. Milestones

1. **M1 Skeleton:** contracts, fetch, pauses, shots, frames, plus unit tests and a fake LLM.
2. **M2 Writing:** LLM client, writer prompts, Thai check.
3. **M3 Timing:** VachanaTTS measurement, WWH with measured lengths, fit check, output.
4. **M4 Replicate:** cog packaging, GitHub-connected build, a test with the example files.
5. **M5 Evaluation and demo:** validation run (with OK), demo viewer page.
6. **Phase 2:** FastAPI service for docker-compose; long-video job queue; music and sound-effect times from DScribe (NBTC 1(1)).

## 12. Open questions

| Question | Who |
|---|---|
| ~~Is the dialogue Thai, English or mixed?~~ **Answered 2026-11-27: Thai** (their VAD/ASR is Thai) | NECTEC-A-MED |
| ~~Narration in Thai only, or Thai + English?~~ **Answered 2026-11-27:** Thai only | NECTEC-A-MED |
| Will their TTS use VachanaTTS with our voice and speed? Otherwise which engine, or should we send audio? | NECTEC-A-MED |
| Longest video length? | NECTEC-A-MED |
| Is the key sent with every request, or set once on the model? | NECTEC-A-MED |
| One step or two (stage 6) | One-model comparison |
