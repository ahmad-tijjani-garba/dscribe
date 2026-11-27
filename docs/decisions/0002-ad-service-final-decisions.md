# Decision 0002: AD generation service, final decisions before coding

| | |
|---|---|
| **Status** | Agreed by CODIA-Lab-KMUTT, 2026-11-26. Coding not started. |
| **Based on** | NECTEC-A-MED's DScribe architecture and their integration message (2026-11-26), the supervisor's microservices tasks, the one-model test on LANTA, and [Decision 0001](0001-ad-model-qwen3.8-27b.md) (model choice) |
| **Data formats** | [`../contracts/`](../contracts/README.md): example transcript in, AD out, Replicate request |

## Decided

### Scope
1. **We build only the AD generation step.** VAD, ASR, TTS and the model run outside our system, owned by NECTEC-A-MED
   or OpenRouter.
2. **Input:** a signed S3 link to the video (720p H.264 MP4; 480p minimum) and a link to NECTEC-A-MED's transcript
   JSON (`dscribe.asr/v1`), with VAD already applied.
3. **Output:** narration JSON (`dscribe.ad/v1`; **changed 2026-11-27 to `dscribe.ad/v2`** at NECTEC-A-MED's request:
   start / end in milliseconds, no `text_en` or `between_asr`, narration in the transcript's language; see
   [`../contracts/README.md`](../contracts/README.md)) in the same shape as the transcript. Each segment has `start`, `end`,
   `max_seconds`, `text` (Thai), `text_en`, `est_seconds`, `max_speed`, `priority`. The output also includes
   `skipped_gaps`, `shots`, `scenes` and `meta`.

### Model
4. **Qwen3.8-27B through OpenRouter**, using NECTEC-A-MED's key ($30 starting credit). Thinking is turned off. One model writes
   both English and Thai. Reasons are in [Decision 0001](0001-ad-model-qwen3.8-27b.md).
   **Changed 2026-11-27:** the default is now Qwen3.5-397B-A17B ([Decision 0003](0003-default-model-qwen3.5-397b.md)).
5. **The model is a setting**, not hard-coded (endpoint + model name), so another OpenRouter or vLLM model can be used
   later without code changes.
6. **The key is a secret input** on each request. It never goes into the code, the container image or the public repo.
   Only OpenRouter providers that do not keep or train on data are used.

### Pipeline
7. **Pauses** are the gaps between transcript segments, with a safety margin of about 0.25 s at each end. Pauses too short to
   narrate are skipped and listed in `skipped_gaps` with the reason.
8. **Scene detection:** PySceneDetect ContentDetector, threshold 27. Pauses are split at shot cuts. Shots and scenes go
   into the output.
9. **Writing:** the model looks at frame grids from each pause and writes the narration.
10. **Rules after writing, in code:**
    - never over dialogue;
    - must fit the pause;
    - importance / priority;
    - spacing;
    - density;
    - shortening until it fits.

    The NBTC (กสทช.) AD guidelines are added as prompt rules and as code checks where they can be checked.
11. **Thai is the main language** (`text`). Every line must pass a Thai-script-only check, with up to 3 retries, and fit
    its pause. English is provided alongside (`text_en`).
12. **Our own TTS decides the timing; NECTEC-A-MED's TTS only reads it out** (changed 2026-11-26).
    - Our service runs VachanaTTS (through PyThaiTTS) on the CPU to **measure** every Thai line.
    - Lines are shortened, or sped up to at most 1.15×, until the measured audio fits the pause.
    - The measured lengths go into the WWH scheduler (it accepts measured durations in place of word counts), so
      placement is exact.
    - The output gives each line's final `speed` and `tts_seconds`, plus the voice and settings used (`tts` block).
    - NECTEC-A-MED's TTS reads each line with the same voice and speed. No reply or second round is needed.

    **Why:** one pass instead of a back-and-forth between our service and their TTS, and the fit is guaranteed by
    real audio, not an estimate.

    **Details:**
    - VachanaTTS: voice files `VIZINTZOR/VachanaTTS` (MIT, 63.5 MB each, ONNX, CPU only, 22,050 Hz); speed control
      via `speed` (length_scale = 1/speed).
    - We keep one voice (default `th_f_1`) in the container.
    - `noise_w_scale = 0` makes lengths repeatable (confirmed on LANTA, 2026-11-26). Speed 1.15 makes a line only
      about 6 % shorter, so every speed is measured, never computed.

    **To check:**
    - **Licence:** the `vachanatts` code package (PyPI 0.0.7, GitHub VYNCX/VachanaTTS2) declares no licence, and
      its code is based on Piper (GPL). The voice files themselves are MIT.
    - **NECTEC-A-MED's request:** they asked for TTS to be removed from the container. Tell them this small TTS is kept
      only to measure and fit timing; their TTS still produces the final audio.
    - **Same engine:** if NECTEC-A-MED uses a different engine or voice, lengths may differ. Fall back to sending our
      own audio per line.
    - **English:** `text_en` has no measured timing, since VachanaTTS is Thai only.

### Delivery
13. **Replicate:** a new, lean, **CPU-only** model (no models inside), built from the **private** GitHub repo
    `dscribe` through Replicate's GitHub connection. Inputs: `video_url`, `asr_url`,
    `languages`, `density`, `voice`, `openrouter_api_key` (secret). Returns `dscribe.ad/v1` JSON (now `dscribe.ad/v2`).
14. **Where the work happens:**
    - in the `dscribe` repo, as its own package (`dscribe_ad`); code reused from avdesc is copied and trimmed;
    - the avdesc research project is not changed;
    - tests run on the HPC cluster, not the office PC;
    - every version is saved as an isolated bundle (code, results, raw outputs, manifest).

## Still open

| Item | Waiting on |
|---|---|
| ~~One step or two steps~~ | **Decided 2026-11-26: one step.** C had the best wording, was fastest and used about half the output tokens (table below). |
| ~~Dialogue language~~ (**answered 2026-11-27: Thai**); narration languages (Thai only or Thai + English); can TTS speed up and return durations; longest video length; how the key is passed | NECTEC-A-MED (see [`../contracts/README.md`](../contracts/README.md)) |
| ~~NBTC guideline document~~ | **Received 2026-11-26** and applied: prompt rules + code checks, mapped clause by clause in [`../nbtc/README.md`](../nbtc/README.md). |
| WWH scheduler: decided, copy the file only (done in the avdesc fork; goes into `dscribe_ad` unchanged) | Done |
| Evaluation on REFRAMED validation clips: AD quality with the official scorer, Thai pass rate, speed. Uses part of the $30, and research clips' frames go to OpenRouter. | CODIA-Lab-KMUTT's OK |
| Whether the cluster's compute nodes can reach OpenRouter | Checked when coding starts |
| A Thai speaker reviews the example Thai text before it goes to NECTEC-A-MED | CODIA-Lab-KMUTT |

## One-model test so far (10 REFRAMED validation clips, Qwen3-VL-32B on Ollama)

| | A: two models | B: one model, two steps | C: one model, one step |
|---|---|---|---|
| Model loads into the GPU | ~38 (swapping) | 1 | 1 |
| Clips completed | 10/10 | 10/10 | 10/10 (15 pauses per call) |
| Oracle ROUGE-L / CIDEr | 0.059 / 0.053 | 0.082 / 0.065 | **0.142 / 0.102** |
| Free-running timing F1@0.3 / CIDEr | 0.284 / 0.088 | **0.352** / 0.102 | 0.336 / **0.124** |
| Free-running ROUGE-L / gap F1 | 0.084 / **0.699** | 0.088 / 0.693 | **0.130** / 0.653 |
| Seconds per video-minute (oracle / free-running) | 114 / 101 | ~99 / 94 | **81 / 85** |
| Output tokens per video-minute (free-running) | 2,735 | — | **1,776** |

With 10 clips the run-to-run noise is large. Even so, C (one model, one step) had the best wording in both modes,
was the fastest and wrote the fewest output tokens (cheaper on OpenRouter), with timing F1 close to B. Its gap F1
is a little lower. The test used Qwen3-VL-32B, not Qwen3.8-27B, so it supports the design, not the model choice.
These are the fork's own metrics, not the official REFRAMED scorer.
