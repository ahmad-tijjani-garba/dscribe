# DScribe ↔ AD generation: data formats (input v1, output v2; updated 2026-11-27)

These are example files for NECTEC-A-MED's integration. The content is invented: a short café scene in Thai.
- **Input** (`dscribe.asr/v1`): times in **seconds** from the start of the video (decimal numbers).
- **Output** (`dscribe.ad/v2`): every `start` / `end` in **milliseconds** from the start of the video (whole numbers);
  `duration`, `max_seconds` and `tts_seconds` stay in seconds.

All text is UTF-8.

**v2 changes (2026-11-27, at NECTEC-A-MED's request):**
- the narration is in Thai (`languages` = `th`, the default); the transcript's `language` does not change it;
- `start` and `end` are in milliseconds, under the same names;
- `text_en` and `between_asr` are removed;
- the service needs only segment times: word times and speakers are optional, since their Thai ASR does not give
  reliable ones yet.

| File | Direction | What it is |
|---|---|---|
| [`asr_input.example.json`](asr_input.example.json) | DScribe → AD | Transcript after VAD + ASR |
| [`ad_output.example.json`](ad_output.example.json) | AD → DScribe (TTS) | Timed AD narration, same shape as the transcript |
| [`replicate_request.example.json`](replicate_request.example.json) | DScribe → Replicate | One request: video link + transcript link |

## Video (requested)
- MP4, H.264, **1280×720 (720p)**. Keep the original aspect ratio and frame rate, and keep the audio track.
- 480p (854×480) is the minimum. Below that, on-screen text such as signs, titles and phone screens can't be read.
- The signed URL must stay valid for at least **1 hour**, so long videos have time to download.

## Input: transcript (`dscribe.asr/v1`)
| Field | Required | Meaning |
|---|---|---|
| `language` | yes | Dialogue language, ISO code (`th`, `en`) |
| `duration` | recommended | Video length in seconds. If missing, we read it from the video. |
| `segments[]` | yes | One entry per speech segment, in time order, not overlapping |
| `segments[].start` / `end` | yes | When the speech starts and ends (seconds) |
| `segments[].text` | yes | What is said |
| `segments[].id` | recommended | Number of the segment; the output refers to it |
| `segments[].speaker` | optional | Speaker label. Helps the narration avoid confusing who is who. |
| `segments[].words[]` | optional | Per-word times. Gives sharper pause edges. |

Pauses for narration are the gaps **between** segments, so segment times must cover all speech, including short
replies. If VAD missed speech, narration could be placed over it.

## Output: AD narration (`dscribe.ad/v2`)
It has the same shape as the transcript: a `segments` list with `id`, `start`, `end`, `text`. TTS can read it the same way.

**The timing is final.** Our service runs its own copy of the same Thai voice (VachanaTTS through PyThaiTTS) to
measure every line. Lines are shortened or sped up until the measured audio fits the pause. NECTEC-A-MED's TTS only has
to read each line with the given voice and speed, starting at `start`. No reply or second round is needed.

Required fields (what NECTEC-A-MED uses):

| Field | Meaning for TTS |
|---|---|
| `id` | Sequence number |
| `start` | Start speaking here, in **milliseconds** |
| `end` | Latest end, in **milliseconds**; dialogue resumes soon after. The measured audio ends at `start + tts_seconds × 1000`, which is never later than this. |
| `max_seconds` | `(end − start) / 1000`: the time available, in seconds |
| `text` | Narration in Thai. Thai-script and NBTC checks passed. |

Optional fields (sent; NECTEC-A-MED stores them but does not use them yet):

| Field | Meaning |
|---|---|
| `speed` | Speaking speed the timing was measured at (1.00 = normal; never above `tts.max_speed`). If the TTS reads a line slower than this, it may run past `end`. |
| `tts_seconds` | Length of our measured audio at that speed and voice, in seconds |
| `priority` | `high` / `medium` / `low`: the importance the scheduler used |
| `shot_ids` | Shots the narration describes (from `shots`) |

`text_en` and `between_asr` were removed in v2.

The `tts` block says which voice and settings the timing was measured with: engine, voice, sample rate,
`noise_w_scale`, `max_speed`. With the same voice and settings, NECTEC-A-MED's TTS produces the same lengths.
`noise_w_scale = 0` makes the lengths repeatable from run to run (confirmed on LANTA). Note that speed-up shortens less than its factor: 1.15 makes a line about 6 % shorter, not 13 %. If NECTEC-A-MED uses a
different voice or engine, lengths can differ. In that case we can also return our own audio file for each line.

Other parts of the output:
- `skipped_gaps`: pauses too short for narration, with the reason (start / end in milliseconds).
- `shots` / `scenes`: PySceneDetect results (start / end in milliseconds).
- `meta`: the model, the rules version, Thai check counts, fit counts (fitted / shortened / sped up / dropped),
  processing time and LLM cost; `meta.names`: the names known before writing (`known`, given and heard in the
  dialogue) and the made-up names that were rejected, with counts (`rejected`).

## Request to Replicate
- `video_url`, `asr_url`: signed links.
- `languages`: `th` (default). `en` is possible, but English timing is only estimated.
- `density`: how much narration (`sparse` / `standard` / `dense`).
- `openrouter_api_key`: a secret input. It is never stored in the code, the image or the public repo.

Returns the `dscribe.ad/v2` JSON.

## Questions back to NECTEC-A-MED
1. ~~Is the dialogue Thai, English, or mixed?~~ **Answered 2026-11-27: Thai** (their VAD/ASR is Thai, so `language` is
   `th`). The service is built for this; it is not yet tested on a clip with Thai dialogue.
2. ~~Narration in Thai only, or Thai + English?~~ **Answered 2026-11-27:** Thai only.
3. Will your TTS use VachanaTTS (PyThaiTTS) with the voice and speed we send? Then our measured timing carries over exactly.
   If not, which engine and voice, so we can measure with the same one, or should we send our audio files?
4. Longest video length? Replicate runs have time limits.
5. Should the OpenRouter key come with every request (as above), or be set once on the Replicate model?
