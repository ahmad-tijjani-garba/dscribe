# DScribe ↔ AD generation: data formats (draft v1, 2026-11-26)

These are example files for NECTEC-A-MED's integration. The content is invented: a short café scene in Thai. Times are
in **seconds from the start of the video** (decimal numbers). All text is UTF-8.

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

## Output: AD narration (`dscribe.ad/v1`)
It has the same shape as the transcript: a `segments` list with `id`, `start`, `end`, `text`. TTS can read it the same way.

**The timing is final.** Our service runs its own copy of the same Thai voice (VachanaTTS through PyThaiTTS) to
measure every line. Lines are shortened or sped up until the measured audio fits the pause. NECTEC-A-MED's TTS only has
to read each line with the given voice and speed, starting at `start`. No reply or second round is needed.

| Field | Meaning for TTS |
|---|---|
| `start` | Start speaking here |
| `end` | Latest end; dialogue resumes soon after. The measured audio ends at `start + tts_seconds`, which is never later than this. |
| `max_seconds` | `end − start`: the time available |
| `text` | Narration in the main language (`language`, Thai by default). Thai-script check passed. |
| `speed` | Speaking speed to use for this line (1.00 = normal; never above `tts.max_speed`). Already decided. |
| `tts_seconds` | Length of our measured audio at that speed and voice |
| `text_en` | The same narration in English (when `languages` includes `en`). It is a translation only: its timing is not measured, because VachanaTTS is Thai only. |
| `priority` | `high` / `medium` / `low`: the importance the scheduler used |
| `between_asr` | Which transcript segments the narration sits between (`null` = start/end of video) |
| `shot_ids` | Shots the narration describes (from `shots`) |

The `tts` block says which voice and settings the timing was measured with: engine, voice, sample rate,
`noise_w_scale`, `max_speed`. With the same voice and settings, NECTEC-A-MED's TTS produces the same lengths.
`noise_w_scale = 0` makes the lengths repeatable from run to run (confirmed on LANTA). Note that speed-up shortens less than its factor: 1.15 makes a line about 6 % shorter, not 13 %. If NECTEC-A-MED uses a
different voice or engine, lengths can differ. In that case we can also return our own audio file for each line.

Other parts of the output:
- `skipped_gaps`: pauses too short for narration, with the reason.
- `shots` / `scenes`: PySceneDetect results.
- `meta`: the model, the rules version, Thai check counts, fit counts (fitted / shortened / sped up / dropped),
  processing time and LLM cost.

## Request to Replicate
- `video_url`, `asr_url`: signed links.
- `languages`: `th`, `en` or `th,en`; the first one fills `text`.
- `density`: how much narration (`sparse` / `standard` / `dense`).
- `openrouter_api_key`: a secret input. It is never stored in the code, the image or the public repo.

Returns the `dscribe.ad/v1` JSON.

## Questions back to NECTEC-A-MED
1. Is the dialogue Thai, English, or mixed?
2. Narration in Thai only, or Thai + English?
3. Will your TTS use VachanaTTS (PyThaiTTS) with the voice and speed we send? Then our measured timing carries over exactly.
   If not, which engine and voice, so we can measure with the same one, or should we send our audio files?
4. Longest video length? Replicate runs have time limits.
5. Should the OpenRouter key come with every request (as above), or be set once on the Replicate model?
