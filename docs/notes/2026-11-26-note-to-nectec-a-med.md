# Note to NECTEC-A-MED: AD service test results and what the transcript needs

**From:** CODIA-Lab-KMUTT  **Date:** 26 November 2026  **About:** DScribe AD generation service

## 1. Where we are
- The AD generation service is built. It takes your video link and transcript (ASR JSON) and returns timed
  narration in the same JSON style. Every Thai line is already measured with VachanaTTS, so your TTS only reads it.
- It follows the NBTC (กสทช.) AD standard: rules in the prompt, plus automatic checks for banned words, filmmaking
  terms and other style points.
- We tested it on our GPU cluster with Qwen3.8-27B, the same model we will call through OpenRouter. The test used
  10 film clips (18.7 minutes) that have professional audio description to compare against.
- The Replicate package (CPU only, no VAD, ASR or LLM inside) is ready to deploy.

## 2. Main finding: the transcript decides whether narration talks over dialogue
We ran the same clips twice with the same service. The only difference was the transcript.

| Transcript given to the service | Narration over real dialogue | Timing match with professional AD (F1) |
|---|---|---|
| Basic automatic ASR (Whisper small, no vocal separation) | 2.8 s per minute | 0.41 |
| Accurate speech times (from the clips' subtitles) | **0.0 s per minute** | **0.53** |

Both runs had 0 errors, every Thai line passed the script check and every line fitted its pause.

The service only places narration in the pauses it is told about. If the ASR misses speech, the service treats that
time as silence and may narrate over it. In our test this happened where speech was under loud music or sound effects.
In two clips, for example, the basic ASR found 15 s and 25 s of speech where the subtitles show 26 s and 36 s. Each
clip then had about 9 s of narration over dialogue.

## 3. What we need from your ASR output
1. **Find all speech, including speech under music and sound effects.** Separating the vocals before ASR (for
   example with Demucs) helps a lot. A more sensitive VAD setting also helps.
2. **Keep segment times tight**: start and end within about 0.3 s of the actual speech. Do not join two speech parts
   into one segment if there is a pause of more than about 1 s between them. That pause may be the only place for
   narration.
3. **Send word timestamps if you have them** (the `words` field). The service uses them when present.
4. **When unsure, mark audio as speech.** Extra speech only costs us one narration line. Missed speech makes the
   narration talk over a character.
5. **Use the agreed format** (`dscribe.asr/v1`, see `docs/contracts/asr_input.example.json`), with the video's
   `duration`.
6. *Later (phase 2):* times of music and important sound effects would let us follow NBTC clause 1(1) more closely.

On our side, the service adds a 0.25 s safety margin around speech, ignores pauses shorter than 1.2 s, and warns in
the output when a long video has almost no speech in its transcript.

## 4. Open questions
1. Is the dialogue Thai, English or mixed?
2. Narration in Thai only, or Thai + English?
3. Will your TTS use VachanaTTS (PyThaiTTS) with the voice and speed we send? If not, which engine and voice?
4. What is the longest video length? (Replicate runs have time limits.)
5. Should the OpenRouter key come with every request, or be set once on the Replicate model?
6. For the first real OpenRouter run, can you send one or two sample videos with their ASR JSON that may be sent to
   an outside model provider? We will only use providers that do not keep data.

## 5. Next steps on our side
- Deploy on Replicate and run a test without the model (dry run) to check the inputs and outputs.
- Do the first OpenRouter run with your sample video and report the cost per minute.
- Have native Thai speakers review a set of Thai lines against the NBTC checklist.

CODIA-Lab-KMUTT
