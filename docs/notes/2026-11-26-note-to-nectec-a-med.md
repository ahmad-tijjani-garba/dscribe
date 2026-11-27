# Note to NECTEC-A-MED: AD service test results and what the transcript needs

**From:** CODIA-Lab-KMUTT  **Date:** 26 November 2026, updated 27 November 2026  **About:** DScribe AD generation service

## 1. Where we are
- The AD generation service is built. It takes your video link and transcript (ASR JSON) and returns timed
  narration in the same JSON style. Every Thai line is already measured with VachanaTTS, so your TTS only reads it.
- It follows the NBTC (กสทช.) AD standard: rules in the prompt, plus automatic checks for banned words, filmmaking
  terms and other style points.
- We first tested it on our GPU cluster with Qwen3.8-27B. That test used 10 film clips (18.7 minutes) that have
  professional audio description to compare against.
- **It is now deployed on Replicate** (CPU only, no VAD, ASR or LLM inside) and calls the model through OpenRouter
  with your key.
- **The default model has changed to Qwen3.5-397B-A17B** (section 2).

## 2. Model change: Qwen3.5-397B-A17B
We ran the deployed service 19 times on a public test video: the Sintel trailer, 52 s, from the Blender Foundation,
free to use. We tried every model the service offers, plus three others, and read every Thai line.

- **Qwen3.8-27B, our first choice, misspelt common Thai words in every one of five runs.** For example, it wrote
  เปลี่น for เปลี่ยน and หน่าจอ for หน้าจอ. Fixes in our code removed some of these mistakes, but not all of them.
- **Qwen3.5-397B-A17B was the only model that both spelt Thai correctly and described all the on-screen text.** That
  text was the "Blender Foundation presents" card (correctly translated as มูลนิธิเบลนเดอร์นำเสนอ), the title and the
  credits. It also described the whole trailer in order and invented no names.
- **It is still a Qwen model, as your DScribe design asks.** Its weights are public, and seven providers serve it on
  OpenRouter, so one provider's outage does not stop the service.
- **Cost and speed:** about 1.4 US cents per minute of video, so the $30 key covers roughly 35 hours of video. All
  19 test runs together used about $0.15. A run takes about as long as the video itself: 50 s for the 52 s trailer.
- **Backup: Qwen3.7-Plus.** It wrote the cleanest Thai at a third of the cost, but it described none of the
  on-screen text. It is also served by Alibaba only.
- **The model can be chosen per request** from a list on the Replicate form, or by entering any other OpenRouter
  model name. A `thinking` setting lets models that require thinking run, such as Gemini 3.8 Flash. This setting
  costs more.

These results come from one run per model on one video without dialogue. The full results and every output are in
`docs/decisions/0003-default-model-qwen3.5-397b.md` and `docs/decisions/data/`.

## 3. Main finding: the transcript decides whether narration talks over dialogue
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

## 4. What we need from your ASR output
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

## 5. Open questions
1. ~~Is the dialogue Thai, English or mixed?~~ **Answered: Thai** (27 November). The service is built for Thai
   transcripts; question 6 asks for a Thai sample so we can test it.
2. Narration in Thai only, or Thai + English?
3. Will your TTS use VachanaTTS (PyThaiTTS) with the voice and speed we send? If not, which engine and voice?
4. What is the longest video length? (Replicate runs have time limits.)
5. Should the OpenRouter key come with every request, or be set once on the Replicate model?
6. Can you send one or two sample videos with Thai dialogue, with their ASR JSON, that may be sent to an outside
   model provider? Our tests so far used a public video without dialogue. We only use providers that do not keep
   data.
7. Is processing at about the length of the video acceptable? If you need it faster, Qwen3.7-Plus takes about
   three quarters of the time at a third of the cost, but it leaves out on-screen text.

## 6. Next steps on our side
- More runs with Qwen3.5-397B-A17B, to confirm it stays consistent.
- A run on your sample video with Thai dialogue, to check that narration stays in the pauses.
- Have native Thai speakers review a set of Thai lines against the NBTC checklist.

CODIA-Lab-KMUTT
