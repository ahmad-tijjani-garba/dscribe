# Deploying and calling the service on Replicate

CPU-only image (about 1.5 GB: Python packages and the four VachanaTTS voices; no model weights). The
vision-language model runs on OpenRouter with the caller's key.

## Deploy (once)
1. On replicate.com, create a **private** model (e.g. `<your-username>/dscribe`) with **CPU** hardware.
2. In this GitHub repository: **Settings → Secrets and variables → Actions → New repository secret**:
   - name: `REPLICATE_CLI_AUTH_TOKEN`
   - value: your Cog token from https://replicate.com/auth/token
3. **Actions → Push to Replicate → Run workflow**, then enter the model name. The build checks that the Thai voice
   speaks and that its lengths are repeatable.

The OpenRouter key is **not** a build secret. It is given on each prediction as the secret input `openrouter_api_key`.

## Inputs

| Input | Default | Meaning |
|---|---|---|
| `video_url` | required | Signed link to the MP4 (720p recommended, 480p minimum) |
| `asr_url` | required | Signed link to the transcript, `dscribe.asr/v1` |
| `openrouter_api_key` | — | Secret. Required except for `dry_run` |
| `languages` | `th` | Narration language: Thai. `en` is possible, but English timing is only estimated. |
| `density` | `standard` | `sparse` / `standard` / `dense` |
| `voice` | `th_f_1` | VachanaTTS voice used to measure the timing (`th_f_1`, `th_f_2`, `th_m_1`, `th_m_2`). The downstream TTS should use the same voice. NBTC 4.1: prefer the other gender from the programme's main voice. |
| `model` | `qwen/qwen3.5-397b-a17b` | Dropdown of vision-language models on OpenRouter (see **Models** below) |
| `custom_model` | empty | Any other OpenRouter model id (`provider/model-name`); used instead of the dropdown when set |
| `names` | empty | Optional character names for this programme, used exactly as given: `name: who; name: who` (for example `น้อย: เด็กชายหมวกแดง; มอม: สุนัขสีดำ`). Without it, dscribe uses only names it hears in the dialogue (see "Names" below). |
| `thinking` | `off` | `off` / `low` / `on`: whether the model thinks before answering. `off` is fastest and cheapest. Some models refuse to run with it off (Gemini 3.8 Flash: "Reasoning is mandatory"); use `low` for them. Thinking tokens are billed as output, so runs cost more and take longer (each call may take up to 240 s). |
| `dry_run` | `false` | Stages 1–5 only (download, shots, pauses, frame grids). Returns `plan.json`; no model calls, no cost. |

**Output:** a JSON file, `ad.json` (`dscribe.ad/v2`, times in milliseconds; see [contracts/README.md](contracts/README.md)), or
`plan.json` with `dry_run`.

## First test (no cost)
Run once with `dry_run: true` and the example files. It checks:
- the links work;
- the transcript format is right;
- pauses and shots come out as expected.

Then run with the key.

```python
import replicate                      # pip install replicate; REPLICATE_API_TOKEN in the environment
out = replicate.run("<your-username>/dscribe", input={
    "video_url": "<signed MP4 link>",
    "asr_url": "<signed transcript link>",
    "openrouter_api_key": "<key>",     # better: read it from an environment variable, never write it in code
    "languages": "th",
})
print(out)                            # link to ad.json
```

## Models
Prices and speeds from the OpenRouter snapshot of 2026-11-26 (`docs/decisions/data/`). A 1-minute clip costs
well under one US cent with any of them.

| Model | Notes |
|---|---|
| `qwen/qwen3.5-397b-a17b` | **Default** ([decision 0003](decisions/0003-default-model-qwen3.5-397b.md)): the only model that spelt Thai correctly and read all on-screen text in the Sintel tests. About real time; about 1.4 US cents per video-minute. |
| `qwen/qwen3.7-plus` | Backup: the cleanest Thai and a third of the cost, but read no on-screen text. Closed, served by Alibaba only. |
| `qwen/qwen3.8-27b` | The first default ([decision 0001](decisions/0001-ad-model-qwen3.8-27b.md)). Fast and cheap, but misspelt Thai in every test run. |
| `qwen/qwen3.5-122b-a10b` | Larger Qwen (122B, 10B active). Failed in the tests (HTTP 400 from its provider). |
| `qwen/qwen3-vl-235b-a22b-instruct` | Largest Qwen vision model; correct Thai but repetitive and slow |
| `qwen/qwen3.6-35b-a3b`, `qwen/qwen3.6-27b` | Other open Qwen models |
| `qwen/qwen3.8-flash`, `qwen/qwen3.7-plus` | Closed, served by Alibaba only. The service asks for providers that do not keep data; if none qualifies, the run stops with a clear error. |
| `google/gemma-4-31b-it`, `nvidia/nemotron-3.5-super-vl` | Not Qwen (decision 0001 asked for Qwen); Nemotron is the fastest |

The log and `meta.model` show which model wrote the lines, so runs with different models can be compared.

## Errors
Clear messages, never containing the key or a link's signature:
- an expired link (HTTP 403);
- a transcript field that does not follow the format;
- a missing key.

If the model fails for some pauses, the result still comes back. Those pauses are listed in `skipped_gaps` with
reason `model_error`, and the cause is in `meta.errors`.

## Names
Before writing, one text-only model call reads the whole transcript and lists the character names spoken in it
(about 1 US cent). Only names that really occur in the transcript are kept. Every writing call gets this list.
A Thai name the model uses that is neither in this list, nor in the transcript, nor in `names` is rejected: the
lines with it are rewritten with a description, and later calls are told not to use it. `meta.names` lists the known
and the rejected names. A name shown only on screen and never spoken is also rejected, unless it is given in `names`.

Given names win: they are shown to the cast pass, which leaves out names that are probably mishearings of them, and
the writer is told to prefer them. For a series, the `names` of one episode can be reused for the next (for example
from the previous output's `meta.names.known`). The cast pass's note on each name only says who it is: notes that
tell the plot (who is guilty, what happens later) are dropped, so the narration cannot give the story away.

A wrong name misleads more than no name, so a name is given to a person only with a clue: each writing call gets
the names spoken within 60 s of its pauses, with their times and the words around them (`AD_NAMES_NEAR_SEC`); a
caption naming someone; or a name already tied to that person's look earlier. Otherwise the person is described.

Who is who: for each known name (up to 12), frames are taken at the moments the name is spoken (up to 3, two frames
each, one grid per name) and the vision model says who in them has that name and how they look ("เด็กชายสวมหมวกแก๊ป
สีแดง"), or that it cannot tell. Only sure answers are kept; the writer gets them as "looks:" and gives a name only
to someone who looks like that. About one call per 6 names; `meta.names.looks` lists them (`AD_NAME_LOOKS`,
`AD_LOOKS_MAX_NAMES`).

## Speed
- The model is called for up to 3 batches at once (`AD_WRITE_PARALLEL`); each group of 3 sees the names and the lines
  written before it.
- OpenRouter is asked to try Parasail first, then any other provider (`AD_LLM_PROVIDERS`; empty = OpenRouter's
  fastest). In the Thai drama pilot, one run sent to another provider took twice as long to write.

## Logs and time limits
The prediction's **Logs** tab shows progress:
- the start, with links shown without their signatures;
- the OpenRouter key's credit (used, limit, left), checked before any work;
- the names known before writing (given, and heard in the dialogue), and any names rejected;
- each model call, with its time, provider, tokens and cost;
- the timing step and the total.

The key and link signatures never appear.

Time limits keep a slow provider from holding a run for ever:
- each model call stops after **120 s** (`AD_LLM_TIMEOUT_SEC`), even if the provider keeps the connection open;
- all model calls of one run share **600 s + 60 s per video-minute** (`AD_WRITE_TIME_LIMIT_SEC`,
  `AD_WRITE_TIME_PER_MIN_SEC`).

When the time is up, the remaining pauses are marked `model_error` and the result comes back with what was written.
A rejected key, or one with no credit left, stops the run at once with a clear message.

The Thai voice uses as many threads as the container may really use (its CPU quota), logged as
`voice th_f_1: N threads (CPUs allowed N, machine shows M)`. `AD_TTS_THREADS` overrides it. The timing line in the
log shows how many clips were synthesised and the time per clip.
