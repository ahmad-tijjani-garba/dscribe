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
| `languages` | `th,en` | `th,en`, `th` or `en`; the first fills `text` |
| `density` | `standard` | `sparse` / `standard` / `dense` |
| `voice` | `th_f_1` | VachanaTTS voice used to measure the timing (`th_f_1`, `th_f_2`, `th_m_1`, `th_m_2`). The downstream TTS should use the same voice. NBTC 4.1: prefer the other gender from the programme's main voice. |
| `model` | `qwen/qwen3.8-27b` | Any OpenRouter vision-language model id |
| `dry_run` | `false` | Stages 1–5 only (download, shots, pauses, frame grids). Returns `plan.json`; no model calls, no cost. |

**Output:** a JSON file, `ad.json` (`dscribe.ad/v1`; see [contracts/README.md](contracts/README.md)), or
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
    "languages": "th,en",
})
print(out)                            # link to ad.json
```

## Errors
Clear messages, never containing the key or a link's signature:
- an expired link (HTTP 403);
- a transcript field that does not follow the format;
- a missing key.

If the model fails for some pauses, the result still comes back. Those pauses are listed in `skipped_gaps` with
reason `model_error`, and the cause is in `meta.errors`.
