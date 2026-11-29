# DScribe in a container (Linux, Docker)

Authors: CODIA-Lab-KMUTT. Funder: NECTEC-A-MED.

The same service as on Replicate, packed as one Linux container with an HTTP API, so it plugs in between your own
parts:

```
video ──► your VAD + ASR ──► transcript (dscribe.asr/v1) ──┐
video ─────────────────────────────────────────────────────┴─► DScribe container ──► ad.json (dscribe.ad/v2)
                                                                                       │
                                                                  your TTS / mixing ◄──┘  Thai lines + start/end (ms)
```

CPU only; no model weights inside. The vision-language model is called through OpenRouter (your key). The four
VachanaTTS Thai voices are inside the image; every line is measured with the voice you choose, so your TTS can read
it as given. Formats: [contracts/README.md](contracts/README.md).

## Build and run
To install from the image file you were sent, or from the source package, see [INSTALL.md](INSTALL.md).

```
docker build -t dscribe .                       # about 1.5 GB; needs internet once (packages, voices)
docker run -d --name dscribe -p 8000:8000 \
  -e OPENROUTER_API_KEY=... \
  -v /path/to/media:/data:ro \
  dscribe
curl http://localhost:8000/health
```
Or with the example [docker-compose.yml](../docker-compose.yml): `OPENROUTER_API_KEY=... docker compose up -d`
(media in `./media`).

Resources: 4 CPUs and 4 GB memory are enough; a 30-minute episode takes about 7 minutes (0.2-0.3 of its length)
and costs about 0.2 US$ of model use. Outgoing internet: openrouter.ai, and any links you send.

## API
| Call | What it does |
|---|---|
| `GET /health` | ready, version, rules version, voices found, whether a model key is set |
| `POST /v1/jobs` | starts a job, answers at once `202 {"id", "status"}` |
| `GET /v1/jobs/{id}` | `queued`, `running`, `done` or `failed` (with the error), times |
| `GET /v1/jobs/{id}/result` | the `dscribe.ad/v2` JSON once `done` |
| `POST /v1/describe` | a job that waits and returns the result (for short clips and tests) |

Request body:
```json
{
  "video_url": "ep1.mp4",
  "asr_url": "ep1.asr.json",
  "languages": "th", "density": "standard", "voice": "th_f_1",
  "names": "",
  "dry_run": false
}
```
- `video_url`, `asr_url`: signed https links, or files under the mounted `/data` (`ep1.mp4` = `/data/ep1.mp4`).
  Other paths inside the container are refused.
- Or `asr`: the transcript object itself instead of `asr_url` (convenient when your ASR answers in JSON).
- Optional, as on Replicate: `languages` (th), `density` (sparse / standard / dense), `voice` (th_f_1, th_f_2,
  th_m_1, th_m_2), `model`, `custom_model`, `thinking`, `names` (character names, `"name: look; name: look"`),
  `dry_run` (stages 1-5 only, no model calls: checks the inputs at no cost).

Example:
```
ID=$(curl -s -X POST http://localhost:8000/v1/jobs -H 'Content-Type: application/json' \
       -d '{"video_url": "ep1.mp4", "asr_url": "ep1.asr.json"}' | jq -r .id)
curl -s http://localhost:8000/v1/jobs/$ID                  # repeat until "done"
curl -s http://localhost:8000/v1/jobs/$ID/result > ep1.ad.json
```

## One file without the server
```
docker run --rm -e OPENROUTER_API_KEY=... -v /path/to/media:/data dscribe \
  dscribe-ad run --video /data/ep1.mp4 --asr /data/ep1.asr.json -o /data/ep1-out
```
Options then come from the environment, e.g. `-e AD_VOICE=th_m_1 -e AD_NAMES="..."` (see `src/dscribe_ad/config.py`).

## Settings (environment)
| Name | Default | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | (none) | the model key; a request may send its own in the `X-OpenRouter-Key` header instead |
| `DSCRIBE_API_TOKEN` | (none) | if set, every call except `/health` needs `Authorization: Bearer <token>` |
| `DSCRIBE_DATA_DIR` | `/data` | the only folder local input files may come from |
| `DSCRIBE_WORKERS` | `1` | jobs at a time (each job already uses all its CPUs for the voice) |
| `DSCRIBE_KEEP_JOBS` | `50` | finished jobs kept (in memory: a restart forgets them) |
| `AD_*` | | the service's own settings, e.g. `AD_LLM_PROVIDERS`, `AD_DENSITY` |

## Security
- The key is read from the environment (or the header) and never logged, stored with a job or returned.
- Links are logged without their signatures.
- The container runs as an ordinary user (not root); `/data` can be mounted read-only.
- Without `DSCRIBE_API_TOKEN` anyone who can reach port 8000 can start jobs: keep it on an internal network, or set
  the token.

## Built and tested
The GitHub Action "Docker image" builds the image on a Linux machine, runs the whole test suite inside it, starts it
and checks `/health` and a dry-run job. It can also publish the image to the repository's private container registry.
