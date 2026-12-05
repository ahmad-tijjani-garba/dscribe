# DScribe AD generation service

Timed **Thai audio description (AD)** for blind and low-vision viewers: a video and its dialogue transcript in,
Thai narration placed in the pauses between dialogue out, ready for a text-to-speech (TTS) voice to read.

**Authors:** CODIA-Lab-KMUTT. **Funder:** NECTEC-A-MED (Assistive Technology and Medical Devices Research Group,
NECTEC / NSTDA, Thailand). The narration follows the Thai broadcasting regulator's AD standard (NBTC, กสทช.).

```
video ──► your VAD + ASR ──► transcript (dscribe.asr/v1) ──┐
video ─────────────────────────────────────────────────────┴─► DScribe ──► ad.json (dscribe.ad/v2) ──► your TTS
```

- **In:** a video (MP4, 720p recommended) and its dialogue transcript (`dscribe.asr/v1`, times in seconds).
- **Out:** `dscribe.ad/v2`: Thai narration lines, each with `start` / `end` in milliseconds, the measured speaking
  time with the chosen voice (`tts_seconds`) and the speed to read it at, plus shots, scenes and skipped pauses.
- **Runs as:** a Linux container with an HTTP API ([docs/DOCKER.md](docs/DOCKER.md)), a Replicate model
  ([docs/REPLICATE.md](docs/REPLICATE.md)), or a command-line program. CPU only: the vision-language model is called
  through OpenRouter with your API key.

Contents: [How it works](#how-it-works) · [Results so far](#results-so-far) · [Run it](#run-it) ·
[Build and deploy the container](#build-and-deploy-the-container) · [Settings](#settings) ·
[Development](#development) · [Documents](#documents)

---

## How it works

Every video goes through 11 stages plus a names step. Stages 1-5 prepare the video, 6-7 write the narration with a
vision-language model, 8-11 time it with the real Thai voice, so the TTS can read every line as given and no line
ever covers dialogue.

```
 1 fetch ─► 2 probe ─► 3 shots & scenes ─► 4 pauses & slots ─► 5 frame grids
                                                                    │
           6a names (cast pass) ─────────────────────────────────►  6 write (vision-language model)
                                                                    │
 11 output ◄─ 10 fit check ◄─ 9 schedule (WWH) ◄─ 8 measure lengths ◄─ 7 Thai + NBTC checks
```

| # | Stage | What it does | Main settings (defaults) |
|---|---|---|---|
| 1 | **Fetch** | Downloads the video and the transcript (signed https links, or local files). Links are logged without their signatures; size limits and retries. | `max_video_bytes` 2 GB, 3 retries |
| 2 | **Probe** | Reads the video's length and frame rate; warns if the transcript's length differs, or if it has almost no speech (a transcript that missed dialogue would let narration cover it). | `duration_tolerance_sec` 2 s |
| 3 | **Shots and scenes** | PySceneDetect finds every cut (shots) and, with a coarser threshold, the scene changes. A scene start tells the writer to say the new place first. | `shot_threshold` 27, `scene_threshold` 55, `min_scene_sec` 8 s |
| 4 | **Pauses and slots** | The gaps between dialogue segments, minus a safety margin on each side, are the only places narration may go. Gaps shorter than 1.2 s are skipped (and listed in the output); long gaps are split into slots of at most 8 s. | `margin_sec` 0.25, `min_pause_sec` 1.2, `max_slot_sec` 8, `lookback_sec` 4 |
| 5 | **Frame grids** | For each slot, 3 frames spread over its shots are tiled into one numbered image (512 px), so the model sees what happens just before and during the pause. | `frames_per_slot` 3, `frame_max_side` 512 |
| 6a | **Names (cast pass)** | One text-only model call reads the whole transcript and lists the character names spoken in it, with what the dialogue tells about each one. A name is kept only if it really occurs in the transcript. Names given in `names` come first and win over similar-sounding ones. | `cast_pass` on, `names` (optional) |
| 6 | **Write** | Qwen3.5-397B-A17B (through OpenRouter) gets the slots in batches of 15: the frame grids, the dialogue around each pause, the known names, the last lines written and the NBTC rules. For each slot it returns a full and a short Thai wording (and English), an importance 0-3 and a character list. Slots of 3 s or more get a target length, so long pauses are used well. 3 calls run at once; the Parasail provider is tried first. | `vlm_model`, `slots_per_call` 15, `write_parallel` 3, `temperature` 0.4, `thinking` off |
| 7 | **Thai and NBTC checks** | Each line is checked in code: Thai script only (no Chinese characters, no English words), no polite particles, no "เห็น / ภาพ / ปรากฏ / กำลัง", no filmmaking or camera words, no scene labels, common colours, whole-number sizes, foreign words translated. A Thai name that is neither in the dialogue nor given is rejected. Lines with problems go back to the model (text only) up to 3 times; a line still in the wrong script is dropped; a wording that still talks about the video (camera, filmmaking words, scene labels) is removed, and the line is dropped if no clean wording is left; other style problems are kept and counted in `meta`. | `thai_retries` 3 |
| 8 | **Measure lengths** | Every wording is synthesised with the chosen VachanaTTS Thai voice, at normal speed and at 1.15x, and its real length measured (never estimated). | `voice` th_f_1, `max_speed` 1.15 |
| 9 | **Schedule** | An exact dynamic-programming scheduler (after Sterner et al. 2026, "What, When, and How") chooses which lines are read, which wording, at which speed and when: it maximises importance x seconds with every line inside one pause, close to what it describes, in order, never overlapping, with a breath after each. Then lines repeating one read in the last 60 s are dropped, and a density cap limits lines per minute. | `wwh_delta_sec` 10, `breath_sec` 0.3, `repeat_window_sec` 60, `max_lines_per_min` 10 (standard) |
| 10 | **Fit check** | Each chosen line is synthesised again at its chosen speed and must end before its pause ends and before the next line; otherwise it is sped up to 1.15x or dropped. This is what guarantees no narration over dialogue. | `fit_tolerance_sec` 0.05 |
| 11 | **Output** | `dscribe.ad/v2` JSON, validated before it is returned: segments in milliseconds, the voice settings, skipped pauses with the reason, shots, scenes, and `meta` (model, rules version, check counts, names, cost, time per stage). | |

**Time limits:** each model call stops after 120 s, even if the provider keeps the connection open; all calls of one
video share 600 s + 60 s per minute of video. When the time is up, the remaining pauses are marked `model_error` and
the result comes back with what was written. A rejected or empty key stops the run at once.

More: [docs/DESIGN.md](docs/DESIGN.md) (full design), [docs/contracts/](docs/contracts/README.md) (formats with
examples), [docs/nbtc/](docs/nbtc/README.md) (how every NBTC clause is applied).

## Results so far

Tested on three episodes of professionally audio-described Thai TV drama (108 minutes), compared with the
professional narration. That narration was extracted from the AD soundtrack and transcribed automatically, so its
timing is exact but its wording and names are approximate.
- **No narration over dialogue** in any run.
- **Timing:** F1 0.73-0.78 (DScribe lines overlapping a professional line) on the two comedy episodes, 0.63 on the
  period drama. In total DScribe speaks about 90% as long as the professional describers.
- **Names:** about 70% of the named lines name the same character as the professional AD. Names are most reliable
  when a cast list is given in `names`.
- **Speed and cost:** about a quarter of the video's length (a 30-minute episode in about 7 minutes) and about 0.6
  US cents per minute of video.

Model choice: [docs/decisions/0003-default-model-qwen3.5-397b.md](docs/decisions/0003-default-model-qwen3.5-397b.md).

---

## Run it

You need an **OpenRouter API key** for the model calls. Never put it in the code, the image or this repository: pass
it as an environment variable (container, command line) or as the secret input (Replicate).

### Option 1: Docker container (recommended for deployment)
```
docker build -t dscribe .
docker run -d --name dscribe -p 8000:8000 --cpus 4 \
  -e OPENROUTER_API_KEY=<your key> \
  -v /path/to/media:/data:ro \
  dscribe
curl http://localhost:8000/health
```
Start a job (files under `/path/to/media`, or signed https links), then poll it and fetch the result:
```
ID=$(curl -s -X POST http://localhost:8000/v1/jobs -H 'Content-Type: application/json' \
       -d '{"video_url": "ep1.mp4", "asr_url": "ep1.asr.json"}' | jq -r .id)
curl -s http://localhost:8000/v1/jobs/$ID                     # queued -> running -> done
curl -s http://localhost:8000/v1/jobs/$ID/result > ep1.ad.json
```
Add `"dry_run": true` to check the inputs at no cost (stages 1-5 only). One file, without the server:
```
docker run --rm -e OPENROUTER_API_KEY=<your key> -v /path/to/media:/data dscribe \
  dscribe-ad run --video /data/ep1.mp4 --asr /data/ep1.asr.json -o /data/ep1-out
```
Also: [docker-compose.yml](docker-compose.yml). The API in full, settings and security: [docs/DOCKER.md](docs/DOCKER.md).
Needs 4 CPUs, 4 GB memory, 3 GB disk and outgoing internet to openrouter.ai.

### Option 2: Replicate
A CPU model on Replicate, built from this repository by the GitHub Action **Push to Replicate** (Actions → Push to
Replicate → Run workflow, with your model name; once, add the `REPLICATE_CLI_AUTH_TOKEN` repository secret). Callers
give the video link, the transcript link and their OpenRouter key as the secret input `openrouter_api_key`. Inputs,
logs and errors: [docs/REPLICATE.md](docs/REPLICATE.md).

### Option 3: From the source code (Linux, Python 3.11)
```
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r docker/requirements.txt && pip install -e ".[test,api]"

# the four Thai voices (VIZINTZOR/VachanaTTS, MIT licence), about 260 MB
mkdir -p vachana/voices
for f in voices/th_f_1.onnx voices/th_f_2.onnx voices/th_m_1.onnx voices/th_m_2.onnx speaker_config.json; do
  curl -fsSL -o "vachana/voices/$(basename "$f")" "https://huggingface.co/VIZINTZOR/VachanaTTS/resolve/main/$f"
done
export AD_VOICE_DIR=$PWD/vachana OPENROUTER_API_KEY=<your key>

dscribe-ad validate ep1.asr.json                                   # check a transcript
dscribe-ad plan  --video ep1.mp4 --asr ep1.asr.json -o out/        # stages 1-5, no model calls
dscribe-ad run   --video ep1.mp4 --asr ep1.asr.json -o out/        # everything: out/ad.json
dscribe-ad validate --ad out/ad.json ep1.asr.json                  # check the result, and that it never covers speech
uvicorn --factory dscribe_ad.api:create_app --port 8000             # the HTTP API
```

---

## Build and deploy the container

**On GitHub, no Docker needed on your machine:** Actions → **Docker image** → Run workflow.
1. Builds the image on a Linux machine.
2. Runs the whole test suite inside the image.
3. Starts the container and checks `/health` and a dry-run job.
4. With **handover = yes** (default), offers one download on the run's page, kept 7 days:
   `dscribe-image-<version>.tar.gz` (the built image, for `docker load`), `dscribe-source-<version>.tar.gz` (the
   code, for `docker build`), `INSTALL.md` and `SHA256SUMS`. With **publish = ghcr**, it also pushes the image to the
   repository's private container registry.

**Hand it to another team:** send either the image file (they run `docker load -i dscribe-image-<version>.tar.gz`;
no internet needed to install) or the source package (they run `docker build -t dscribe .`), with `INSTALL.md` and
`SHA256SUMS`. Step by step: [docs/INSTALL.md](docs/INSTALL.md).

**By hand:** `docker build -t dscribe:<version> .` on any Linux x86-64 machine with Docker (5-15 minutes; downloads the
Python packages in [docker/requirements.txt](docker/requirements.txt) and the four voices once). Save it as a file with
`docker save dscribe:<version> | gzip > dscribe-image-<version>.tar.gz`.

**Update a running deployment:** load or build the new image, then `docker rm -f dscribe` and start it again with the
same `docker run` line.

---

## Settings

Every service setting can be set from the environment as `AD_<NAME>`
([src/dscribe_ad/config.py](src/dscribe_ad/config.py)). The ones most often changed:

| Variable | Default | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | | the model key (also accepted as `AD_LLM_API_KEY`) |
| `AD_VLM_MODEL` | `qwen/qwen3.5-397b-a17b` | vision-language model on OpenRouter |
| `AD_DENSITY` | `standard` | `sparse` / `standard` / `dense` narration |
| `AD_VOICE` | `th_f_1` | voice the lengths are measured with (`th_f_1`, `th_f_2`, `th_m_1`, `th_m_2`); use the same voice in your TTS |
| `AD_NAMES` | | character names, `name: look; name: look` |
| `AD_LLM_PROVIDERS` | `parasail` | OpenRouter providers to try first (empty = OpenRouter's fastest) |
| `AD_WRITE_PARALLEL` | `3` | model calls at once |
| `AD_THINKING` | `off` | `off` / `low` / `on` (some models need `low`) |
| `AD_VOICE_DIR` | `/opt/vachana` | folder holding `voices/<voice>.onnx` and `voices/speaker_config.json` (set in the image) |
| `DSCRIBE_API_TOKEN` | | container API: if set, callers send `Authorization: Bearer <token>` |
| `DSCRIBE_DATA_DIR` | `/data` | container API: the only folder local input files may come from |
| `DSCRIBE_WORKERS` | `1` | container API: jobs at a time |

---

## Development

```
src/dscribe_ad/
  service.py                       the pipeline, stage by stage (plan, write_lines, describe)
  fetch.py media.py shots.py pauses.py           stages 1-5
  cast.py                          6a: names in the dialogue, check against made-up names
  writer.py llm.py rules.py thai.py              6-7: prompts, OpenRouter client, NBTC checks, Thai script
  tts.py                           8: VachanaTTS length measurement
  scheduler.py wwh_schedule.py                   9-10: scheduling, near-repeats, density, fit check
  contracts.py                     dscribe.asr/v1 and dscribe.ad/v2 (pydantic), validation
  api.py                           HTTP API (container)
  replicate_entry.py, ../predict.py              Replicate;  cli.py: the dscribe-ad command
  looks.py                         who-is-who from frames (off by default: did worse in tests)
tests/                             about 280 tests; the model is faked, the voice is real when the voice files are present
Dockerfile, docker/, docker-compose.yml          the container;  cog.yaml: the Replicate build
.github/workflows/                 docker.yml (build, test and hand over the container), push-to-replicate.yml
```
Run the tests from the repository root: `python -m pytest -q` (set `AD_VOICE_DIR` for the real-voice tests).

---

## Documents

| Document | |
|---|---|
| [docs/DESIGN.md](docs/DESIGN.md) | System design: interfaces, pipeline stages, rules, model access, layout, packaging, tests |
| [docs/contracts/](docs/contracts/README.md) | Data formats with examples: transcript in, AD out, Replicate request |
| [docs/DOCKER.md](docs/DOCKER.md) | The container's HTTP API, settings and security |
| [docs/INSTALL.md](docs/INSTALL.md) | Installing the container: from the ready image file, or building it from the source code |
| [docs/REPLICATE.md](docs/REPLICATE.md) | Deploying to Replicate and calling it: inputs, logs, time limits, errors |
| [docs/decisions/](docs/decisions/) | The model choices and why (Qwen3.5-397B-A17B became the default after 19 test runs) |
| [docs/nbtc/](docs/nbtc/README.md) | The NBTC (กสทช.) AD standard (Thai and English) and how each clause is applied |

**Security:** the OpenRouter key comes from the environment, a request header or Replicate's secret input. It is never
logged, stored with a job, returned, or kept in the code, the image or this repository. Links are logged without their
signatures. The container runs as an ordinary user, not root.
