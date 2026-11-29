# Installing DScribe (Linux, Docker)

Authors: CODIA-Lab-KMUTT. Funder: NECTEC-A-MED.

DScribe comes as one Linux container (x86-64, CPU only) with an HTTP API: your VAD/ASR gives it the transcript, it
returns timed Thai narration for your TTS. How to call it: [DOCKER.md](DOCKER.md). Formats:
[contracts/README.md](contracts/README.md).

You need: Docker 20.10 or newer on Linux (x86-64), 4 CPUs, 4 GB memory, 3 GB disk, and outgoing internet to
openrouter.ai (the vision-language model) with an OpenRouter API key.

There are two ways to get the image. Both give the same container.

## Option A: the ready image file
You receive `dscribe-image-<version>.tar.gz` (about 0.5 GB) and `SHA256SUMS`.
```
sha256sum -c SHA256SUMS --ignore-missing          # check the file arrived whole
docker load -i dscribe-image-<version>.tar.gz     # adds the image "dscribe:<version>" and "dscribe:latest"
docker image ls dscribe
```
No internet is needed to install it (only to run it: openrouter.ai).

## Option B: build it from the source code
You receive `dscribe-source-<version>.tar.gz` and `SHA256SUMS`.
```
sha256sum -c SHA256SUMS --ignore-missing
mkdir dscribe && tar -xzf dscribe-source-<version>.tar.gz -C dscribe && cd dscribe
docker build -t dscribe:<version> -t dscribe:latest .     # 5-15 minutes
```
The build needs internet once: Python packages from PyPI (exact versions in `docker/requirements.txt`) and the four
Thai voices from Hugging Face (VIZINTZOR/VachanaTTS, MIT licence). It checks that the voice works before it finishes.
Optional, to run the tests inside the image:
```
docker run --rm --user root -v "$PWD:/repo" -w /repo dscribe:latest \
  sh -c "pip install -q pytest==8.3.4 && python -m pytest -q tests"
```

## Run (both options)
```
docker run -d --name dscribe -p 8000:8000 --cpus 4 \
  -e OPENROUTER_API_KEY=<your key> \
  -v /path/to/media:/data:ro \
  dscribe:latest
curl http://localhost:8000/health                 # {"status": "ok", ... "voices": [4 voices], "model_key": true}
```
First test at no cost (stages 1-5 only, no model calls), with a video and its transcript in /path/to/media:
```
curl -s -X POST http://localhost:8000/v1/describe -H 'Content-Type: application/json' \
  -d '{"video_url": "ep1.mp4", "asr_url": "ep1.asr.json", "dry_run": true}' | head -c 400
```
Then a real job: [DOCKER.md](DOCKER.md) (start with `POST /v1/jobs`, poll `GET /v1/jobs/<id>`, fetch
`GET /v1/jobs/<id>/result`). A 30-minute episode takes about 7 minutes and about 0.2 US$ of model use.

To protect the API on a shared network, also pass `-e DSCRIBE_API_TOKEN=<a long random string>`; callers then send
`Authorization: Bearer <that string>`.

## Updating
A new version comes the same way (a new image file or source package); load or build it, then
`docker rm -f dscribe` and start it again with the same `docker run` line.
