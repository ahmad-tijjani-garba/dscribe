# DScribe AD generation service

Timed audio description (AD) for blind and low-vision viewers, as one worker in the DScribe system.

**Authors:** CODIA-Lab-KMUTT. **Funder:** NECTEC-A-MED (Assistive Technology and Medical Devices Research Group, NECTEC / NSTDA, Thailand).

**In:** a video link and its transcript (VAD + ASR already done).
**Out:** Thai narration, placed in the pauses between dialogue
(`dscribe.ad/v2`, times in milliseconds). Every line has already been
measured with the Thai voice the downstream TTS uses, so the TTS only reads it as given.

```
transcript + video ─► shots ─► pauses ─► frames ─► Qwen3.5-397B-A17B (OpenRouter) ─► Thai check
                    ─► VachanaTTS length measurement ─► WWH scheduler ─► fit check ─► AD JSON
```

**Status (2026-11-26):** the whole pipeline is written and tested with a fake model (M1–M3), with the NBTC rules
applied, and packaged for Replicate (M4: CPU-only `cog.yaml`, `predict.py`, GitHub Action; see
[docs/REPLICATE.md](docs/REPLICATE.md)). `dscribe-ad run --video … --asr … -o out/` writes `ad.json`. Not yet done:
a run with the real model (needs the OpenRouter key).

**Update (2026-11-29):** tested on Thai drama with professional AD as the reference; also available as a Linux
container (`Dockerfile`, `docker-compose.yml`, HTTP API: [docs/DOCKER.md](docs/DOCKER.md)).

| Document | |
|---|---|
| [docs/DESIGN.md](docs/DESIGN.md) | System design: interfaces, pipeline stages, rules, model access, layout, packaging, tests, milestones |
| [docs/contracts/](docs/contracts/README.md) | Data formats with examples: transcript in, AD out, Replicate request |
| [docs/decisions/](docs/decisions/) | The first model choice; the final decisions before coding; why Qwen3.5-397B-A17B became the default after 19 test runs |
| [docs/REPLICATE.md](docs/REPLICATE.md) | Deploying to Replicate and calling it: inputs, dry run, errors |
| [docs/DOCKER.md](docs/DOCKER.md) | The same service as a Linux container with an HTTP API, to plug between your ASR and your TTS |
| [docs/INSTALL.md](docs/INSTALL.md) | Installing the container: from the ready image file, or building it from the source code |
| [docs/nbtc/](docs/nbtc/README.md) | The NBTC (กสทช.) AD standard (Thai + English) and how each clause is applied |

**Deployment:** a CPU-only Replicate model built from this private repo. The OpenRouter key is a secret input
and is never stored in the code, the image or this repository.
