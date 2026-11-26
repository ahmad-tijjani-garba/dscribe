# Decision 0001: Qwen3.8-27B is the AD worker's model

| | |
|---|---|
| **Status** | Decided by CODIA-Lab-KMUTT, 2026-11-26. **Default replaced on 2026-11-27 by [Decision 0003](0003-default-model-qwen3.5-397b.md)** (Qwen3.5-397B-A17B), after Qwen3.8-27B misspelt Thai in every Replicate test run. |
| **Applies to** | The AD generation worker (scene description + AD narration), and the Thai version of the narration |
| **Replaces** | Qwen3-VL-32B (observer) + Qwen3-32B (editor) via Ollama on LANTA; the main project's fine-tuned Qwen3-VL-8B LoRA |
| **Model** | `Qwen/Qwen3.8-27B` (Hugging Face), `qwen/qwen3.8-27b` (OpenRouter) |
| **Evidence** | OpenRouter's public model list, provider pages and Hugging Face model card, read 2026-11-26; data in [`data/openrouter_vlm_snapshot_2026-11-26.csv`](data/openrouter_vlm_snapshot_2026-11-26.csv) |

## Context

- NECTEC-A-MED's DScribe design asks for a **Qwen3** model for object recognition and scene description inside the AD generation worker. The supervisor asked for the model to be an **outside service** (one `LLM_ENDPOINT`), and for **one model to do every role** where possible.
- The office PC has no NVIDIA GPU (Intel Iris Xe, 16 GB RAM), so it cannot run a vision model at a useful speed. The model must run elsewhere: on OpenRouter, or on our own GPU server with vLLM.
- **We dropped the custom fine-tuned model** (the main project's Qwen3-VL-8B + LoRA). It is the best measured system on the REFRAMED test split (CIDEr 29.4, SODA-T 67.1). We dropped it anyway because:
  - OpenRouter cannot host a custom LoRA;
  - it was trained on REFRAMED, which is CC BY-NC research data, so it is a poor fit for a funded product;
  - it was trained on English only.

  It stays a research result of the main project. Much of its advantage came from the scheduling rules (WWH rules, subtitle-only gaps), and those carry over to any model.
- The one-model test on LANTA (10 REFRAMED validation clips) found that one model doing both steps was no worse than two models, and it loaded the model once instead of swapping it about 38 times:
  - Oracle ROUGE-L / CIDEr: one model 0.082 / 0.065, two models 0.059 / 0.053.
  - Free-running timing F1: one model 0.352, two models 0.284.

## Options considered

All options are vision-language models on OpenRouter as of 2026-11-26. Speed is output tokens per second at the faster providers. Prices are per million tokens, input / output. MMMU-Pro is a general vision-reasoning benchmark shown on OpenRouter, not an AD score.

| Model | Open weights (self-host with vLLM) | Speed | Price | MMMU-Pro |
|---|---|---|---|---|
| **qwen3.8-27b** | ✅ Apache-2.0, dense 27.8B | **74–179 t/s** | $0.04–0.45 / $1.25–3.00 | 73.8–74.2% |
| qwen3.5-122b-a10b | ✅ | 61–69 | $0.26 / $2.08 | 70.3–75.0% |
| qwen3.5-397b-a17b | ✅ | 33–44 | $0.36–0.45 / $2.40–3.00 | 52.7–77.3% |
| qwen3.6-35b-a3b | ✅ | 16–54 | $0.05–0.10 / $0.70–0.89 | 71.0–75.0% |
| qwen3-vl-235b-a22b | ✅ | 8–39 | $0.20 / $0.88–1.90 | 67.6% |
| qwen3.7-flash | ❌ Alibaba API only | 69–77 | $0.03 / $0.13 | n/a |
| qwen3.8-flash | ❌ | 36–69 | $0.15 / $0.47 | 78.6% |
| qwen3.7-plus | ❌ | 49–53 | $0.32 / $1.28 | 80.5% |
| nvidia nemotron-3.5-super-vl (not Qwen) | ✅ 120B, 12B active | 172–472 | $0.06–0.15 / $0.35–0.50 | n/a |

Two MMMU-Pro figures are the non-thinking and thinking scores.

## Decision

Use **Qwen3.8-27B** for both AD writing and the Thai version, with thinking turned off. Reach it through one OpenAI-compatible endpoint: OpenRouter now, our own vLLM server later if needed.

## Reasons

1. **Speed.** It is the fastest Qwen vision model on OpenRouter. Most providers reach 75–179 tokens/s with 0.3–1.4 s latency; OpenRouter's best P50 across providers was 333 t/s. Our pipeline writes about 3k output tokens per video-minute, so that is about 17–40 s of model time per video-minute before calls run in parallel. The larger Qwen models run at 33–69 t/s.
2. **Newest generation, strong vision for its size.**
   - Released 2026-08-14 and built on Qwen3.5.
   - It accepts text, images and video natively, with a 262k context (1M with YaRN).
   - MMMU-Pro is about 74%, above qwen3-vl-235b (67.6%) and level with the larger qwen3.5-122b.
3. **Open weights under Apache-2.0.** We are not tied to OpenRouter or to Alibaba's cloud:
   - the same model runs on our own vLLM server, which the model card names as supported;
   - the Apache-2.0 licence allows use in a funded product.

   The closed "flash"/"plus" models can only be used through Alibaba's API.
4. **Cheap.** About 19k input + 3k output tokens per video-minute at about $0.04 / $1.50 per million is roughly **$0.005 per video-minute**, about $0.30 per hour of film.
5. **Many providers.** It is hosted by about 22 providers, so OpenRouter can fail over. Uptime was 99.99% and availability 96.83% over 3 days. Nearly all providers support structured (JSON) output, which our editor needs.
6. **One model for every role.** A single model handles AD writing and Thai translation. This removes model swapping, follows the supervisor's task 2, and matches the one-model test result above.
7. **Self-hosting is practical.** At 27.8B parameters it should fit **one** 40 GB A100 in fp8 (about 28 GB of weights). This is an estimate, not yet tested. The 122B and 397B models need several GPUs.
8. **It follows NECTEC-A-MED's requirement** of a Qwen3-family model.

## Trade-offs we accept

- **Below the earlier "32B or larger" guideline.** We chose it because the newer generation matches or beats older larger models on vision benchmarks, and its speed matters for a production service.
- **Not the top benchmark score.** The closed qwen3.7-plus (80.5%) and qwen3.8-flash (78.6%) score higher, but they cannot be self-hosted.
- **Output price is higher than qwen3.6-35b-a3b** ($1.25–1.50 vs $0.70–0.89 per million). In absolute terms the cost is still negligible.
- **Not the fastest overall.** NVIDIA's Nemotron 3.5 Super VL is 2–3× faster, but it is not Qwen, which NECTEC-A-MED asked for.

## Still to verify

None of these has been tested yet.

1. **AD quality** on the same REFRAMED validation clips with the official scorer, against:
   - the current Qwen3-VL-32B results (one-model test, arms A/B/C);
   - the published baselines.
2. **Thai.** The model card does not list Thai explicitly, so we must measure:
   - the pass rate of the Thai-script check (Thai script only, up to 3 retries);
   - whether the text fits the pause.

   The model card warns that a high `presence_penalty` can cause language mixing, so tune it for Thai.
3. **Real speed** per video-minute with images. Image prefill adds latency that the token rates above do not show.
4. **Settings.** Thinking is on by default and must be turned off:
   - on OpenRouter or vLLM: `chat_template_kwargs: {"enable_thinking": false}`;
   - on Alibaba's own API: `enable_thinking: false`.

   Recommended non-thinking sampling: temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5.
   **Update 2026-11-26:** for Thai we use temperature 0.4 and presence_penalty 0. With 0.7 and 1.0, the first
   Replicate runs had misspelt Thai (เปลี่น, ท่ี, นั่่ง) and described the same video differently each time.
5. **Data handling.**
   - Use only providers that do not retain or train on data (set in OpenRouter's privacy settings).
   - Get NECTEC-A-MED's agreement before sending their video frames to an outside provider.
   - REFRAMED clips are research-only: send them only for evaluation.
6. **vLLM fit on one A100 40 GB** in fp8, if we self-host.

## How to switch models later

The worker reads the model from settings (`AD_LLM_ENDPOINT`, `AD_VLM_MODEL`, optional `AD_TEXT_MODEL`), so another OpenRouter or vLLM model can be used without code changes. The options table above is the shortlist to fall back on. This setting is not built yet.
