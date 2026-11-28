import importlib.util
import json
import logging
import re

import httpx
import pytest

from dscribe_ad.contracts import load_transcript_file, overlaps_speech, parse_ad
from dscribe_ad.replicate_entry import PredictionError, run_prediction, setup_logging

from conftest import ROOT
from fake_llm import FakeLLM, completion
from test_describe import _answer, clip  # noqa: F401  (fixture)
from test_scheduler import FakeVoice

KEY = "sk-or-v1-NOT-A-REAL-KEY"


def test_dry_run_needs_no_key_and_returns_the_plan(clip, tmp_path):
    video, asr = clip
    out = run_prediction(str(video), str(asr), tmp_path / "o", dry_run=True)
    plan = json.loads(out.read_text(encoding="utf-8"))
    assert out.name == "plan.json" and plan["slots"] and plan["shots"]


def test_full_prediction_returns_valid_ad_json_and_never_prints_the_key(clip, tmp_path, capsys):
    video, asr = clip
    fake = FakeLLM([_answer])
    out = run_prediction(str(video), str(asr), tmp_path / "o", api_key=KEY, client=fake.client(), tts=FakeVoice())
    ad = parse_ad(out.read_bytes())
    assert out.name == "ad.json" and ad.segments and overlaps_speech(ad, load_transcript_file(asr)) == []
    printed = capsys.readouterr().out
    assert KEY not in printed and KEY not in out.read_text(encoding="utf-8") and '"lines"' in printed
    assert fake.headers[0]["authorization"] == f"Bearer {KEY}" and fake.key_checks == 1


def test_model_choice_is_passed_through(clip, tmp_path):
    video, asr = clip
    fake = FakeLLM([_answer])
    out = run_prediction(str(video), str(asr), tmp_path / "o", api_key=KEY, model="qwen/qwen3.5-122b-a10b",
                         client=fake.client(), tts=FakeVoice())
    assert fake.requests[0]["model"] == "qwen/qwen3.5-122b-a10b"
    assert parse_ad(out.read_bytes()).meta["model"] == "qwen/qwen3.5-122b-a10b"


def test_custom_model_overrides_the_dropdown(clip, tmp_path):
    video, asr = clip
    fake = FakeLLM([_answer])
    out = run_prediction(str(video), str(asr), tmp_path / "o", api_key=KEY, model="qwen/qwen3.8-27b",
                         client=fake.client(), tts=FakeVoice(), custom_model="  example-org/vision-model-1 ")
    assert fake.requests[0]["model"] == "example-org/vision-model-1"
    assert parse_ad(out.read_bytes()).meta["model"] == "example-org/vision-model-1"
    with pytest.raises(PredictionError, match="custom_model"):
        run_prediction(str(video), str(asr), tmp_path / "o2", api_key=KEY, custom_model="not a model id")


def test_thinking_is_passed_through_and_recorded(clip, tmp_path):
    video, asr = clip
    fake = FakeLLM([_answer])
    out = run_prediction(str(video), str(asr), tmp_path / "o", api_key=KEY, client=fake.client(), tts=FakeVoice(),
                         custom_model="google/gemini-3.8-flash", thinking="low")
    assert fake.requests[0]["reasoning"] == {"effort": "low"}
    meta = parse_ad(out.read_bytes()).meta
    assert meta["thinking"] == "low" and meta["model"] == "google/gemini-3.8-flash"
    with pytest.raises(PredictionError, match="thinking"):
        run_prediction(str(video), str(asr), tmp_path / "o2", api_key=KEY, thinking="max")


def test_missing_key(clip, tmp_path):
    video, asr = clip
    with pytest.raises(PredictionError, match="openrouter_api_key is required"):
        run_prediction(str(video), str(asr), tmp_path / "o")


@pytest.mark.parametrize("kw, msg", [({"languages": "fr"}, "languages"), ({"density": "max"}, "density"),
                                     ({"voice": "en_1"}, "voice")])
def test_bad_choices(clip, tmp_path, kw, msg):
    video, asr = clip
    with pytest.raises(PredictionError, match=msg):
        run_prediction(str(video), str(asr), tmp_path / "o", api_key=KEY, **kw)


def test_rejected_key_is_a_clear_error_without_the_key(clip, tmp_path):
    video, asr = clip
    fake = FakeLLM([(401, {"error": {"message": "invalid key " + KEY}})])
    out = run_prediction(str(video), str(asr), tmp_path / "o", api_key=KEY, client=fake.client(), tts=FakeVoice())
    ad = parse_ad(out.read_bytes())                    # the batch fails; the result still comes back, with the error
    assert ad.segments == [] and "rejected" in ad.meta["errors"][0] and KEY not in out.read_text(encoding="utf-8")


def test_key_rejected_by_the_key_check_stops_the_run(clip, tmp_path):
    video, asr = clip
    fake = FakeLLM([_answer], key=(401, {"error": {"message": "no such key " + KEY}}))
    with pytest.raises(PredictionError, match="rejected") as e:
        run_prediction(str(video), str(asr), tmp_path / "o", api_key=KEY, client=fake.client(), tts=FakeVoice())
    assert KEY not in str(e.value) and fake.requests == []                   # stopped before any model call


def test_logs_show_progress_but_no_key_or_signature(clip, tmp_path, capsys):
    video, asr = clip
    lg = logging.getLogger("dscribe_ad")
    saved = (lg.handlers[:], lg.level, lg.propagate)
    try:
        setup_logging()
        assert logging.getLogger("httpx").level == logging.WARNING            # would print full signed links
        fake = FakeLLM([_answer])
        run_prediction(str(video), str(asr), tmp_path / "o", api_key=KEY, client=fake.client(), tts=FakeVoice())
        out = capsys.readouterr().out                                          # Replicate shows stdout as Logs
    finally:
        lg.handlers[:], lg.level, lg.propagate = saved
    for step in ("start: video", "OpenRouter key:", "write:", "answer in", "timing:", "done:"):
        assert step in out, step
    assert KEY not in out


def test_expired_video_link(clip, tmp_path):
    _, asr = clip
    signed = "https://bucket.s3.amazonaws.com/v.mp4?X-Amz-Signature=SECRETSIG"
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403)))
    with pytest.raises(PredictionError) as e:
        run_prediction(signed, str(asr), tmp_path / "o", api_key=KEY, client=client)
    assert "expired" in str(e.value) and "SECRETSIG" not in str(e.value)


def test_bad_transcript_is_a_clear_error(clip, tmp_path):
    video, _ = clip
    bad = tmp_path / "bad.json"
    bad.write_text('{"segments": [{"start": 3, "end": 1}]}')
    with pytest.raises(PredictionError, match="dscribe.asr/v1"):
        run_prediction(str(video), str(bad), tmp_path / "o", dry_run=True)


def test_cog_packaging_files():
    cog = (ROOT / "cog.yaml").read_text(encoding="utf-8")
    assert re.search(r"^\s*gpu:\s*false", cog, re.M) and 'predict: "predict.py:Predictor"' in cog
    for v in ("th_f_1", "th_f_2", "th_m_1", "th_m_2"):
        assert f"voices/{v}.onnx" in cog
    pred = (ROOT / "predict.py").read_text(encoding="utf-8")
    assert "Secret" in pred and "run_prediction" in pred and "dry_run" in pred
    wf = (ROOT / ".github" / "workflows" / "push-to-replicate.yml").read_text(encoding="utf-8")
    assert "REPLICATE_CLI_AUTH_TOKEN" in wf and "cog push" in wf
    assert "secrets.OPENROUTER" not in wf                     # the model key is never a build secret


def test_cog_inputs_are_literals_matching_the_service():
    """Cog reads predict.py without running it: every Input's choices and default must be a plain literal
    (a name such as LANGUAGES fails the build with 'cannot be statically resolved')."""
    import ast

    from dscribe_ad.replicate_entry import DEFAULT_MODEL, DENSITIES, LANGUAGES, MODELS, VOICES

    tree = ast.parse((ROOT / "predict.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "predict")
    inputs = {}
    for arg, d in zip(fn.args.args[-len(fn.args.defaults):], fn.args.defaults):
        assert isinstance(d, ast.Call) and getattr(d.func, "id", "") == "Input", arg.arg
        inputs[arg.arg] = {k.arg: ast.literal_eval(k.value) for k in d.keywords}   # raises if not a literal
    assert inputs["languages"]["choices"] == LANGUAGES and inputs["density"]["choices"] == DENSITIES
    assert inputs["languages"]["default"] == "th"                            # Thai narration by default
    assert inputs["voice"]["choices"] == VOICES and inputs["model"]["default"] == DEFAULT_MODEL
    assert inputs["model"]["choices"] == MODELS and DEFAULT_MODEL == MODELS[0]
    assert inputs["custom_model"]["default"] == ""
    from dscribe_ad.llm import THINKING
    assert inputs["thinking"]["choices"] == list(THINKING) and inputs["thinking"]["default"] == "off"
    assert inputs["names"]["default"] == ""


@pytest.mark.skipif(importlib.util.find_spec("cog") is None, reason="cog not installed")
def test_predictor_imports():
    spec = importlib.util.spec_from_file_location("predict", ROOT / "predict.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "Predictor")


def test_given_names_reach_the_writer(clip, tmp_path):
    video, asr = clip
    fake = FakeLLM([_answer])
    out = run_prediction(str(video), str(asr), tmp_path / "o", api_key=KEY, client=fake.client(), tts=FakeVoice(),
                         names="น้อย: เด็กชายหมวกแดง; มอม: สุนัขสีดำ")
    meta = parse_ad(out.read_bytes()).meta
    assert meta["names"]["known"][:2] == ["น้อย — เด็กชายหมวกแดง (given)", "มอม — สุนัขสีดำ (given)"]
    writer_prompts = [FakeLLM_text(b) for b in fake.requests if "SLOT " in FakeLLM_text(b)]
    assert writer_prompts and "น้อย — เด็กชายหมวกแดง" in writer_prompts[0]
    with pytest.raises(PredictionError, match="names"):
        run_prediction(str(video), str(asr), tmp_path / "o2", api_key=KEY, names="x" * 4001)


def FakeLLM_text(body):
    return FakeLLM.user_text(body)
