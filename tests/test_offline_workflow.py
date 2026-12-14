"""Follow the recommendation preview through a real multipart upload and WAV export."""
import asyncio
from io import BytesIO
from time import monotonic

import httpx
import numpy as np
import pytest
from scipy.io import wavfile

from backend.config import BLOCK, FS
from backend.dsp.chain import DSPChain
from backend.dsp.effects import SoftLimiter
from backend.dsp.params import ParamSet, PRESETS
from backend.main import app


@pytest.mark.parametrize("style", list(PRESETS))
@pytest.mark.parametrize("source", ["recommendation", "factory"])
def test_offline_voice_export(source, style):
    asyncio.run(check_export(source, style))


async def check_export(source, style):
    # Bright harmonics and a pause exercise shaping, EQ and the activity branch.
    t = np.arange(FS + 137) / FS
    audio = 7000 * (np.sin(2 * np.pi * 160 * t) + 0.4 * np.sin(2 * np.pi * 3200 * t))
    audio[(t > 0.3) & (t < 0.55)] = 0
    samples = audio.astype(np.int16)
    upload = BytesIO()
    wavfile.write(upload, FS, samples)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            initial = app.state.ctx.broker.get()
            if source == "factory":
                voice = (await client.get("/api/presets")).raise_for_status().json()[style]
                assert voice == PRESETS[style]
            else:
                questions = (await client.get("/api/recommend/questions")).json()["questions"]
                answers = dict(zip([q["id"] for q in questions],
                                   [style, "strong", "low", "balanced", "call"], strict=True))
                reply = await client.post("/api/recommend", json={"answers": answers})
                voice = reply.raise_for_status().json()["recommended"]
                if style == "Female":
                    assert voice["semitones"] == 10.28
                    assert voice["formant_ratio"] == 1.297
            assert app.state.ctx.broker.get() == initial
            params = {k: v for k, v in voice.items() if k != "wet_ratio"}
            reply = await client.post("/api/offline/process",
                                      files={"file": ("test.wav", upload.getvalue(), "audio/wav")},
                                      data={k: str(v) for k, v in params.items()})
            task_id = reply.raise_for_status().json()["task_id"]
            deadline = monotonic() + 10
            while monotonic() < deadline:
                status = (await client.get(f"/api/offline/status/{task_id}")).json()
                if status["state"] in {"done", "error"}:
                    break
                await asyncio.sleep(0.01)
            assert status["state"] == "done", status
            assert status["params"] == {**params, "output_gain_db": 0.0}
            result = (await client.get(f"/api/offline/result/{task_id}")).raise_for_status()
            sr, exported = wavfile.read(BytesIO(result.content))
            assert sr == FS and exported.shape == samples.shape and exported.dtype == np.int16
            assert app.state.ctx.broker.get() == initial

    # Compare the actual rendered samples with the advertised DSP settings.
    chain, limiter = DSPChain(), SoftLimiter()
    padded = np.pad(samples.astype(np.float32) / 32768, (0, -len(samples) % BLOCK))
    expected = []
    for block in padded.reshape(-1, BLOCK):
        wet, _ = chain.process(block, ParamSet(**params))
        limited, _ = limiter.process(wet, 1.0)
        expected.append(limited)
    pcm = (np.concatenate(expected)[:len(samples)] * 32767).astype(np.int16)
    assert np.max(np.abs(pcm)) > 500
    np.testing.assert_array_equal(exported, pcm)
