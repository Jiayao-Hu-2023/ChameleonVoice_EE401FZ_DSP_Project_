"""Check rejected requests, format conversion and isolation of simultaneous jobs."""
import asyncio
from io import BytesIO
from time import monotonic

import httpx
import numpy as np
import pytest
from scipy.io import wavfile

from backend.config import FS
from backend.main import app


def wav_bytes(rate=FS, stereo=False, dtype=np.int16):
    t = np.arange(rate // 2 + 37) / rate
    x = (6000 * np.sin(2 * np.pi * 180 * t)).astype(dtype)
    if stereo:
        x = np.stack([x, x // 2], axis=1)
    buffer = BytesIO()
    wavfile.write(buffer, rate, x)
    return buffer.getvalue(), len(x)


@pytest.mark.parametrize("case", ["empty", "garbled", "float_wav", "pitch_range",
                                 "shelf_range", "boolean", "unknown_task",
                                 "unknown_result", "live_range", "unknown_preset"])
def test_invalid_request(case):
    asyncio.run(check_invalid(case))


async def check_invalid(case):
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            before = app.state.ctx.broker.get()
            if case in {"unknown_task", "unknown_result"}:
                endpoint = "status" if case == "unknown_task" else "result"
                response = await client.get(f"/api/offline/{endpoint}/absent")
                expected = 404
            elif case == "live_range":
                response = await client.post("/api/params", json={"semitones": 25})
                expected = 422
            elif case == "unknown_preset":
                response = await client.post("/api/preset", json={"name": "absent"})
                expected = 400
            else:
                data = {"pitch_range": {"semitones": "25"},
                        "shelf_range": {"tilt_db": "13"},
                        "boolean": {"unvoiced_bypass": "invalid"}}.get(case, {})
                payload = {"empty": b"", "garbled": b"invalid",
                           "float_wav": wav_bytes(dtype=np.float32)[0]}.get(case, wav_bytes()[0])
                response = await client.post("/api/offline/process",
                                             files={"file": ("test.wav", payload, "audio/wav")}, data=data)
                expected = 422 if case == "boolean" else 400
            assert response.status_code == expected, response.text
            assert app.state.ctx.broker.get() == before
            assert not app.state.offline._tasks


def test_concurrent_stereo_resampling_jobs():
    asyncio.run(check_concurrent())


async def check_concurrent():
    payload, source_length = wav_bytes(rate=16000, stereo=True)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            replies = await asyncio.gather(*[
                client.post("/api/offline/process",
                            files={"file": ("stereo.wav", payload, "audio/wav")},
                            data={"semitones": str(shift)}) for shift in (-7, 6.5)
            ])
            ids = [reply.raise_for_status().json()["task_id"] for reply in replies]
            assert len(set(ids)) == 2
            outputs = []
            for task_id, shift in zip(ids, (-7, 6.5)):
                deadline = monotonic() + 10
                while monotonic() < deadline:
                    status = (await client.get(f"/api/offline/status/{task_id}")).json()
                    if status["state"] in {"done", "error"}:
                        break
                    await asyncio.sleep(0.01)
                assert status["state"] == "done", status
                assert status["params"]["semitones"] == shift
                response = await client.get(f"/api/offline/result/{task_id}")
                sr, samples = wavfile.read(BytesIO(response.raise_for_status().content))
                assert sr == FS and samples.shape == (source_length * 3,)
                assert np.isfinite(samples).all() and np.max(np.abs(samples)) > 100
                outputs.append(samples)
            assert not np.array_equal(*outputs)


@pytest.mark.parametrize("style", ["Original", "Male", "Female", "Cartoon", "Robot"])
def test_live_recommendation_requires_explicit_apply(style):
    asyncio.run(check_live_apply(style))


async def check_live_apply(style):
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            initial = app.state.ctx.broker.get()
            response = await client.post("/api/recommend", json={"answers": {
                "target_style": style, "privacy": "strong", "current_voice": "low",
                "naturalness": "balanced", "scenario": "call"}})
            voice = response.raise_for_status().json()["recommended"]
            assert app.state.ctx.broker.get() == initial
            applied = await client.post("/api/params", json=voice)
            applied.raise_for_status()
            for key, value in voice.items():
                assert applied.json()["current"][key] == value
            assert not app.state.ctx.running
