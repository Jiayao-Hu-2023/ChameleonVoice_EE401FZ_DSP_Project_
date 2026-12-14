"""Regenerate the restored LibriSpeech pilot with current factory parameters.

Run from the project root with python -m backend.eval.pilot.
Only Original.wav in each utterance directory is used as a baseline.
"""
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from backend.config import BLOCK, FS
from backend.dsp.chain import DSPChain
from backend.dsp.effects import SoftLimiter
from backend.dsp.params import PRESETS, ParamSet
from backend.eval.speech import features, read_audio


def main():
    root = Path(__file__).resolve().parents[2]
    sources = sorted((root / "Data/LibriSpeech/pilot/dev-clean").glob("*/Original.wav"))
    if len(sources) != 2:
        raise SystemExit("Expected two restored local LibriSpeech Original.wav baselines")
    rows = []
    for path in sources:
        audio = read_audio(path)
        _, f0_in = features(audio)
        for name, settings in PRESETS.items():
            chain, limiter = DSPChain(), SoftLimiter()
            params = ParamSet(**settings)
            padded = np.pad(audio, (0, -len(audio) % BLOCK))
            output = np.empty_like(padded)
            timings = []
            for i in range(0, len(padded), BLOCK):
                start = perf_counter()
                wet, _ = chain.process(padded[i:i + BLOCK], params)
                output[i:i + BLOCK], _ = limiter.process(wet, 1.0)
                timings.append(perf_counter() - start)
            _, f0_out = features(output[:len(audio)])
            target = 110.0 if params.f0_lock else f0_in * 2 ** (params.semitones / 12)
            rows.append(dict(source=path.parent.name, preset=name,
                             input_f0_hz=round(f0_in, 3), output_f0_hz=round(f0_out, 3),
                             target_f0_hz=round(target, 3), error_pct=round(100 * (f0_out/target-1), 3),
                             samples=len(audio), peak=round(float(np.max(np.abs(output))), 5),
                             mean_rtf=round(float(np.mean(timings))/0.01, 5),
                             p95_block_ms=round(float(np.percentile(timings, 95))*1000, 4)))
    print(json.dumps(dict(python=platform.python_version(), numpy=np.__version__,
                          scipy=scipy.__version__, presets=PRESETS, results=rows), indent=2))


if __name__ == "__main__":
    main()
