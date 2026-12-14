"""Run the local ST-AEDS pitch and closed-set speaker-linkage pilot."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.signal import resample_poly
from math import gcd

from backend.config import BLOCK, FS
from backend.core.offline import decode_wav_bytes
from backend.dsp.chain import DSPChain
from backend.dsp.effects import SoftLimiter
from backend.dsp.params import PRESETS, ParamSet
from backend.dsp.pitch import yin_f0

CORPUS = (Path(__file__).resolve().parents[2] / "Data" / "ST-AEDS and TOEFL"
          / "ST-AEDS-20180100_1-OS")


def read_audio(path):
    audio, rate = decode_wav_bytes(path.read_bytes())
    factor = gcd(FS, rate)
    return resample_poly(audio, FS // factor, rate // factor).astype(np.float32)


def render(audio, preset):
    chain, limiter = DSPChain(), SoftLimiter()
    params = ParamSet(**PRESETS[preset])
    padded = np.pad(audio, (0, -len(audio) % BLOCK))
    output = np.empty_like(padded)
    for pos in range(0, len(padded), BLOCK):
        wet, _ = chain.process(padded[pos:pos + BLOCK], params)
        output[pos:pos + BLOCK], _ = limiter.process(wet, 1.0)
    return output[:len(audio)]


def features(audio):
    # Skip the first 0.15 s for streaming startup. Keep frames within 25 dB
    # of this utterance's peak frame energy. Hop = 20 ms.
    frames = np.lib.stride_tricks.sliding_window_view(audio[int(0.15 * FS):], 2048)[::960]
    power = np.mean(frames ** 2, axis=1)
    frames = frames[power > power.max() * 10 ** (-2.5)]
    if not len(frames):
        raise ValueError("No active frames")
    pitch = np.array([yin_f0(frame) for frame in frames])
    pitch = pitch[pitch > 0]
    if not len(pitch):
        raise ValueError("No measurable pitch")

    # Simple text-independent spectral baseline. Use 24 log-spaced bands,
    # then discard overall level and retain the first 12 shape coefficients.
    spectrum = abs(np.fft.rfft(frames * np.hanning(2048), axis=1)) ** 2
    bins = np.round(np.geomspace(5, 342, 25)).astype(int)
    band_power = np.stack([spectrum[:, a:b].mean(axis=1)
                           for a, b in zip(bins[:-1], bins[1:])], axis=1)
    cepstra = dct(np.log(band_power + 1e-10), norm="ortho", axis=1)[:, 1:13]
    vector = np.r_[cepstra.mean(axis=0), cepstra.std(axis=0)]
    if not np.isfinite(vector).all():
        raise ValueError("Invalid spectral features")
    return vector, float(np.median(pitch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in sorted(args.corpus.glob("*.wav")):
        groups[path.stem.split("_")[0]].append(path)
    if len(groups) < 2 or min(map(len, groups.values())) < 14:
        parser.error("Need at least two speakers with 14 WAV files each")

    rng = np.random.default_rng(401)
    enrollment, probes = {}, []
    for speaker, files in sorted(groups.items()):
        selected = rng.choice(len(files), 14, replace=False)
        enrollment[speaker] = np.stack([features(read_audio(files[i]))[0] for i in selected[:8]])
        probes.extend((speaker, files[i]) for i in selected[8:])

    speakers = list(enrollment)
    scale = np.maximum(np.concatenate(list(enrollment.values())).std(axis=0), 1e-6)
    centers = np.stack([enrollment[s].mean(axis=0) for s in speakers]) / scale
    print(f"{len(speakers)} speakers, {8 * len(speakers)} enrollment files, {len(probes)} probes")
    results = defaultdict(list)
    for speaker, path in probes:
        audio = read_audio(path)
        dry_vector, dry_pitch = features(audio)
        for name in ("Dry", *PRESETS):
            vector, pitch = ((dry_vector, dry_pitch) if name == "Dry"
                             else features(render(audio, name)))
            index = np.argmin(np.linalg.norm(centers - vector / scale, axis=1))
            results[name].append((speakers[index] == speaker, pitch / dry_pitch, pitch))
    print("Condition  correct/total  median paired F0 ratio  median output F0 (Hz)")
    for name, rows in results.items():
        hits, ratios, pitches = np.array(rows).T
        print(f"{name:10s} {int(hits.sum()):3d}/{len(rows):<3d} {np.median(ratios):21.3f}"
              f" {np.median(pitches):22.1f}")


if __name__ == "__main__":
    main()
