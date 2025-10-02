"""
Image↔Audio Converter (Streamlit) — 30s Musical Edition

- Image → Audio (up to 30s): pentatonic scale notes, harmonics, ADSR, light vibrato.
- Audio → Image (600×600): builds a 30×30 tile raster (top→bottom, then left→right).

Run locally:
  pip install -r requirements.txt
  streamlit run img-audio-converter-app.py
"""

import io
import wave
from typing import Tuple

import numpy as np
from PIL import Image
import streamlit as st

# ====== Globals / Config ======
SR = 44100                 # Sample rate
MAX_DURATION = 30.0        # seconds (cap)
IMG_W = IMG_H = 600        # output image size

# Tile grid for higher "definition" and 2D painting order
# 30×30 tiles ⇒ 900 time slices across 30 seconds ⇒ ~33.3 ms per slice
GRID_COLS = 30
GRID_ROWS = 30
TILE_W = IMG_W // GRID_COLS  # 20 px
TILE_H = IMG_H // GRID_ROWS  # 20 px
NUM_SLICES = GRID_COLS * GRID_ROWS

# Derived
SLICE_DUR = MAX_DURATION / NUM_SLICES
SAMPLES_PER_SLICE = int(SR * SLICE_DUR)

# Musical scale (pleasant): C major pentatonic across octaves
PENTA_DEGREES = np.array([0, 2, 4, 7, 9])
BASE_MIDI = 48  # C3


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


# ====== WAV helpers ======
def _read_wav_bytes(wav_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Return mono float32 in [-1,1], sample_rate from a 16-bit PCM WAV file."""
    with wave.open(io.BytesIO(wav_bytes), 'rb') as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        if sampwidth != 2:
            raise ValueError("Only 16-bit PCM WAV supported.")
        pcm = wf.readframes(n_frames)
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels == 2:
        audio = audio.reshape(-1, 2).mean(axis=1)
    return audio, framerate


def _write_wav_bytes(audio: np.ndarray, sample_rate: int = SR) -> bytes:
    audio = np.nan_to_num(audio)
    audio = np.clip(audio, -1.0, 1.0)
    int16 = (audio * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return buf.getvalue()


def _normalize(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    v = np.asarray(v)
    minv, maxv = float(np.min(v)), float(np.max(v))
    if maxv - minv < eps:
        return np.zeros_like(v)
    return (v - minv) / (maxv - minv)


# ====== Image → Audio (instrument‑like) ======
def _adsr(n: int, sr: int, a=0.01, d=0.04, s=0.7, r=0.01) -> np.ndarray:
    """Simple per‑slice ADSR envelope (seconds)."""
    a_n = int(a * sr)
    d_n = int(d * sr)
    r_n = int(r * sr)
    s_n = max(0, n - (a_n + d_n + r_n))
    env = np.zeros(n, dtype=np.float32)
    if a_n > 0:
        env[:a_n] = np.linspace(0, 1, a_n, dtype=np.float32)
    if d_n > 0:
        env[a_n:a_n + d_n] = np.linspace(1, s, d_n, dtype=np.float32)
    if s_n > 0:
        env[a_n + d_n:a_n + d_n + s_n] = s
    if r_n > 0:
        env[a_n + d_n + s_n:] = np.linspace(s, 0, r_n, dtype=np.float32)
    return env


def _harmonic_tone(freq: float, length: int, sr: int, phase: float, timbre: float,
                   vibrato_rate=5.0, vibrato_depth=0.003):
    """Additive tone with 3 harmonics + gentle vibrato. Returns (wave, new_phase)."""
    t = (np.arange(length, dtype=np.float32) / sr)
    vib = 1.0 + vibrato_depth * np.sin(2 * np.pi * vibrato_rate * t)
    w = np.zeros(length, dtype=np.float32)

    # Harmonic mix controlled by timbre (0..1): darker→brighter
    h1 = 1.0
    h2 = 0.4 + 0.4 * timbre
    h3 = 0.2 * timbre
    amps = np.array([h1, h2, h3], dtype=np.float32)
    amps /= (np.sum(amps) + 1e-9)

    ph = phase
    for k, a in enumerate(amps, start=1):
        f_k = freq * k
        phase_inc = 2 * np.pi * f_k * vib / sr
        phi = ph + np.cumsum(phase_inc).astype(np.float32)
        w += a * np.sin(phi)
    ph = (ph + 2 * np.pi * freq * (length / sr)) % (2 * np.pi)
    return w, ph


def _quantize_to_pentatonic(val01: float, octave_span=(0, 4)) -> float:
    """Map 0..1 to a MIDI note in C major pentatonic over several octaves."""
    oct_lo, oct_hi = octave_span
    total_steps = (oct_hi - oct_lo + 1) * len(PENTA_DEGREES)
    idx = int(np.clip(val01 * total_steps, 0, total_steps - 1))
    oct_off = idx // len(PENTA_DEGREES)
    deg = PENTA_DEGREES[idx % len(PENTA_DEGREES)]
    midi = BASE_MIDI + 12 * (oct_lo + oct_off) + deg
    return midi_to_hz(midi)


def image_to_audio(img: Image.Image, duration: float = MAX_DURATION, sr: int = SR) -> np.ndarray:
    """Convert image → up to 30s mono audio using 30×30 tiles (900 slices)."""
    duration = min(duration, MAX_DURATION)

    img = img.convert('RGB').resize((IMG_W, IMG_H), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0  # (600,600,3)

    # Precompute tile features in column‑major (top→bottom, then left→right)
    pitches, amps, timbres = [], [], []

    for cx in range(GRID_COLS):
        x0, x1 = cx * TILE_W, (cx + 1) * TILE_W
        for ry in range(GRID_ROWS):
            y0, y1 = ry * TILE_H, (ry + 1) * TILE_H
            tile = arr[y0:y1, x0:x1, :]
            R = float(np.mean(tile[:, :, 0]))
            G = float(np.mean(tile[:, :, 1]))
            B = float(np.mean(tile[:, :, 2]))
            lum = 0.2126 * R + 0.7152 * G + 0.0722 * B  # perceived luminance
            total = R + G + B + 1e-9
            r_ratio, g_ratio, b_ratio = R / total, G / total, B / total
            hue_proxy = (r_ratio * 0.0 + g_ratio * 0.5 + b_ratio * 1.0)  # 0..1 mapping

            freq = _quantize_to_pentatonic(hue_proxy, octave_span=(0, 4))
            amp = np.sqrt(lum) * 0.9
            timbre = np.clip(b_ratio, 0.0, 1.0)

            pitches.append(freq)
            amps.append(amp)
            timbres.append(timbre)

    pitches = np.array(pitches, dtype=np.float32)
    amps = np.array(amps, dtype=np.float32)
    timbres = np.array(timbres, dtype=np.float32)

    total_samples = int(sr * duration)
    out = np.zeros(total_samples + SAMPLES_PER_SLICE, dtype=np.float32)
    phase = 0.0

    # Smoothing window for crossfade (10 ms)
    xfade = int(0.010 * sr)
    fade_in = np.linspace(0, 1, xfade, dtype=np.float32)
    fade_out = fade_in[::-1]

    for i in range(NUM_SLICES):
        start = i * SAMPLES_PER_SLICE\n        if start >= total_samples:\n            break\n        length = min(SAMPLES_PER_SLICE, total_samples - start)\n\n        tone, phase = _harmonic_tone(pitches[i], length, sr, phase, timbres[i])\n        env = _adsr(length, sr)\n        slice_wave = amps[i] * tone * env\n\n        if i > 0 and xfade > 0:\n            x0 = max(0, start)\n            x1 = min(start + xfade, total_samples)\n            n = max(0, x1 - x0)\n            if n > 0:\n                out[x0:x1] = out[x0:x1] * fade_out[:n] + slice_wave[:n] * fade_in[:n]\n                out[x1:start + length] = slice_wave[n:length]\n            else:\n                out[start:start + length] = slice_wave[:length]\n        else:\n            out[start:start + length] = slice_wave[:length]\n\n    if np.max(np.abs(out)) > 1e-9:\n        out = out / np.max(np.abs(out))\n    return out[:total_samples].astype(np.float32)\n\n\n# ====== Audio → Image (column‑major tiling) ======\ndef audio_to_image(audio: np.ndarray, sr: int) -> Image.Image:\n    \"\"\"Convert up to 30s mono audio → 600×600 RGB via 900 windows and 30×30 tiles.\"\"\"\n    target_len = int(SR * MAX_DURATION)\n\n    # Resample/adjust length\n    if sr != SR:\n        x_old = np.linspace(0, 1, num=audio.shape[0], endpoint=False)\n        x_new = np.linspace(0, 1, num=target_len, endpoint=False)\n        audio = np.interp(x_new, x_old, audio).astype(np.float32)\n    else:\n        if audio.shape[0] < target_len:\n            audio = np.pad(audio, (0, target_len - audio.shape[0]))\n        else:\n            audio = audio[:target_len]\n\n    # Slice exactly NUM_SLICES windows\n    total_needed = NUM_SLICES * SAMPLES_PER_SLICE\n    if audio.shape[0] < total_needed:\n        audio = np.pad(audio, (0, total_needed - audio.shape[0]))\n    else:\n        audio = audio[:total_needed]\n\n    slices = audio.reshape(NUM_SLICES, SAMPLES_PER_SLICE)\n\n    # FFT settings\n    nfft = 2048\n    freqs = np.fft.rfftfreq(nfft, d=1.0 / SR)\n    def band_mask(f_lo, f_hi):\n        return (freqs >= f_lo) & (freqs < f_hi)\n\n    m_low = band_mask(20, 400)\n    m_mid = band_mask(400, 2000)\n    m_high = band_mask(2000, 8000)\n\n    window = np.hanning(SAMPLES_PER_SLICE)\n\n    # Compute RGB per slice\n    R, G, B = [], [], []\n    for sl in slices:\n        x = sl * window\n        X = np.fft.rfft(x, n=nfft)\n        mag = np.abs(X)\n        R.append(float(mag[m_low].mean() if m_low.any() else 0.0))\n        G.append(float(mag[m_mid].mean() if m_mid.any() else 0.0))\n        B.append(float(mag[m_high].mean() if m_high.any() else 0.0))\n\n    R = _normalize(np.array(R))\n    G = _normalize(np.array(G))\n    B = _normalize(np.array(B))\n\n    # Build image by painting tiles in column‑major order\n    img_arr = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)\n\n    idx = 0\n    for cx in range(GRID_COLS):\n        x0, x1 = cx * TILE_W, (cx + 1) * TILE_W\n        for ry in range(GRID_ROWS):\n            y0, y1 = ry * TILE_H, (ry + 1) * TILE_H\n            r = int(R[idx] * 255)\n            g = int(G[idx] * 255)\n            b = int(B[idx] * 255)\n            img_arr[y0:y1, x0:x1, :] = (r, g, b)\n            idx += 1\n            if idx >= NUM_SLICES:\n                break\n\n    return Image.fromarray(img_arr, mode='RGB')\n\n\n# ====== Streamlit UI ======\n\nst.set_page_config(page_title=\"Image ↔ Audio (up to 30s)\", page_icon=\"🎵\", layout=\"centered\")\nst.title(\"🎵 Image ↔ Audio Converter — 30s, Musical Mode\")\nst.caption(\"Images → up to 30s WAV via pentatonic, harmonics, ADSR • Audio → 600×600 via 30×30 tiles (top→bottom, left→right)\")\n\nmode = st.tabs([\"Image → Audio (WAV)\", \"Audio → Image (600×600)\"])\n\nwith mode[0]:\n    st.subheader(\"Image → up to 30s Audio (instrument‑like)\")\n    img_file = st.file_uploader(\"Upload an image\", type=[\"png\", \"jpg\", \"jpeg\", \"webp\"])    \n    duration = st.slider(\"Output duration (seconds)\", min_value=5, max_value=30, value=30, step=5)\n    if img_file is not None:\n        img = Image.open(img_file)\n        st.image(img, caption=\"Input image (resized to 600×600 internally)\", use_column_width=True)\n        if st.button(\"Convert to WAV\"):\n            audio = image_to_audio(img, duration=float(duration), sr=SR)\n            wav_bytes = _write_wav_bytes(audio, sample_rate=SR)\n            st.audio(wav_bytes, format='audio/wav')\n            st.download_button(\"Download WAV\", data=wav_bytes, file_name=\"image_to_audio.wav\", mime=\"audio/wav\")\n        st.info(\"Pitch is quantized to a pentatonic scale; blue boosts brightness (harmonics). Luminance affects loudness.\")\n\nwith mode[1]:\n    st.subheader(\"Audio → 600×600 Image (column‑major raster)\")\n    wav_file = st.file_uploader(\"Upload a WAV (≤30s, 16‑bit PCM preferred)\", type=[\"wav\"])    \n    if wav_file is not None:\n        try:\n            data = wav_file.read()\n            audio, sr = _read_wav_bytes(data)\n            img = audio_to_image(audio, sr)\n            st.image(img, caption=\"Reconstructed image (30×30 tiles; top→bottom, left→right)\", use_column_width=True)\n            buf = io.BytesIO()\n            img.save(buf, format='PNG')\n            st.download_button(\"Download PNG (600×600)\", data=buf.getvalue(), file_name=\"audio_to_image.png\", mime=\"image/png\")\n            st.audio(data, format='audio/wav')\n        except Exception as e:\n            st.error(f\"Could not read WAV: {e}\")\n    st.caption(\"If your source audio is not WAV, convert first: `ffmpeg -i in.mp3 -ar 44100 -ac 1 out.wav`.\")\n