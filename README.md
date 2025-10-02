# Image ↔ Audio (30s Musical Edition)

Convert images to **up to 30‑second** WAV audio using **pentatonic notes + harmonics + ADSR + light vibrato**, and convert 10–30s WAV audio back to a **600×600** image using a **30×30 tile raster** (**top→bottom, then left→right**).

## Quickstart (local)
```bash
pip install -r requirements.txt
streamlit run img-audio-converter-app.py
```

## Deploy on Streamlit Community Cloud
1. Create a **public** GitHub repo and upload:
   - `img-audio-converter-app.py`
   - `requirements.txt`
2. On Streamlit Cloud: **New app** → select your repo/branch.
3. **Main file**: `img-audio-converter-app.py`
4. Deploy.

## Files
- `img-audio-converter-app.py` — Streamlit app
- `requirements.txt` — dependencies (streamlit, pillow, numpy)

## Notes
- Input audio must be WAV (16‑bit PCM). Convert with:
  ```bash
  ffmpeg -i in.mp3 -ar 44100 -ac 1 out.wav
  ```
- Duration is capped at 30s; shorter audio is zero‑padded, longer is trimmed.
- The musical mapping uses a pentatonic scale and basic additive synthesis for instrument‑like timbre.
