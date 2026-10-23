"""OPTIONAL: fetch Suno-generated music via a third-party API bridge.

HONEST STATUS: Suno has NO official public generation API. This script is an OPTIONAL
bridge to a user-supplied endpoint (e.g. a self-hosted gcui-art/suno-api instance, or a
paid third-party relay). It is NOT a runnable default — it does nothing unless you set:

    SUNO_API_BASE   e.g. https://your-suno-relay.example/api   (required)
    SUNO_API_KEY    bearer token for that relay                (if the relay needs one)

If you cannot provide a Suno endpoint, IGNORE this script: the second held-out AI-music
family is already covered by scripts/colab_stableaudio_batch.py (Stable Audio Open, fully
open + runnable). Suno here would only add a *third* family, not a required one.

The relay is assumed to expose a common suno-api shape:
    POST {BASE}/generate           {"prompt": "...", "make_instrumental": true}  -> {"id" | "clips":[...]}
    GET  {BASE}/feed/{id}          -> [{"audio_url": "...", "status": "complete"}]
Adjust _submit()/_poll() to match your actual relay if it differs.

Output layout + manifest schema match the MusicGen/Stable Audio scripts so it merges via
scripts/build_music_manifest_v2.py. Default SPLIT="val" (held out, unseen family).
"""
import os, sys, json, time, csv
from pathlib import Path

import numpy as np

SR = 16000
FIELDS = ["path", "label", "has_voice", "has_music", "voice_fake", "music_fake",
          "source", "generator", "orig_id", "lang", "sr", "dur", "codec", "split", "notes"]

N_SONGS   = int(os.environ.get("N_SONGS", "100"))
DUR_S     = float(os.environ.get("DUR_S", "4.0"))
SPLIT_TAG = os.environ.get("SPLIT", "val")
API_BASE  = os.environ.get("SUNO_API_BASE", "").rstrip("/")
API_KEY   = os.environ.get("SUNO_API_KEY", "")
POLL_S    = int(os.environ.get("POLL_S", "8"))
POLL_MAX  = int(os.environ.get("POLL_MAX", "40"))

OUT = Path(os.environ.get("OUT_DIR", "/content/suno_out"))
OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / "result.json"
state = {"stage": "start", "n_target": N_SONGS, "done": 0, "failures": 0}


def save():
    RESULT.write_text(json.dumps(state, indent=2))


def log(msg):
    print(msg, flush=True)
    state["stage"] = msg
    save()


GENRES = ["pop", "rock", "electronic", "hip hop", "lo-fi", "jazz", "classical",
          "folk", "reggae", "funk", "ambient", "techno", "k-pop", "r&b", "gugak"]
MOODS = ["upbeat", "melancholic", "dreamy", "dark", "nostalgic", "cheerful",
         "epic", "chill", "romantic"]


def _headers():
    h = {"Content-Type": "application/json"}
    if API_KEY:
        h["Authorization"] = f"Bearer {API_KEY}"
    return h


def _submit(session, prompt):
    r = session.post(f"{API_BASE}/generate",
                     json={"prompt": prompt, "make_instrumental": True, "wait_audio": False},
                     headers=_headers(), timeout=60)
    r.raise_for_status()
    data = r.json()
    # accept a few common response shapes
    if isinstance(data, list):
        return [c.get("id") for c in data if c.get("id")]
    if "clips" in data:
        return [c.get("id") for c in data["clips"] if c.get("id")]
    return [data.get("id")] if data.get("id") else []


def _poll(session, clip_id):
    for _ in range(POLL_MAX):
        r = session.get(f"{API_BASE}/feed/{clip_id}", headers=_headers(), timeout=60)
        r.raise_for_status()
        items = r.json()
        if isinstance(items, dict):
            items = [items]
        for it in items:
            if it.get("status") in ("complete", "streaming") and it.get("audio_url"):
                return it["audio_url"]
        time.sleep(POLL_S)
    return None


def main():
    save()
    if not API_BASE:
        state["stage"] = "no_endpoint"
        state["error"] = ("SUNO_API_BASE not set — Suno has no official API. Use "
                          "colab_stableaudio_batch.py for the second held-out family instead.")
        save()
        print(state["error"], flush=True)
        return

    import requests, io, soundfile as sf, librosa
    session = requests.Session()
    rng = np.random.default_rng(int(os.environ.get("SEED", "0")))
    rows = []
    idx = 0
    while idx < N_SONGS:
        prompt = f"{MOODS[int(rng.integers(len(MOODS)))]} {GENRES[int(rng.integers(len(GENRES)))]} instrumental"
        try:
            ids = _submit(session, prompt)
            for cid in ids:
                if idx >= N_SONGS:
                    break
                url = _poll(session, cid)
                if not url:
                    state["failures"] += 1
                    continue
                audio_bytes = session.get(url, timeout=120).content
                wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(1)
                if sr != SR:
                    wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
                wav = wav[: int(SR * DUR_S)]
                peak = np.abs(wav).max() + 1e-9
                if not np.isfinite(wav).all() or peak < 1e-4 or len(wav) < SR:
                    state["failures"] += 1
                    continue
                wav = (wav / peak * 0.97).astype(np.float32)
                name = f"suno_{idx:05d}"
                fp = OUT / f"{name}.wav"
                sf.write(fp, wav, SR)
                r = {k: "" for k in FIELDS}
                r.update(path=str(fp), label=1, has_voice=0, has_music=1, voice_fake="",
                         music_fake=1, source="generated", generator="suno",
                         orig_id=name, lang="none", sr=SR, dur=round(len(wav) / SR, 2),
                         codec="", split=SPLIT_TAG, notes=f"ai_music_unseen|{prompt}")
                rows.append(r)
                idx += 1
                state["done"] = len(rows)
                save()
        except Exception as e:
            state["failures"] += 1
            log(f"suno req failed ({str(e)[:80]}); continuing")
            time.sleep(2)

    mpath = OUT / "manifest_suno.csv"
    with open(mpath, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    state["stage"] = "done"
    state["manifest"] = str(mpath)
    save()
    print(f"SUNO BATCH DONE: {len(rows)} clips -> {mpath} (failures={state['failures']})", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        state["stage"] = "fatal"
        state["error"] = str(e)[:200]
        save()
        raise
