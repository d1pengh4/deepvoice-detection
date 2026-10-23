"""Resynthesis fake-music families for multi-generator LOFO on the music axis.

Pass REAL music through a neural codec / vocoder -> the content is identical, only the
generative (codec) artefact differs. This is a strong bias-control family and a DISTINCT
artefact class from the diffusion/AR families already collected (musicgen / audioldm1&2 /
stableaudio / riffusion):

  - encodec_music : Meta EnCodec 24 kHz RVQ neural codec (transformers, ungated, low risk)
  - dac_music     : Descript Audio Codec (best-effort; pip descript-audio-codec)

Real source = SAME ungated dataset as the real-music negatives (lewtun/music_genres),
segmented + post-processed IDENTICALLY (mono 16 kHz, 4.0 s, drop silence, peak-norm 0.97,
NO added codec/noise beyond the resynthesis itself). => the codec artefact is the ONLY
fake signature (matched-distribution bias control).

  colab upload -s music-genA scripts/colab_resynth_music_batch.py /content/resynth_batch.py
  echo 'cd /content && HF_TOKEN=... N=150 nohup python -u resynth_batch.py > resynth.log 2>&1 &' \
      | colab console -s music-genA

Writes: /content/encodec_music_out/*.wav (+manifest), /content/dac_music_out/*.wav, result.json.
"""
import os, json, time, csv, gc
from pathlib import Path
import numpy as np

SR = 16000
FIELDS = ["path", "label", "has_voice", "has_music", "voice_fake", "music_fake",
          "source", "generator", "orig_id", "lang", "sr", "dur", "codec", "split", "notes"]

N          = int(os.environ.get("N", "150"))           # per family
DUR_S      = float(os.environ.get("DUR_S", "4.0"))
PER_TRACK  = int(os.environ.get("PER_TRACK", "2"))
SEG        = int(DUR_S * SR)
DATASETS   = os.environ.get("REAL_DATASETS", "lewtun/music_genres,marsyas/gtzan").split(",")
EC_BW      = float(os.environ.get("EC_BANDWIDTH", "3.0"))   # kbps; lower = stronger artefact
SPLIT_TAG  = os.environ.get("SPLIT", "train")
TRACK_OFF  = int(os.environ.get("TRACK_OFFSET", "0"))   # skip first K source tracks (resume/expansion without dupes)
NAME_OFF   = int(os.environ.get("NAME_OFFSET", "0"))    # output filename index offset (avoid collision with prior batches)
DO_DAC     = os.environ.get("DO_DAC", "1") == "1"

RESULT = Path("/content/resynth_result.json")
state = {"stage": "start", "n_target": N, "encodec_done": 0, "dac_done": 0,
         "dac_available": None, "failures": 0}


def save():
    RESULT.write_text(json.dumps(state, indent=2))


def log(msg):
    print(msg, flush=True)
    state["stage"] = msg
    save()


def find_audio_col(ds):
    from datasets import Audio
    for name, feat in ds.features.items():
        if isinstance(feat, Audio):
            return name
    return "audio" if "audio" in ds.features else None


def load_real_segments(n_needed):
    """Yield (orig_id, wav16k_mono_4s_segment) real music segments, up to n_needed."""
    from datasets import load_dataset, Audio
    import librosa
    ds = col = did = None
    for cand in DATASETS:
        cand = cand.strip()
        for split in ("train", "test", "validation", "all"):
            try:
                log(f"trying dataset {cand} split={split}")
                d = load_dataset(cand, split=split, trust_remote_code=True)
                c = find_audio_col(d)
                if c is None:
                    continue
                d = d.cast_column(c, Audio(sampling_rate=SR))
                ds, col, did = d, c, cand
                log(f"  OK {cand}/{split}: {len(d)} tracks, col='{c}'")
                break
            except Exception as e:
                log(f"  failed {cand}/{split}: {str(e)[:70]}")
        if ds is not None:
            break
    if ds is None:
        raise RuntimeError("no working real-music dataset")
    state["source"] = did; save()
    out = []
    for ti in range(TRACK_OFF, len(ds)):
        if len(out) >= n_needed:
            break
        try:
            a = ds[ti][col]
            wav = np.asarray(a["array"], dtype=np.float32)
            sr = int(a["sampling_rate"])
        except Exception:
            continue
        if sr != SR and wav.size:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
        if wav.ndim > 1:
            wav = wav.mean(-1) if wav.shape[-1] <= 2 else wav.mean(0)
        taken = 0
        for start in range(0, len(wav) - SEG + 1, SEG):
            if len(out) >= n_needed or taken >= PER_TRACK:
                break
            seg = wav[start:start + SEG]
            peak = float(np.abs(seg).max()) + 1e-9
            rms = float(np.sqrt(np.mean(seg ** 2)))
            if not np.isfinite(seg).all() or peak < 1e-4 or rms < 1e-5:
                continue
            out.append((f"{did.replace('/','_')}_{ti}_{start//SEG}", seg.astype(np.float32)))
            taken += 1
    log(f"collected {len(out)} real 4s segments from {did}")
    return out


def _resample(wav, sr_in, sr_out):
    if sr_in == sr_out:
        return wav
    import librosa
    return librosa.resample(wav, orig_sr=sr_in, target_sr=sr_out).astype(np.float32)


def _finalize_and_write(y, orig_wav_len, out_dir, name, generator, orig_id, notes):
    import soundfile as sf
    y = np.asarray(y, dtype=np.float32)
    if len(y) >= orig_wav_len:
        y = y[:orig_wav_len]
    else:
        y = np.pad(y, (0, orig_wav_len - len(y)))
    peak = float(np.abs(y).max()) + 1e-9
    rms = float(np.sqrt(np.mean(y ** 2)))
    if not np.isfinite(y).all() or peak < 1e-4 or rms < 1e-5:
        return None
    w = (y / peak * 0.97).astype(np.float32)
    fp = out_dir / f"{name}.wav"
    sf.write(fp, w, SR)
    r = {k: "" for k in FIELDS}
    r.update(path=str(fp), label=1, has_voice=0, has_music=1, voice_fake="",
             music_fake=1, source="generated", generator=generator, orig_id=orig_id,
             lang="none", sr=SR, dur=round(len(w) / SR, 2), codec="", split=SPLIT_TAG,
             notes=notes)
    return r


def run_encodec(segments):
    import torch
    from transformers import EncodecModel, AutoProcessor
    out_dir = Path("/content/encodec_music_out"); out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hf_id = "facebook/encodec_24khz"
    log(f"loading {hf_id} on {dev} (bw={EC_BW}kbps)")
    model = EncodecModel.from_pretrained(hf_id).to(dev).eval()
    proc = AutoProcessor.from_pretrained(hf_id)
    csr = proc.sampling_rate  # 24000
    rows = []
    for i, (oid, seg) in enumerate(segments):
        try:
            x = _resample(seg, SR, csr)
            inp = proc(raw_audio=x, sampling_rate=csr, return_tensors="pt")
            iv = inp["input_values"].to(dev)
            pm = inp.get("padding_mask")
            pm = pm.to(dev) if pm is not None else None
            with torch.no_grad():
                enc = model.encode(iv, pm, bandwidth=EC_BW)
                dec = model.decode(enc.audio_codes, enc.audio_scales, pm)[0]
            y = dec.squeeze().detach().cpu().numpy().astype(np.float32)
            y = _resample(y, csr, SR)
        except Exception as e:
            state["failures"] += 1
            log(f"encodec@{i} failed: {str(e)[:70]}")
            continue
        r = _finalize_and_write(y, len(seg), out_dir, f"encodec_{i+NAME_OFF:05d}",
                                "encodec_music", oid, f"resynth_encodec_bw{EC_BW}|{hf_id}")
        if r is not None:
            rows.append(r)
        state["encodec_done"] = len(rows)
        if i % 25 == 0:
            log(f"encodec {len(rows)}/{len(segments)}")
        save()
    _write_manifest(out_dir / "manifest_encodec_music.csv", rows)
    del model; gc.collect()
    try:
        import torch as _t; _t.cuda.empty_cache()
    except Exception:
        pass
    return len(rows)


def run_dac(segments):
    """Best-effort Descript Audio Codec resynthesis (distinct RVQ codec family)."""
    try:
        import dac
        from audiotools import AudioSignal
        import torch
    except Exception as e:
        state["dac_available"] = False
        log(f"DAC unavailable (import): {str(e)[:80]}; skip")
        return 0
    state["dac_available"] = True
    out_dir = Path("/content/dac_music_out"); out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = dac.DAC.load(dac.utils.download(model_type="16khz")).to(dev).eval()
    except Exception as e:
        log(f"DAC load failed: {str(e)[:80]}; skip")
        return 0
    csr = 16000
    rows = []
    for i, (oid, seg) in enumerate(segments):
        try:
            sig = AudioSignal(seg.astype(np.float32), csr)
            sig.to(dev)
            with torch.no_grad():
                z = model.preprocess(sig.audio_data, sig.sample_rate)
                zq, *_ = model.encode(z)
                y = model.decode(zq)
            y = y.squeeze().detach().cpu().numpy().astype(np.float32)
        except Exception as e:
            state["failures"] += 1
            log(f"dac@{i} failed: {str(e)[:70]}")
            continue
        r = _finalize_and_write(y, len(seg), out_dir, f"dac_{i+NAME_OFF:05d}",
                                "dac_music", oid, "resynth_dac_16khz")
        if r is not None:
            rows.append(r)
        state["dac_done"] = len(rows)
        if i % 25 == 0:
            log(f"dac {len(rows)}/{len(segments)}")
        save()
    _write_manifest(out_dir / "manifest_dac_music.csv", rows)
    return len(rows)


def _write_manifest(mpath, rows):
    with open(mpath, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)


def main():
    save()
    segments = load_real_segments(N)
    ec = run_encodec(segments)
    log(f"ENCODEC done: {ec} clips")
    dc = 0
    if DO_DAC:
        dc = run_dac(segments)
        log(f"DAC done: {dc} clips")
    state["stage"] = "done"; save()
    print(f"RESYNTH BATCH DONE: encodec={ec} dac={dc} (failures={state['failures']})", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        state["stage"] = "fatal"; state["error"] = str(e)[:200]; save(); raise
