"""v5 training (L4/Colab Pro): the key generalisation experiment for 0.8.

Adds a genuine TTS artefact family (VITS/MMS-TTS) alongside codec/vocoder resynthesis,
then does **generator-family leave-one-out**: hold out an ENTIRE family and measure
whether a model trained on the others still detects it. This directly tests the thing
the competition rewards (unseen generators) — the way DF-Arena must generalise.

Families:
  resynth: encodec(6k), encodec(3k), griffinlim   (codec / vocoder round-trips, matched pairs)
  tts:     vits (MMS-TTS from the real clip's transcript — content-matched, synthetic voice)
  music:   musicgen (fake) vs gtzan (real)

Held out (val, unseen): the ENTIRE `vits` family + `griffinlim` + 30% of reals + 30% musicgen.
Reports per-generator EER so we can see cross-family transfer (codec-trained -> unseen TTS).

Writes /content/dvf5/result.json incrementally. Trains the light 5-output heads on cached
XLS-R + WavLM (+ MERT) features (seconds/epoch).
"""
import os, sys, json, time
sys.path.insert(0, "/content")
import numpy as np, torch, soundfile as sf, librosa
from pathlib import Path

DEV = "cuda"; SR = 16000
N_SPEECH = int(os.environ.get("N_SPEECH", "300"))
N_MUSIC = int(os.environ.get("N_MUSIC", "120"))
N_MIX = int(os.environ.get("N_MIX", "200"))
N_TTS = int(os.environ.get("N_TTS", "150"))
N_MUSICGEN = int(os.environ.get("N_MUSICGEN", "80"))
EPOCHS = int(os.environ.get("EPOCHS", "80"))
MUSIC_BACKBONE = os.environ.get("MUSIC_BACKBONE", "m-a-p/MERT-v1-330M").strip() or None
LANG = os.environ.get("LANG_CODE", "ko")
WORK = Path("/content/dvf5"); WORK.mkdir(parents=True, exist_ok=True)
RESULT = WORK / "result.json"; state = {"stage": "start", "epochs": []}
def save(): RESULT.write_text(json.dumps(state, default=str))
def log(m): print(m, flush=True); state["stage"] = m; save()
save()
for d in ("speech", "music", "tts"): (WORK / d).mkdir(exist_ok=True)


def grab_speech(n):
    """fleurs: keep (wav, transcript)."""
    from datasets import load_dataset
    ds = load_dataset("google/fleurs", f"{LANG}_kr" if LANG == "ko" else "en_us",
                      split="train", streaming=True, trust_remote_code=True)
    wavs, texts = [], []
    for ex in ds:
        a = ex.get("audio"); t = ex.get("transcription") or ex.get("raw_transcription") or ""
        if a is None: continue
        w = np.asarray(a["array"], dtype=np.float32)
        if w.ndim > 1: w = w.mean(-1)
        if a["sampling_rate"] != SR: w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
        if len(w) < SR * 1.5: continue
        wavs.append(w[: SR * 6]); texts.append(t)
        if len(wavs) >= n: break
    return wavs, texts


def grab_music(n):
    from datasets import load_dataset
    for name in ("sanchit-gandhi/gtzan", "lewtun/music_genres"):
        try:
            ds = load_dataset(name, split="train", streaming=True); out = []
            for ex in ds:
                a = ex.get("audio")
                if a is None: continue
                w = np.asarray(a["array"], dtype=np.float32)
                if w.ndim > 1: w = w.mean(-1)
                if a["sampling_rate"] != SR: w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
                if len(w) < SR * 1.5: continue
                out.append(w[: SR * 6])
                if len(out) >= n: break
            if out: log(f"music {name} -> {len(out)}"); return out
        except Exception as e:
            log(f"music {name} failed: {str(e)[:50]}")
    return []


def main():
    log("loading corpora")
    speech, texts = grab_speech(N_SPEECH); log(f"speech {len(speech)}")
    music = grab_music(N_MUSIC)
    sp = [str(WORK/"speech"/f"s_{i:05d}.wav") for i in range(len(speech))]
    for p, w in zip(sp, speech): sf.write(p, w, SR)
    mu = [str(WORK/"music"/f"m_{i:05d}.wav") for i in range(len(music))]
    for p, w in zip(mu, music): sf.write(p, w, SR)

    # ---- resynth matched-pair fakes + mixes ----
    from src.data.resynth import EncodecResynth, GriffinLimResynth
    from src.data.build_dataset import build
    log("building resynth dataset")
    gens = {"encodec6": EncodecResynth(device=DEV, bandwidth=6.0),
            "encodec3": EncodecResynth(device=DEV, bandwidth=3.0),
            "griffinlim": GriffinLimResynth(n_iter=16)}
    manifest = build(real_voice=sp, real_music=mu, generators=gens, out_dir=str(WORK/"gen"),
                     lang=LANG, n_mix=N_MIX if mu else 0)
    import pandas as pd
    df = pd.read_csv(manifest).reset_index(drop=True)

    # ---- TTS family (VITS from transcripts) ----
    if N_TTS > 0:
        log("generating TTS (vits) fakes")
        try:
            from src.data.tts_gen import synth_from_transcripts
            pairs = synth_from_transcripts(texts, lang=LANG, device=DEV, limit=N_TTS)
            rows = []
            for k, (ti, w) in enumerate(pairs):
                p = str(WORK/"tts"/f"tts_{k:05d}.wav"); sf.write(p, w, SR)
                rows.append(dict(path=p, label=1, has_voice=1, has_music=0, voice_fake=1,
                                 music_fake="", source="generated", generator="vits",
                                 orig_id=f"s_{ti:05d}", lang=LANG, sr=SR, dur=len(w)/SR,
                                 codec="", split="", notes="tts"))
            if rows:
                df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
                log(f"added {len(rows)} vits TTS fakes")
        except Exception as e:
            state["tts_error"] = str(e)[:150]; save(); log(f"tts skipped: {str(e)[:80]}")

    # ---- AI music (musicgen) ----
    if N_MUSICGEN > 0 and mu:
        log("generating musicgen fakes")
        try:
            from src.data.music_gen import MusicGenerator
            mg = MusicGenerator(device=DEV, dur_s=5.0); clips = mg.generate(N_MUSICGEN, batch=8)
            del mg; torch.cuda.empty_cache()
            rows = [dict(path=str(WORK/"music"/f"mg_{i:05d}.wav"), label=1, has_voice=0, has_music=1,
                         voice_fake="", music_fake=1, source="generated", generator="musicgen",
                         orig_id=f"mg_{i:05d}", lang="none", sr=SR, dur=5.0, codec="", split="", notes="ai_music")
                    for i in range(len(clips))]
            for r, w in zip(rows, clips): sf.write(r["path"], w, SR)
            df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
            log(f"added {len(rows)} musicgen")
        except Exception as e:
            state["musicgen_error"] = str(e)[:150]; save(); log(f"musicgen skipped: {str(e)[:80]}")

    log(f"rows {len(df)} | generators {sorted(df['generator'].astype(str).unique())}")

    # ---- feature extraction (heterogeneous backbones) ----
    from src.features import cache_features
    from src.dataset import load_audio
    SPEECH_BACKBONES = ["facebook/wav2vec2-xls-r-300m", "microsoft/wavlm-base-plus"]
    wavs = [load_audio(p) for p in df["path"]]
    sp_feats = []
    for bb in SPEECH_BACKBONES:
        log(f"features {bb}")
        sp_feats.append(torch.from_numpy(cache_features(bb, wavs, DEV, 16000)).to(DEV))
    mu_feat = None
    if MUSIC_BACKBONE:
        try:
            log(f"features {MUSIC_BACKBONE}")
            mu_feat = torch.from_numpy(cache_features(MUSIC_BACKBONE, wavs, DEV, 24000)).to(DEV)
        except Exception as e:
            state["music_feat_error"] = str(e)[:150]; save(); log(f"music feat failed: {str(e)[:60]}")
    state["speech_backbones"] = SPEECH_BACKBONES; save()

    # ---- targets ----
    def col(name, default=0):
        return pd.to_numeric(df[name], errors="coerce").fillna(default).to_numpy()
    file_fake = torch.tensor(col("label"), dtype=torch.long, device=DEV)
    has_v = col("has_voice"); has_m = col("has_music")
    vfake = torch.tensor(col("voice_fake"), dtype=torch.long, device=DEV)
    mfake = torch.tensor(col("music_fake"), dtype=torch.long, device=DEV)
    vpres = torch.tensor(has_v, dtype=torch.long, device=DEV); mpres = torch.tensor(has_m, dtype=torch.long, device=DEV)
    vmask = torch.tensor((has_v == 1) & df["voice_fake"].notna().to_numpy(), device=DEV)
    mmask = torch.tensor((has_m == 1) & df["music_fake"].notna().to_numpy(), device=DEV)

    # ---- generator-family LOO: hold out ENTIRE vits (unseen TTS) + griffinlim + 30% real/musicgen
    rng = np.random.default_rng(0)
    gen = df["generator"].astype(str).to_numpy()
    is_hold = np.isin(gen, ["vits", "griffinlim"])
    real_idx = np.where(df["label"].to_numpy() == 0)[0]
    val_real = rng.choice(real_idx, size=max(1, int(0.3 * len(real_idx))), replace=False)
    mg_idx = np.where(gen == "musicgen")[0]
    mg_val = rng.choice(mg_idx, size=max(1, int(0.3 * len(mg_idx))), replace=False) if len(mg_idx) else np.array([], int)
    val_mask = is_hold.copy(); val_mask[val_real] = True; val_mask[mg_val] = True
    tr_i = torch.tensor(np.where(~val_mask)[0], device=DEV); va_i = torch.tensor(np.where(val_mask)[0], device=DEV)
    log(f"train {len(tr_i)} | val {len(va_i)} (held-out families: vits, griffinlim)")

    from src.model_fast import FastMultiTask
    from src.train import component_metrics, summarize
    speech_specs = [(f.shape[1], f.shape[2]) for f in sp_feats]
    music_spec = (mu_feat.shape[1], mu_feat.shape[2]) if mu_feat is not None else None
    model = FastMultiTask(speech_specs=speech_specs, hid=256, music_spec=music_spec, dropout=0.3).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)

    def batch_targets(idx):
        return {"file_fake": file_fake[idx], "voice_fake": vfake[idx], "voice_fake_mask": vmask[idx],
                "music_fake": mfake[idx], "music_fake_mask": mmask[idx],
                "voice_present": vpres[idx], "music_present": mpres[idx]}

    def feats(idx):
        return [f[idx] for f in sp_feats], (mu_feat[idx] if mu_feat is not None else None)

    def per_gen_eer(idx_np):
        """VOICE-EER restricted to each held-out generator family vs the val reals."""
        from sklearn.metrics import roc_curve
        with torch.no_grad():
            spx, mux = feats(torch.tensor(idx_np, device=DEV))
            out = model.predict(spx, mux)
        vf = out["voice_fake"].cpu().numpy()
        lab = df["label"].to_numpy()[idx_np]; g = gen[idx_np]
        res = {}
        real_scores = vf[lab == 0]
        for fam in ("vits", "griffinlim"):
            fs = vf[(lab == 1) & (g == fam)]
            if len(fs) and len(real_scores):
                s = np.concatenate([real_scores, fs]); y = np.r_[np.zeros(len(real_scores)), np.ones(len(fs))]
                fpr, tpr, _ = roc_curve(y, s); fnr = 1 - tpr
                i = int(np.nanargmin(np.abs(fnr - fpr))); res[f"VOICE_EER_{fam}"] = round(float((fpr[i]+fnr[i])/2), 4)
        return res

    log("training")
    B = 64; n = len(tr_i)
    for ep in range(EPOCHS):
        model.train(); perm = tr_i[torch.randperm(n, device=DEV)]
        for j in range(0, n, B):
            bi = perm[j:j+B]
            spx, mux = feats(bi)
            out = model(spx, mux, batch_targets(bi)); loss = out["loss"]
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 0 or ep == EPOCHS - 1:
            model.eval()
            va = va_i.cpu().numpy()
            m = per_gen_eer(va)
            m["epoch"] = ep; m["loss"] = round(float(loss), 4)
            state["epochs"].append(m); save()
            log(f"ep{ep} {m}")

    # save trainable heads only (small) for the ensemble submission
    ck = {"model": model.state_dict(), "speech_specs": speech_specs, "music_spec": music_spec,
          "hid": 256, "speech_backbones": SPEECH_BACKBONES, "music_backbone": MUSIC_BACKBONE}
    torch.save(ck, WORK / "heads_v5.pt")
    state["final"] = state["epochs"][-1] if state["epochs"] else {}
    log("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        state["stage"] = "ERROR"; state["err"] = str(e)[:300]; state["tb"] = traceback.format_exc()[-1800:]; save(); raise
