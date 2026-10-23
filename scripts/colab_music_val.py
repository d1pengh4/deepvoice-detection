"""Colab GPU music-weight validation (Dacon 236749).

Reproduces v3's exact MUSIC_FAKE ensemble on a labelled music set and sweeps the fusion
weights to find the optimum — turning v3's guessed 0.25/0.45/0.30 into a measurement.

Real music  = GTZAN (marsyas/gtzan).           label 0
Fake music  = MusicGen-generated clips (GPU).   label 1

Per clip (exactly like submit script): demucs separate -> voice/music stems; then
  dfa   = DF-Arena(music_stem)          (baseline music detector)
  sfull = SONICS(voice+music full mix)  (SONICS in-distribution)
  sstem = SONICS(music_stem)            (targets music component)
Sweep music_fake = a*dfa + b*sfull + c*sstem over a grid, report MUSIC-EER for each,
and for the pure/simple blends. Writes /content/music_val_result.json.
"""
import os, sys, json, time, glob, random, traceback, itertools
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

RESULT = "/content/music_val_result.json"
STATE = {"stage": "start", "t0": time.time()}
DF_ARENA_REPO = "Speech-Arena-2025/DF_Arena_1B_V_1"
SONICS_DIR = "/content/msonics/model_sonics"
SONICS_PKG = "/content/msonics/sonics_pkg"
N_PER_CLASS = 80
SR = 16000
SEG = 64600
SONICS_N = 80000
MUSICGEN_SECS = 6


def save(**kw):
    STATE.update(kw); STATE["elapsed"] = round(time.time() - STATE["t0"], 1)
    with open(RESULT, "w") as f:
        json.dump(STATE, f, indent=2, default=str)


def eer(scores, labels):
    import numpy as np
    from sklearn.metrics import roc_curve
    labels = np.asarray(labels); scores = np.asarray(scores)
    if len(labels) < 2 or labels.min() == labels.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def segs(w):
    import numpy as np
    if len(w) <= SEG:
        return [np.tile(w, SEG // max(1, len(w)) + 1)[:SEG].astype("float32")]
    return [w[s:s+SEG].astype("float32") for s in range(0, len(w)-SEG+1, 48000)] or [w[:SEG].astype("float32")]


def son_segs(w):
    import numpy as np
    if len(w) <= SONICS_N:
        return [np.tile(w, SONICS_N // max(1, len(w)) + 1)[:SONICS_N].astype("float32")]
    return [w[s:s+SONICS_N].astype("float32") for s in range(0, len(w)-SONICS_N+1, SONICS_N)] + [w[-SONICS_N:].astype("float32")]


def main():
    import numpy as np, torch
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    save(stage="start", device=DEV)
    from huggingface_hub import snapshot_download

    import librosa
    # ---------- FAKE music via MusicGen (cached to disk so re-runs skip regeneration) ----------
    FCACHE = "/content/fake_cache.npy"
    if os.path.exists(FCACHE):
        save(stage="musicgen_cached")
        fake_wavs = [a for a in np.load(FCACHE, allow_pickle=True)]
    else:
        save(stage="musicgen_load")
        from transformers import MusicgenForConditionalGeneration, AutoProcessor
        mg = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small").to(DEV).eval()
        proc = AutoProcessor.from_pretrained("facebook/musicgen-small")
        mg_sr = mg.config.audio_encoder.sampling_rate
        prompts = ["upbeat pop with catchy melody", "smooth jazz saxophone", "epic orchestral film score",
                   "lo-fi hip hop chill beat", "energetic rock guitar riff", "deep house electronic dance",
                   "acoustic folk guitar", "classical piano sonata", "reggae groove bassline",
                   "country music with banjo", "ambient synth pad soundscape", "funky disco groove",
                   "heavy metal distorted guitar", "latin salsa brass", "blues guitar shuffle", "techno club beat"]
        fake_wavs = []
        max_tok = int(MUSICGEN_SECS * 50)
        save(stage="musicgen_gen", target=N_PER_CLASS)
        while len(fake_wavs) < N_PER_CLASS:
            batch = [prompts[len(fake_wavs) % len(prompts)]]
            inp = proc(text=batch, padding=True, return_tensors="pt").to(DEV)
            with torch.inference_mode():
                aud = mg.generate(**inp, do_sample=True, max_new_tokens=max_tok)
            a = librosa.resample(aud[0, 0].float().cpu().numpy(), orig_sr=mg_sr, target_sr=SR).astype("float32")
            fake_wavs.append(a)
            if len(fake_wavs) % 10 == 0:
                save(stage="musicgen_gen", prog=f"{len(fake_wavs)}/{N_PER_CLASS}")
        np.save(FCACHE, np.array(fake_wavs, dtype=object), allow_pickle=True)
        del mg; torch.cuda.empty_cache()

    # ---------- REAL music via GTZAN (parquet mirror, no dataset script) ----------
    save(stage="gtzan_load")
    from datasets import load_dataset
    gt = load_dataset("sanchit-gandhi/gtzan", split="train")
    idx = list(range(len(gt))); random.seed(0); random.shuffle(idx)
    real_wavs = []
    for j in idx:
        if len(real_wavs) >= N_PER_CLASS:
            break
        a = gt[j]["audio"]; arr = np.asarray(a["array"], dtype="float32"); srr = a["sampling_rate"]
        if srr != SR:
            arr = librosa.resample(arr, orig_sr=srr, target_sr=SR).astype("float32")
        real_wavs.append(arr)
    save(stage="data_ready", n_real=len(real_wavs), n_fake=len(fake_wavs))

    wavs = real_wavs + fake_wavs
    labels = [0]*len(real_wavs) + [1]*len(fake_wavs)

    # ---------- demucs ----------
    save(stage="load_demucs")
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    dem = get_model("htdemucs"); dem.to(DEV).eval()
    import torchaudio

    def separate(wav16):
        # resample 16k mono -> demucs sr stereo
        w = torch.from_numpy(wav16).float()
        w = torchaudio.functional.resample(w, SR, dem.samplerate)
        wf = w.unsqueeze(0).repeat(dem.audio_channels, 1)
        mean = wf.mean(); std = wf.std()
        if float(std) < 1e-8:
            z = np.zeros(len(wav16), dtype="float32"); return z, z.copy()
        wf = (wf - mean) / std
        with torch.inference_mode():
            src = apply_model(dem, wf[None].to(DEV), shifts=0, split=True, overlap=0.25, progress=False)[0]
        src = src * std + mean
        vi = dem.sources.index("vocals")
        voice = src[vi].mean(0, keepdim=True)
        music = torch.stack([src[k] for k, n in enumerate(dem.sources) if n != "vocals"]).sum(0).mean(0, keepdim=True)
        voice = torchaudio.functional.resample(voice, dem.samplerate, SR)[0].cpu().numpy().astype("float32")
        music = torchaudio.functional.resample(music, dem.samplerate, SR)[0].cpu().numpy().astype("float32")
        return voice, music

    # ---------- DF-Arena ----------
    save(stage="load_df_arena")
    dfa_dir = snapshot_download(DF_ARENA_REPO)
    from transformers import AutoModel
    cwd = os.getcwd(); os.chdir(dfa_dir)
    try:
        dfa = AutoModel.from_pretrained(dfa_dir, trust_remote_code=True, local_files_only=True,
                                        low_cpu_mem_usage=True).eval().to(DEV)
    finally:
        os.chdir(cwd)
    fake_idx = int(dfa.config.label2id["spoof"])

    def df_score(music_audio):
        if np.sqrt(np.mean(music_audio.astype("float64")**2)+1e-12) < 1e-5:
            return 0.0
        ss = []
        for s in segs(music_audio):
            x = torch.from_numpy(s).to(DEV)
            with torch.inference_mode():
                lg = dfa(input_values=x)["logits"]
            ss.append(float(torch.softmax(lg.float(), -1)[0, fake_idx]))
        return max(ss)

    # ---------- SONICS ----------
    save(stage="load_sonics")
    sys.path.insert(0, SONICS_PKG)
    from sonics import HFAudioClassifier
    son = HFAudioClassifier.from_pretrained(SONICS_DIR).to(DEV).eval()

    def son_score(audio):
        if np.sqrt(np.mean(audio.astype("float64")**2)+1e-12) < 1e-5:
            return 0.0
        ss = []
        for s in son_segs(audio):
            x = torch.from_numpy(s).unsqueeze(0).to(DEV)
            with torch.inference_mode():
                ss.append(float(torch.sigmoid(son(x).float()).mean()))
        return float(np.mean(ss))

    # ---------- score all ----------
    save(stage="scoring", n=len(wavs))
    DFA, SFULL, SSTEM = [], [], []
    for i, w in enumerate(wavs):
        voice, music = separate(w)
        full = voice + music
        DFA.append(df_score(music)); SFULL.append(son_score(full)); SSTEM.append(son_score(music))
        if i % 10 == 0:
            save(stage="scoring", prog=f"{i}/{len(wavs)}",
                 eer_dfa=round(eer(DFA, labels[:len(DFA)]), 4),
                 eer_sfull=round(eer(SFULL, labels[:len(SFULL)]), 4),
                 eer_sstem=round(eer(SSTEM, labels[:len(SSTEM)]), 4))
    DFA, SFULL, SSTEM = map(lambda x: np.asarray(x), (DFA, SFULL, SSTEM))

    # individual
    res = {"EER_DFA_only": round(eer(DFA, labels), 4),
           "EER_SONICS_fullmix": round(eer(SFULL, labels), 4),
           "EER_SONICS_stem": round(eer(SSTEM, labels), 4),
           "EER_v3_weights(0.25/0.45/0.30)": round(eer(0.25*DFA+0.45*SFULL+0.30*SSTEM, labels), 4)}
    # grid sweep a+b+c=1 in steps of 0.1
    best = (None, 9.9)
    grid = {}
    for a in [x/10 for x in range(0, 11)]:
        for b in [x/10 for x in range(0, 11-int(a*10))]:
            c = round(1 - a - b, 4)
            if c < 0: continue
            e = eer(a*DFA + b*SFULL + c*SSTEM, labels)
            grid[f"dfa{a:.1f}_sfull{b:.1f}_sstem{c:.1f}"] = round(e, 4)
            if e < best[1]:
                best = (f"dfa={a:.1f} sfull={b:.1f} sstem={c:.1f}", round(e, 4))
    # top-8 configs
    top = dict(sorted(grid.items(), key=lambda kv: kv[1])[:8])
    save(stage="DONE", **res, BEST=f"{best[0]} -> EER {best[1]}", TOP8=top)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        save(stage="ERROR", err=str(e)[:300], tb=traceback.format_exc()[-1800:]); raise
