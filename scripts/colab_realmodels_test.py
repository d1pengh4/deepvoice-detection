"""Stand up the real detection assets on Colab and verify they run + timing.
  - DF-Arena-1B (Speech-Arena-2025/DF_Arena_1B_V_1) -> spoof prob   [VOICE/FILE_FAKE]
  - PANNs Cnn14 -> voice/music presence                             [CPS]
Run in a persistent session:  colab exec -s dv -f scripts/colab_realmodels_test.py
(panns_inference + demucs installed via `colab install -s dv ...` beforehand.)
"""
import time, numpy as np, torch

dev = "cuda"
SR, SEG = 16000, 64600
print("torch", torch.__version__, "cuda", torch.cuda.is_available())

# ---- DF-Arena-1B (XLS-R-1B + Conformer anti-spoofing) ----
try:
    from transformers import AutoModel
    t0 = time.time()
    df = AutoModel.from_pretrained("Speech-Arena-2025/DF_Arena_1B_V_1",
                                   trust_remote_code=True).to(dev).eval()
    print(f"[DF-Arena] loaded in {time.time()-t0:.0f}s")
    x = torch.from_numpy(np.random.randn(SEG).astype("float32")).to(dev)
    with torch.inference_mode():
        t1 = time.time()
        logits = df(input_values=x)["logits"]
        prob = torch.softmax(logits.float(), dim=-1)
    # config: spoof=0, bonafide=1
    spoof_idx = int(df.config.label2id["spoof"]) if hasattr(df, "config") and getattr(df.config, "label2id", None) else 0
    print(f"[DF-Arena] logits {tuple(logits.shape)} spoof_prob={float(prob[0, spoof_idx]):.4f} "
          f"| {time.time()-t1:.2f}s/clip  OK")
    df_ok = True
except Exception as e:
    import traceback; traceback.print_exc()
    print("[DF-Arena] FAILED:", str(e)[:160])
    df_ok = False

# ---- PANNs Cnn14 presence ----
try:
    from panns_inference import AudioTagging, labels
    t0 = time.time()
    tagger = AudioTagging(checkpoint_path=None, device=dev)   # auto-downloads Cnn14
    print(f"[PANNs] loaded in {time.time()-t0:.0f}s | {len(labels)} classes")
    # 32kHz input for PANNs
    import librosa
    seg = np.random.randn(SEG).astype("float32")
    seg32 = librosa.resample(seg, orig_sr=SR, target_sr=32000)
    clip = seg32[None, :]
    out, _ = tagger.inference(clip)
    # voice/music class groups (subset; full list in component_labels.json)
    voice_names = ["Speech", "Male speech, man speaking", "Female speech, woman speaking",
                   "Conversation", "Narration, monologue", "Singing", "Rapping"]
    music_names = ["Music", "Musical instrument", "Guitar", "Piano", "Drum kit", "Pop music"]
    idx = {l: i for i, l in enumerate(labels)}
    vp = float(out[:, [idx[n] for n in voice_names if n in idx]].max())
    mp = float(out[:, [idx[n] for n in music_names if n in idx]].max())
    print(f"[PANNs] voice_present={vp:.3f} music_present={mp:.3f}  OK")
    panns_ok = True
except Exception as e:
    import traceback; traceback.print_exc()
    print("[PANNs] FAILED:", str(e)[:160])
    panns_ok = False

print(f"RESULT df_arena={df_ok} panns={panns_ok}")
