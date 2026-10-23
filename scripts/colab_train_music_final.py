#!/usr/bin/env python3
"""배포용 최종 음악 헤드 — 전 계열(홀드아웃 없음) 학습 후 head fp16 + specs 저장.
LOFO에서 검증된 MERT-v1-330M(hook 25레이어 mean⊕std) + layer-softmax MLP를
전 데이터로 학습해 제출용 헤드를 만든다. (일반화는 LOFO macro 0.127로 이미 검증)
"""
import os, sys, json, csv, time, hashlib
from pathlib import Path
import numpy as np

BASE = Path("/content") if Path("/content").exists() else Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("OUT_DIR", str(BASE / "music_final_out")))
OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / "result.json"
MANIFEST = BASE / "data" / "manifest_music_v2.csv"
MUSIC_BB = os.environ.get("MUSIC_BB", "m-a-p/MERT-v1-330M")
SEG = 64600; EPOCHS = int(os.environ.get("EPOCHS", "60")); SEED = int(os.environ.get("SEED", "0"))

state = {"stage": "start", "backbone": MUSIC_BB}
def save(): RESULT.write_text(json.dumps(state, indent=2, ensure_ascii=False))
def log(m): print(f"[final] {m}", flush=True)
save()
def _exc(t,e,tb):
    import traceback; state["stage"]="fatal"; state["error"]="".join(traceback.format_exception(t,e,tb))[-800:]; save(); sys.__excepthook__(t,e,tb)
sys.excepthook=_exc
try:
    import nnAudio  # noqa
except Exception:
    os.system(f"{sys.executable} -m pip install -q nnAudio")

import torch, torch.nn as nn, librosa
np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

rows=[]
with open(MANIFEST, encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        pp=Path(r.get("path","")); pp = pp if pp.is_absolute() else BASE/r.get("path","")
        rows.append({"path":str(pp),"fake":int(r.get("music_fake",0)),"gen":r.get("generator","none") or "none","orig":r.get("orig_id","") or r.get("path","")})
log(f"manifest rows={len(rows)}")

def load_wav(p):
    try:
        w,_=librosa.load(p,sr=16000,mono=True)
        return w.astype(np.float32) if (w.size>=1600 and float(np.max(np.abs(w)))>=1e-4) else None
    except Exception: return None
wavs,keep=[],[]
for r in rows:
    w=load_wav(r["path"])
    if w is not None: wavs.append(w); keep.append(r)
rows=keep; log(f"loaded wavs={len(wavs)}")
state["stage"]="extract"; save()

def _fit(w,n): return w[:n] if len(w)>=n else np.pad(w,(0,n-len(w)))
@torch.no_grad()
def cache_mert(hf_id,wavs,device,batch=16,seg=SEG,expected_sr=24000):
    from transformers import AutoModel; import torchaudio
    ssl=AutoModel.from_pretrained(hf_id,trust_remote_code=True).to(device).eval()
    cap=[]
    def hook(m,i,o): cap.append(o[0] if isinstance(o,(tuple,list)) else o)
    hs=[l.register_forward_hook(hook) for l in ssl.encoder.layers]
    feats=[]
    try:
        for i in range(0,len(wavs),batch):
            arr=np.stack([_fit(w,seg) for w in wavs[i:i+batch]])
            x=torch.from_numpy(arr).float().to(device)
            if expected_sr!=16000: x=torchaudio.functional.resample(x,16000,expected_sr)
            cap.clear(); out=ssl(x)
            L=torch.stack(list(cap)+[out.last_hidden_state],dim=1)
            feats.append(torch.cat([L.mean(2),L.std(2)],dim=-1).cpu().numpy().astype(np.float32))
            if (i//batch)%10==0: state["stage"]=f"extract {i}/{len(wavs)}"; save()
    finally:
        for h in hs: h.remove()
    del ssl
    if device=="cuda": torch.cuda.empty_cache()
    return np.concatenate(feats,0)

t0=time.time(); feats=cache_mert(MUSIC_BB,wavs,DEVICE); log(f"features {feats.shape} in {time.time()-t0:.1f}s")
N,Ln,F=feats.shape; state["stage"]="train"; state["feat_shape"]=[int(N),int(Ln),int(F)]; save()
y=np.array([r["fake"] for r in rows],dtype=np.float32)

class Head(nn.Module):
    def __init__(s,nl,ind,hid=256,p=0.3):
        super().__init__(); s.lw=nn.Parameter(torch.ones(nl)/nl)
        s.mlp=nn.Sequential(nn.LayerNorm(ind),nn.Dropout(p),nn.Linear(ind,hid),nn.GELU(),nn.Dropout(p),nn.Linear(hid,1))
    def forward(s,f):
        w=torch.softmax(s.lw,0).view(1,-1,1); return s.mlp((f*w).sum(1)).squeeze(-1)
def eer(sc,lab):
    lab=np.asarray(lab); sc=np.asarray(sc); thr=np.sort(np.unique(sc))
    P=max(1,(lab==1).sum()); Ng=max(1,(lab==0).sum())
    far=np.array([((sc>=t)&(lab==0)).sum()/Ng for t in thr]); frr=np.array([((sc<t)&(lab==1)).sum()/P for t in thr])
    i=np.argmin(np.abs(far-frr)); return float((far[i]+frr[i])/2)

rng=np.random.default_rng(SEED); perm=rng.permutation(N); ni=max(1,int(0.1*N))
iva,itr=perm[:ni],perm[ni:]
Xg=torch.from_numpy(feats).float().to(DEVICE); yg=torch.from_numpy(y).float().to(DEVICE)
model=Head(Ln,F).to(DEVICE); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=5e-4); lf=nn.BCEWithLogitsLoss()
best,best_sd=1.0,None
for ep in range(EPOCHS):
    model.train(); pi=rng.permutation(itr)
    for i in range(0,len(pi),64):
        b=pi[i:i+64]; opt.zero_grad(); lf(model(Xg[b]),yg[b]).backward(); opt.step()
    model.eval()
    with torch.no_grad(): sv=torch.sigmoid(model(Xg[iva])).cpu().numpy()
    e=eer(sv,y[iva])
    if e<best: best,best_sd=e,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
log(f"best inner-val EER={best:.4f}")
torch.save({k:v.half() for k,v in best_sd.items()}, OUT/"music_head_fp16.pt")
(OUT/"specs.json").write_text(json.dumps({"backbone":MUSIC_BB,"n_layers":int(Ln),"feat_dim":int(F),"seg":SEG,"head":"layersoftmax_mlp_hid256","trained_on":sorted(set(r['gen'] for r in rows if r['fake']==1)),"n_train":int(N)},indent=2))
state.update({"stage":"done","inner_val_eer":round(best,4),"trained_fake_gens":sorted(set(r['gen'] for r in rows if r['fake']==1)),"n":int(N)}); save()
log(f"FINAL HEAD SAVED (inner-val EER {best:.4f}). MUSIC FINAL DONE")
