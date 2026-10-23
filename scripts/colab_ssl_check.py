"""Validate the real-SSL 5-output training path on a Colab T4.
Frozen XLS-R-300M + light multi-task heads: forward+backward, time, peak VRAM,
and a feasible train batch size. Run:  colab run --gpu T4 scripts/colab_ssl_check.py
"""
import time, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModel

dev = "cuda"
SR, SEG = 16000, 64600
HF = "facebook/wav2vec2-xls-r-300m"

t0 = time.time()
ssl = AutoModel.from_pretrained(HF, output_hidden_states=True).to(dev).eval()
for p in ssl.parameters():
    p.requires_grad = False
H = ssl.config.hidden_size
L = ssl.config.num_hidden_layers + 1
print(f"loaded {HF} in {time.time()-t0:.0f}s | hidden={H} layers={L}")

class Heads(nn.Module):
    def __init__(self, h, dim=256):
        super().__init__()
        self.layer_w = nn.Parameter(torch.ones(L) / L)
        self.proj = nn.Linear(h, dim)
        self.attn = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.center = nn.Parameter(F.normalize(torch.randn(1, dim), dim=1))  # OC-softmax
        self.present = nn.Linear(dim, 2)  # voice/music presence
    def forward(self, hs):
        w = torch.softmax(self.layer_w, dim=0).view(-1, 1, 1, 1)
        x = (torch.stack(hs, 0) * w).sum(0)          # (B,T,H)
        x = self.proj(x)
        cls = self.cls.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], 1)
        a, _ = self.attn(x, x, x)
        emb = (x + a)[:, 0]                            # (B,dim)
        cos = F.normalize(emb, dim=1) @ F.normalize(self.center, dim=1).t()
        return cos.squeeze(1), self.present(emb)

heads = Heads(H).to(dev)
opt = torch.optim.AdamW([p for p in heads.parameters()], lr=1e-4)

for bs in (8, 16, 24):
    try:
        torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
        x = torch.randn(bs, SEG, device=dev)
        t1 = time.time()
        with torch.no_grad():
            hs = ssl(x).hidden_states          # frozen front-end
        cos, pres = heads([h for h in hs])
        loss = F.softplus(20 * (0.5 - cos)).mean() + F.cross_entropy(pres, torch.zeros(bs, dtype=torch.long, device=dev))
        opt.zero_grad(); loss.backward(); opt.step()
        dt = time.time() - t1
        vram = torch.cuda.max_memory_allocated() / 1e9
        print(f"bs={bs:2d}: step {dt:.2f}s | peak VRAM {vram:.1f} GB | {bs/dt:.1f} clip/s OK")
    except RuntimeError as e:
        print(f"bs={bs:2d}: OOM/err -> {str(e)[:80]}")
        break

# inference throughput estimate for the 60-min budget (1200 files, ~2 forward each)
torch.cuda.empty_cache()
x = torch.randn(16, SEG, device=dev)
with torch.no_grad():
    for _ in range(2): ssl(x)  # warmup
    t2 = time.time()
    for _ in range(5): ssl(x)
    infer_s = (time.time() - t2) / 5
print(f"infer: {16/infer_s:.1f} clip/s @bs16 -> ~{2400/(16/infer_s)/60:.1f} min for 2400 fwd (voice+music, 1200 files)")
print("SSL CHECK DONE")
