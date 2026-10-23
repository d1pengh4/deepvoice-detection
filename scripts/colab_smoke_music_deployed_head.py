"""Check the unchanged deployed head against cached full/stem MERT features.

Not a generalization score: the deployed head has seen these families/tracks.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.lw = nn.Parameter(torch.ones(25) / 25)
        self.mlp = nn.Sequential(nn.LayerNorm(2048), nn.Dropout(.3),
                                 nn.Linear(2048,256), nn.GELU(), nn.Dropout(.3), nn.Linear(256,1))
    def forward(self,x):
        return self.mlp((x*torch.softmax(self.lw,0).view(1,-1,1)).sum(1)).squeeze(-1)

model=Head().cuda().eval()
model.load_state_dict(torch.load('/content/deployed_music_head.pt', map_location='cpu', weights_only=True), strict=True)
out=Path('/content/music_views_fusion_out')
report={'scope':'deployed head shape/finite-output smoke; not an unbiased evaluation'}
with torch.inference_mode():
    for view in ('full','stem'):
        x=np.load(out/'cache'/f'mert_{view}.npy',mmap_mode='r')
        predictions=[]
        for i in range(0,len(x),32):
            predictions.extend(torch.sigmoid(model(torch.tensor(x[i:i+32],device='cuda'))).cpu().tolist())
        p=np.asarray(predictions)
        assert p.shape==(1560,) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        report[view]={'n':len(p),'min':float(p.min()),'max':float(p.max())}
(out/'deployed_head_smoke.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
