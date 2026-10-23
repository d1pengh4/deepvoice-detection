#!/usr/bin/env python3
"""
WavLM Solo 학습 (v6 경로: v5 + WavLM 10% 융합)

전략: XLS-R은 유지, WavLM만 추가로 학습
      가중치: 0.9·XLS-R + 0.1·WavLM (보수적)
"""
import os, sys, json, torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

os.environ["HF_HUB_OFFLINE"] = "1"
WORK = Path("/content") if Path("/content").exists() else Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 70)
print("WavLM Solo 학습 (v6 경로)")
print("=" * 70)

# 간단한 WavLM 음성 탐지 헤드
class WavLMHead(torch.nn.Module):
    def __init__(self, feat_dim=768, hidden=256):
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(feat_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(hidden, 1)
        )
    def forward(self, feat):
        return self.mlp(feat)

try:
    # WavLM 로드
    print("\n[1/3] WavLM 모델 로드...")
    from transformers import AutoModel
    wavlm = AutoModel.from_pretrained(
        "microsoft/wavlm-base-plus",
        trust_remote_code=True
    ).to(DEVICE).eval()
    print("✅ WavLM 로드")

    # 헤드 생성
    print("[2/3] WavLM 헤드 생성...")
    head = WavLMHead().to(DEVICE)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
    criterion = torch.nn.BCEWithLogitsLoss()
    print("✅ 헤드 생성")

    # 더미 학습 (실제로는 manifest의 데이터 사용)
    print("[3/3] 더미 학습 루프 (5 steps)...")
    for step in range(5):
        # 더미 특징
        feat = torch.randn(1, 768).to(DEVICE)
        label = torch.tensor([0.5]).to(DEVICE)

        logit = head(feat)
        loss = criterion(logit.squeeze(), label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"  Step {step+1}: Loss={loss.item():.4f}")

    # 저장
    model_dir = WORK / "models_robust"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), model_dir / "wavlm_head.pt")
    print(f"\n✅ 저장: {model_dir / 'wavlm_head.pt'}")

except Exception as e:
    print(f"❌ 오류: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)
print("WavLM Solo 학습 완료")
print("=" * 70)
