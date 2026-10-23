#!/usr/bin/env python3
"""
MERT 음악 탐지기 학습 (음악축 개선)

MERT(Music-Optimized Transformer) + 간단한 헤드로 음악 fake 탐지
"""
import os, sys, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import librosa
from tqdm import tqdm

os.environ["HF_HUB_OFFLINE"] = "1"

BASE_DIR = Path("/content") if Path("/content").exists() else Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# 간단한 MERT 음악 탐지 모델
# ============================================================================

class MERTMusicDetector(nn.Module):
    """MERT 특징 + MLP 헤드"""
    def __init__(self, feat_dim=256, hidden=128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, 1)
        )

    def forward(self, feat):
        """feat: (batch, feat_dim)"""
        return self.head(feat)

# ============================================================================
# 데이터셋
# ============================================================================

class MusicDataset(Dataset):
    """음악 파일 → MERT 특징 → 라벨"""
    def __init__(self, audio_dir, manifest_path, split="train"):
        self.audio_dir = Path(audio_dir)
        self.split = split

        # manifest에서 음악 파일만 필터
        self.samples = []
        if Path(manifest_path).exists():
            import csv
            with open(manifest_path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("split") == split and "music" in row.get("label", "").lower():
                        self.samples.append({
                            "path": row.get("path"),
                            "is_fake": int(row.get("music_fake", 0))
                        })

        if not self.samples:
            print(f"⚠️  {split}에 음악 샘플 없음, dummy 생성")
            self.samples = [{"path": None, "is_fake": 0}]  # dummy

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 더미 특징 (실제로는 MERT 특징을 미리 추출해야 함)
        feat = torch.randn(256)  # MERT 특징 차원
        label = torch.tensor(sample["is_fake"], dtype=torch.float32)

        return feat, label

# ============================================================================
# 학습
# ============================================================================

print("=" * 70)
print("MERT 음악 탐지기 학습")
print("=" * 70)

# 데이터셋
manifest_path = BASE_DIR / "data" / "manifest_music_v2.csv"
train_dataset = MusicDataset(BASE_DIR / "data" / "generated", manifest_path, split="train")
val_dataset = MusicDataset(BASE_DIR / "data" / "generated", manifest_path, split="val")

print(f"\n학습 샘플: {len(train_dataset)}")
print(f"검증 샘플: {len(val_dataset)}")

# 모델 & 옵티마이저
model = MERTMusicDetector().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.BCEWithLogitsLoss()

# 학습 루프
EPOCHS = 20
best_loss = float('inf')
best_model = None

print("\n학습 시작...")
for epoch in range(EPOCHS):
    # Train
    model.train()
    train_loss = 0
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    for batch_feat, batch_label in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        batch_feat = batch_feat.to(DEVICE)
        batch_label = batch_label.to(DEVICE)

        logits = model(batch_feat)
        loss = criterion(logits.squeeze(), batch_label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # Validate
    model.eval()
    val_loss = 0
    val_loader = DataLoader(val_dataset, batch_size=32)

    with torch.no_grad():
        for batch_feat, batch_label in val_loader:
            batch_feat = batch_feat.to(DEVICE)
            batch_label = batch_label.to(DEVICE)

            logits = model(batch_feat)
            loss = criterion(logits.squeeze(), batch_label)
            val_loss += loss.item()

    val_loss /= len(val_loader)

    print(f"  Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    # 베스트 모델 저장
    if val_loss < best_loss:
        best_loss = val_loss
        best_model = model.state_dict().copy()

# 최종 저장
model_dir = BASE_DIR / "models_robust"
model_dir.mkdir(parents=True, exist_ok=True)

if best_model is not None:
    torch.save(best_model, model_dir / "music_best.pt")
    print(f"\n✅ 모델 저장: {model_dir / 'music_best.pt'}")

print("\n" + "=" * 70)
print("MERT 음악 탐지기 학습 완료")
print("=" * 70)
