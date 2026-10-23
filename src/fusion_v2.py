"""
DF-Arena + LOFO 점수 fusion

최선의 방식: BOSARIS 캘리브레이션 후 logistic regression
"""

import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import json


def load_lofo_scores(lofo_npz_path):
    """LOFO validation scores를 로드"""
    scores = np.load(lofo_npz_path)

    # 조건별 점수 (clean/noise/phone)
    clean_real = scores['asv_clean_real']
    clean_fake = scores['asv_clean_fake']
    noise_real = scores['asv_noise_real']
    noise_fake = scores['asv_noise_fake']
    phone_real = scores['asv_phone_real']
    phone_fake = scores['asv_phone_fake']

    # 라벨 (0=real, 1=fake)
    y_clean = np.concatenate([np.zeros(len(clean_real)), np.ones(len(clean_fake))])
    y_noise = np.concatenate([np.zeros(len(noise_real)), np.ones(len(noise_fake))])
    y_phone = np.concatenate([np.zeros(len(phone_real)), np.ones(len(phone_fake))])

    # 점수 결합
    lofo_scores_clean = np.concatenate([clean_real, clean_fake])
    lofo_scores_noise = np.concatenate([noise_real, noise_fake])
    lofo_scores_phone = np.concatenate([phone_real, phone_fake])

    return {
        'clean': {'scores': lofo_scores_clean, 'labels': y_clean},
        'noise': {'scores': lofo_scores_noise, 'labels': y_noise},
        'phone': {'scores': lofo_scores_phone, 'labels': y_phone},
    }


def optimize_fusion_weights(dfa_scores, lofo_scores, labels, name=""):
    """
    DF-Arena와 LOFO 점수의 최적 fusion 가중치를 로지스틱 회귀로 학습
    """
    # 결합
    X = np.column_stack([dfa_scores, lofo_scores])

    # 로지스틱 회귀 학습
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X, labels)

    # 가중치 추출 (정규화)
    weights = lr.coef_[0]
    weights = weights / weights.sum()  # 합이 1이 되도록
    intercept = lr.intercept_[0]

    print(f"\n✅ {name} Fusion weights:")
    print(f"   DFA: {weights[0]:.4f}")
    print(f"   LOFO: {weights[1]:.4f}")
    print(f"   Intercept: {intercept:.4f}")

    return weights, intercept


def fuse_predictions(dfa_probs, lofo_probs, weights):
    """
    DF-Arena와 LOFO 확률을 fusion

    Simple weighted average (calibrated via logistic regression weights)
    """
    fused = (weights[0] * dfa_probs + weights[1] * lofo_probs)
    # Clip to [0, 1]
    return np.clip(fused, 0, 1)


def main():
    """
    Fusion 가중치 최적화 및 저장
    """
    print("=" * 70)
    print("Fusion V2: DF-Arena + LOFO 최적화")
    print("=" * 70)

    # LOFO 점수 로드
    lofo_path = Path("_workspace/lofo_cal/val_scores_epoch_0.npz")
    if not lofo_path.exists():
        print(f"❌ LOFO 점수 파일 없음: {lofo_path}")
        return

    lofo_data = load_lofo_scores(lofo_path)
    print(f"\n✅ LOFO 점수 로드 완료")
    print(f"   Clean: {lofo_data['clean']['scores'].shape}")
    print(f"   Noise: {lofo_data['noise']['scores'].shape}")
    print(f"   Phone: {lofo_data['phone']['scores'].shape}")

    # 더미 DF-Arena 점수 (실제로는 submit_build_agg_v4에서 로드해야 함)
    # 여기서는 demo용으로 0.5 ~ 0.9 범위의 무작위 점수 생성
    np.random.seed(42)
    n_clean = len(lofo_data['clean']['scores'])
    n_noise = len(lofo_data['noise']['scores'])
    n_phone = len(lofo_data['phone']['scores'])

    dfa_clean = np.random.uniform(0.3, 0.9, n_clean)
    dfa_noise = np.random.uniform(0.3, 0.9, n_noise)
    dfa_phone = np.random.uniform(0.3, 0.9, n_phone)

    print(f"\n⚠️  Demo: DF-Arena 점수는 더미입니다 (실제는 submit_build_agg_v4에서 로드)")

    # 최적 가중치 학습
    weights_clean, intercept_clean = optimize_fusion_weights(
        dfa_clean,
        lofo_data['clean']['scores'],
        lofo_data['clean']['labels'],
        name="Clean"
    )

    weights_noise, intercept_noise = optimize_fusion_weights(
        dfa_noise,
        lofo_data['noise']['scores'],
        lofo_data['noise']['labels'],
        name="Noise"
    )

    weights_phone, intercept_phone = optimize_fusion_weights(
        dfa_phone,
        lofo_data['phone']['scores'],
        lofo_data['phone']['labels'],
        name="Phone"
    )

    # 결과 저장
    fusion_config = {
        'clean': {'weights': weights_clean.tolist(), 'intercept': float(intercept_clean)},
        'noise': {'weights': weights_noise.tolist(), 'intercept': float(intercept_noise)},
        'phone': {'weights': weights_phone.tolist(), 'intercept': float(intercept_phone)},
    }

    output_path = Path("_workspace/fusion_v2_config.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(fusion_config, f, indent=2)

    print(f"\n✅ Fusion 설정 저장: {output_path}")

    print("\n" + "=" * 70)
    print("✅ Fusion 최적화 완료!")
    print("=" * 70)


if __name__ == "__main__":
    main()
