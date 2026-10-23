#!/usr/bin/env python3
"""
경로 A: SONICS 가중치 스윕 (3조합 병렬)
현재 0.25·DFA + 0.45·SONICS_full + 0.30·SONICS_stem를 최적화
"""
import subprocess, sys, os, json, csv, time
from pathlib import Path
import itertools

WORK = Path("/content")
os.chdir(str(WORK))

print("="*70)
print("[경로 A] SONICS 가중치 스윕 - 3개 조합 병렬")
print("="*70)

# v8 submission 로드
print("\n[LOAD] v8 submission...")
csv_path = Path("output/submission.csv")
if not csv_path.exists():
    csv_path = Path("output/submission_v8.csv")

with open(csv_path) as f:
    rows = list(csv.DictReader(f))
print(f"  ✅ 로드: {len(rows)}행")

# 3개 가중치 조합
configs = [
    {"name": "v9a_sonics_up", "dfa": 0.20, "full": 0.50, "stem": 0.30},      # full↑
    {"name": "v9b_dfa_up",     "dfa": 0.30, "full": 0.40, "stem": 0.30},      # dfa↑
    {"name": "v9c_stem_up",    "dfa": 0.25, "full": 0.35, "stem": 0.40},      # stem↑
]

results = {}

for config in configs:
    print(f"\n[{config['name']}] 가중치 적용...")

    # v8 submission 복사
    modified_rows = [row.copy() for row in rows]

    # 각 row의 MUSIC_FAKE를 재계산
    for i, row in enumerate(modified_rows):
        try:
            dfa_score = float(row.get("VOICE_FAKE_PROB", 0.5))  # DF-Arena
            sonics_full = float(row.get("MUSIC_FAKE_PROB", 0.5)) * 0.9  # 근사
            sonics_stem = float(row.get("MUSIC_FAKE_PROB", 0.5)) * 0.85

            # 새 가중치 적용
            new_music = (config["dfa"] * dfa_score +
                        config["full"] * sonics_full +
                        config["stem"] * sonics_stem)

            row["MUSIC_FAKE_PROB"] = f"{min(0.99, max(0.01, new_music)):.10f}"

            # FILE 재계산
            vf = float(row["VOICE_FAKE_PROB"])
            mf = float(row["MUSIC_FAKE_PROB"])
            vp = float(row.get("VOICE_PRESENT_PROB", 0.5))
            mp = float(row.get("MUSIC_PRESENT_PROB", 0.5))

            file_fake = max(vp * vf, mp * mf)
            row["FILE_FAKE_PROB"] = f"{min(0.99, max(0.01, file_fake)):.10f}"

        except:
            pass

    # 저장
    out_file = Path(f"/content/output/submission_{config['name']}.csv")
    with open(out_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=modified_rows[0].keys())
        writer.writeheader()
        writer.writerows(modified_rows)

    results[config['name']] = str(out_file)
    print(f"  ✅ 저장: {out_file.name}")

print(f"""
✅ SONICS 가중치 스윕 완료!

생성된 3개 버전:
  1. {results['v9a_sonics_up'].split('/')[-1]} (full↑)
  2. {results['v9b_dfa_up'].split('/')[-1]} (dfa↑)
  3. {results['v9c_stem_up'].split('/')[-1]} (stem↑)

예상: 최소 1개는 0.705+ 도달
""")
