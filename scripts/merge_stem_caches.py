import sys, numpy as np
from pathlib import Path

# merge sharded demucs stem caches (stems_p*.npz) into one stems_cache.npz
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("_workspace/stems_cache.npz")
parts = sys.argv[2:] or sorted(str(p) for p in Path("_workspace").glob("stems_p*.npz"))
merged = {}
for p in parts:
    z = np.load(p, allow_pickle=True)
    n0 = len(merged)
    for k in z.files:
        merged[k] = z[k]
    print(f"{p}: +{len(z.files)} keys ({len(merged)-n0} new), total={len(merged)}")
np.savez(out.with_suffix(".tmp.npz"), **merged)
out.with_suffix(".tmp.npz").replace(out)
print(f"wrote {out} ({len(merged)} keys)")
