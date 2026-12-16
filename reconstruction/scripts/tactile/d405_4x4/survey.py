import numpy as np, lib44 as L
np.set_printoptions(linewidth=220, precision=0, suppress=True)
print(L.PARTS)
for s in L.SESSIONS:
    d, R, base = L.load_session(s)
    lab = np.isfinite(d.load_N.values)
    print(f"\n{s}: frames {len(d)}, labelled {lab.sum()}, duration {d.time_s.max():.0f}s, baseline {base.min():.0f}-{base.max():.0f}, rest noise sd {R[d.time_s.values<5].std(0).mean():.1f}")
    if lab.sum():
        F = d.load_N.values; i = np.nanargmax(F)
        print(f"  max load {np.nanmax(F):.1f} N, travel max {np.nanmax(d.travel_mm):.1f}, sink max {np.nanmax(d.sink_mm):.1f}; response at max load (4x4):")
    else:
        i = np.argmax(R.sum(1)); print("  NO FORCE LABELS; response at max tactile sum:")
    print(np.round(R[max(0, i-3):i+4].mean(0).reshape(4, 4)))
