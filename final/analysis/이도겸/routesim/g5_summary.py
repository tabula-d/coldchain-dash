"""G5 결과 요약: 가정마다(0.5·2배) 정책 짝의 감소율(%)과 기준 대비 부호 바뀜 (2026-11-30).
감소율 = (기준 정책 − 비교 정책) / 기준 정책 × 100 (양수 = 비교 정책이 좋음). 시나리오 합 비율.
실행: python -m 이도겸.routesim.g5_summary → out/routesim/g5_요약.csv (compare_analyze 가 H3 부호 조건에 씀)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim.vehicles import OUT

PAIRS = (("P3", "P1"), ("P4b", "P4a"), ("P1R", "P1"), ("P3+", "P1"), ("P4c", "P4a"), ("P3+gb", "P1"))     # v3: P3+·P4c(있을 때만)


def files(seed):
    """seed 10000(v2): g5_T1_0.csv 꼴만, 그 밖(v3): g5_T1_<seed>_<start>.csv 꼴만."""
    out = []
    for f in glob.glob(os.path.join(OUT, "g5_T*_*.csv")):
        parts = os.path.basename(f)[:-4].split("_")
        if seed == 10000 and len(parts) == 3:
            out.append(f)
        elif seed != 10000 and len(parts) == 4 and parts[2] == str(seed):
            out.append(f)
    return sorted(out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=10000); a = ap.parse_args()
    suf = "" if a.seed == 10000 else f"_{a.seed}"
    G = pd.concat([pd.read_csv(f) for f in files(a.seed)], ignore_index=True)
    fx = sorted(glob.glob(os.path.join(OUT, f"g5_T*_{a.seed}_*_fix*.csv")))     # 변경 21(batch_save)·23(p_combo) 다시 돈 칸
    if fx:                                                  # 변경 21: batch_save 상한(1) 고친 뒤 다시 돌린 칸으로 바꿔 끼움
        F = pd.concat([pd.read_csv(f) for f in fx], ignore_index=True)
        ky = ["type", "가정", "배수", "scen", "policy"]
        if F.duplicated(ky).any() or G.duplicated(ky).any():          # 감사 5-21: 겹친 행은 조용히 평균내지 않는다
            raise SystemExit("G5 자료에 겹친 행이 있다 — 다시 돈 조각이 섞였는지 확인")
        base_sc = {t: set(g.scen) for t, g in G[G.가정 == "기준"].groupby("type")}
        for (t, k, m), g in F.groupby(["type", "가정", "배수"]):      # 감사 5-21: 다시 돈 칸이 기준과 같은 시나리오를 다 갖췄는지
            if set(g.scen) != base_sc.get(t, set()):
                raise SystemExit(f"다시 돈 칸이 덜 끝났다: {t} {k} {m} — {len(set(g.scen))}/{len(base_sc.get(t, set()))}")
        old = G.set_index(ky).index.isin(F.set_index(ky).index)
        print(f"변경 21 바꿔 끼움: {int(old.sum())}행 → {len(F)}행", F.groupby(["type", "가정", "배수"]).size().to_dict())
        G = pd.concat([G[~old], F], ignore_index=True)
    W = G.pivot_table(index=["type", "가정", "배수", "scen"], columns="policy", values=["loss_won", "cmin"]).reset_index()
    out = []
    BASE = {t: g.set_index("scen").drop(columns=["type", "가정", "배수"]).sort_index() for t, g in W[W.가정 == "기준"].groupby("type")}
    for (t, k, m), g in W.groupby(["type", "가정", "배수"]):
        r = dict(type=t, 가정=k, 배수=m, n=len(g))
        gg = g.set_index("scen").drop(columns=["type", "가정", "배수"]).sort_index()
        r["기준과_같음"] = bool(k != "기준" and t in BASE and gg.shape == BASE[t].shape and np.allclose(gg.to_numpy(float), BASE[t].to_numpy(float), equal_nan=True))   # 감사 A-2: 흔들어도 아무것도 안 바뀐 칸(유효 분모에서 뺌)
        for met in ("loss_won", "cmin"):
            for pa, pb in PAIRS:
                if (met, pa) not in g or (met, pb) not in g:
                    continue
                r[f"{met}:{pa}-{pb}%"] = 100 * (g[(met, pb)].sum() - g[(met, pa)].sum()) / g[(met, pb)].sum()
        out.append(r)
    S = pd.DataFrame(out)
    S.to_csv(os.path.join(OUT, f"g5_요약{suf}.csv"), index=False, encoding="utf-8-sig")
    for t, g in S.groupby("type"):
        base = g[g.가정 == "기준"].iloc[0]
        for c in [c for c in S.columns if "%" in c]:
            fl = g[(g.가정 != "기준") & (np.sign(g[c]) != np.sign(base[c]))]
            eff = int(((g.가정 != "기준") & ~g.기준과_같음.astype(bool)).sum())
            print(f"{t} {c}: 기준 {base[c]:.1f}, 범위 {g[c].min():.1f}~{g[c].max():.1f}, 부호 바뀜 {len(fl)}/{len(g) - 1}(유효 칸 {eff})",
                  fl[["가정", "배수"]].values.tolist()[:5])


if __name__ == "__main__":
    main()
