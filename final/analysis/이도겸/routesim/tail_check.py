"""변경 21(보고만): H3c 돈 손실 감소가 드문 전량 반품 몇 건에 좌우되는지 점검 (2026-11-30 밤, 확정 판정 뒤 사후 점검).

시나리오(하루)마다 P1·P3+ 짝으로:
  (1) 검수 반품이 생긴 시나리오 수 — P1만 반품 / P3+만 반품 짝 수, 정확 McNemar(이항, 한쪽: P3+가 반품을 줄임)
  (2) 반품을 뺀 돈 손실(loss_won − loss_A_검수반품) 감소율 — 시나리오 단위 백분위 부트스트랩 2,000회 95% 구간
  (3) 감소분 중 반품 몫
판정 규칙은 바꾸지 않는다(H3c는 compare_판정_80000.json 그대로). 확정(80000번대)과 R1 재현(90000번대) 둘 다.
실행: python -m 이도겸.routesim.tail_check → out/routesim/tail_check_v4.json
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from 이도겸.routesim.vehicles import OUT


def load(pat):
    R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, pat)))], ignore_index=True)
    R["key"] = R.seed.astype(str) + "_" + R.scen.astype(str)
    return R[R.policy.isin(["P1", "P3+"])]


def boot_rate(base, cand, n=2000, seed=0):
    d = base - cand; rng = np.random.default_rng(seed); idx = rng.integers(0, len(d), (n, len(d)))
    B = d[idx].mean(1) / base[idx].mean(1)
    return float(d.mean() / base.mean()), float(np.quantile(B, .025)), float(np.quantile(B, .975))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res = {}
    for nm, pat in (("확정 80000", "compare_T?_80000_[0-9]*.csv"), ("R1 90000", os.path.join("robust_v4", "compare_T?_90000_r1_*.csv"))):
        R = load(pat); res[nm] = {}
        if R.duplicated(["type", "key", "policy"]).any():                 # 감사 5-22
            raise SystemExit(f"{nm}: 겹친 행")
        for t in ("T1", "T2", "T3"):
            X = R[R.type == t]
            L = X.pivot_table(index="key", columns="policy", values="loss_won"); A = X.pivot_table(index="key", columns="policy", values="loss_A_검수반품")
            r1, r3 = A["P1"] > 0, A["P3+"] > 0
            b, c = int((r1 & ~r3).sum()), int((~r1 & r3).sum())
            mc = binomtest(c, b + c, 0.5, alternative="less").pvalue if b + c else np.nan
            nr, lo, hi = boot_rate((L["P1"] - A["P1"]).to_numpy(), (L["P3+"] - A["P3+"]).to_numpy())
            d = (L["P1"] - L["P3+"]).sum()
            if len(L) != 1000 or L.isna().any().any():                    # 감사 5-22: 계획한 1,000개가 다 있는지
                raise SystemExit(f"{nm} {t}: 시나리오 {len(L)}개(계획 1,000) 또는 빈 값")
            res[nm][t] = dict(n=int(len(L)), 반품_시나리오_P1=int(r1.sum()), 반품_시나리오_P3plus=int(r3.sum()), P1만_반품=b, P3plus만_반품=c,
                              McNemar_한쪽_p=float(mc), 반품뺀_감소율=nr, 반품뺀_구간95=[lo, hi],
                              감소분중_반품몫=float((A["P1"] - A["P3+"]).sum() / d) if d else np.nan,
                              나은_비율=float(((L["P1"] - L["P3+"]) > 0).mean()), 나쁜_비율=float(((L["P1"] - L["P3+"]) < 0).mean()),
                              반품뺀_나은_비율=float((((L["P1"] - A["P1"]) - (L["P3+"] - A["P3+"])) > 0).mean()),
                              반품뺀_나쁜_비율=float((((L["P1"] - A["P1"]) - (L["P3+"] - A["P3+"])) < 0).mean()))      # 감사 3: 평균 감소가 고르게 일어났는지
            print(nm, t, res[nm][t], flush=True)
    clean = lambda o: {k: clean(v) for k, v in o.items()} if isinstance(o, dict) else [clean(v) for v in o] if isinstance(o, list) else (None if isinstance(o, float) and o != o else o)
    json.dump(clean(res), open(os.path.join(OUT, "tail_check_v4.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)   # 감사 6-23: NaN → null


if __name__ == "__main__":
    main()
