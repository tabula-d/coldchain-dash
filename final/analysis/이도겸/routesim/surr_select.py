"""대리 모델을 '배차 추천기'로 쓰는 사후 탐색 — 새 시나리오에서 확인 (2026-11-30, 사전 등록 변경 7).

저장된 GRU(씨드 3개 평균)·부스팅·정규화를 그대로 써서(다시 학습하지 않음) 새 시나리오(난수 11000~11499)마다 정책 6개 중 예측 ℃·분이 가장 작은 것을 고른다.
효과는 시뮬레이터 10번 반복 평균(surr_truth --prefix fresh)으로 잰다. 시나리오 단위 부트스트랩 2,000회.
실행: python -m 이도겸.routesim.surr_select → out/routesim/surr/추천기_새시나리오.csv · .json
"""
import glob
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch

from 이도겸.routesim import surr_train as ST

SD = ST.SD


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--prefix", default="fresh"); ap.add_argument("--model-tag", default=""); a = ap.parse_args()
    T = pd.concat([pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(SD, f"{a.prefix}_*.pkl")))], ignore_index=True)
    import __main__; __main__.Norm = ST.Norm                 # norm.pkl 은 surr_train 을 -m 으로 돌려 __main__.Norm 으로 저장됨
    mt = a.model_tag
    nm = pickle.load(open(os.path.join(SD, f"norm{mt}.pkl"), "rb")); gb = pickle.load(open(os.path.join(SD, f"gb{mt}.pkl"), "rb"))
    S, L, X = nm.tensors(T)
    preds = []
    for s in ST.SEEDS:
        net = ST.GRUNet().to(ST.DEV); net.load_state_dict(torch.load(os.path.join(SD, f"gru{mt}_s{s}.pt"), map_location=ST.DEV))
        preds.append(ST.predict_gru(net, S, L, X) * ST.YS)
    T["pred_gru"] = np.mean(preds, 0); T["pred_gb"] = gb.predict(ST.agg(T))
    G = T.groupby(["scen", "type_name", "policy"])[["cmin_mean", "pred_gru", "pred_gb"]].sum().reset_index()
    rows = []
    for (k, t), g in G.groupby(["scen", "type_name"]):
        g = g.set_index("policy")
        rows.append(dict(scen=k, type=t, P1=g.cmin_mean["P1"], 항상P3=g.cmin_mean["P3"], GRU선택=g.cmin_mean[g.pred_gru.idxmin()],
                         부스팅선택=g.cmin_mean[g.pred_gb.idxmin()], 최선_참고=g.cmin_mean.min(), GRU고른정책=g.pred_gru.idxmin()))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(SD, f"추천기_{a.prefix}{mt}.csv"), index=False, encoding="utf-8-sig")
    rng = np.random.default_rng(0)

    def ci(a, b, base):                               # (a − b)/mean(base) 의 평균과 95% 구간(%)
        d = (a - b).to_numpy(); bb = base.to_numpy(); m = bb.mean(); n = len(d)
        B = []
        for _ in range(2000):                           # 검토 9: 분모도 같이 다시 뽑는다
            i = rng.integers(0, n, n); B.append(d[i].mean() / bb[i].mean() * 100)
        B = np.array(B)
        return round(d.mean() / m * 100, 1), round(float(np.quantile(B, .025)), 1), round(float(np.quantile(B, .975)), 1)
    out = {}
    for t, g in list(R.groupby("type")) + [("전체", R)]:
        out[t] = dict(시나리오=len(g),
                      GRU선택_P1대비감소=ci(g.P1, g.GRU선택, g.P1), 항상P3_P1대비감소=ci(g.P1, g.항상P3, g.P1),
                      부스팅선택_P1대비감소=ci(g.P1, g.부스팅선택, g.P1),
                      GRU선택_대_항상P3=ci(g.항상P3, g.GRU선택, g.P1), GRU선택_대_부스팅선택=ci(g.부스팅선택, g.GRU선택, g.P1),
                      최선_참고=round(100 * (1 - g.최선_참고.mean() / g.P1.mean()), 1),
                      GRU고른정책_비율=g.GRU고른정책.value_counts(normalize=True).round(2).to_dict())
    json.dump(out, open(os.path.join(SD, f"추천기_{a.prefix}{mt}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("값 = (평균 %, 95% 하, 95% 상), P1 평균 대비 ℃·분 감소. 양수 = 앞쪽이 좋음")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
