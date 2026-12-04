"""E3 보충 짝 비교 (2026-11-30 점검): 저장된 모델로 검증 구간 예측을 다시 만들어 기준선 → GRU-A / GRU-B / 부스팅 짝 비교를 더한다.
(1차 결과의 '기준선 대비' 구간은 GRU-B 사전 학습 모델과의 비교였는데 보고에서 GRU-A 오차와 섞어 씀 — 바로잡기)
실행: python -m 이도겸.explore16.cum30_pairs → out/explore16/cum30_검증결과_보충.json, cum30_검증예측.pkl
"""
import json
import os
import pickle
import sys

import numpy as np

from 이도겸.explore16.cum30_train import MD, OUT, Net, Norm, load, paired, pred_net, DEV  # noqa: F401 (Norm: pickle 복원용)


def gru_pred(name, va):
    M = pickle.load(open(os.path.join(MD, f"gru_{name}.pkl"), "rb"))
    Sv, Xv = M["norm"].tensors(va, M["seq_cols"]); ps = []
    for st in M["states"]:
        net = Net(Sv.shape[2], Xv.shape[1]).to(DEV); net.load_state_dict(st); ps.append(pred_net(net, Sv, Xv))
    return np.mean(ps, 0)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    va = load("검증"); y = va.y.to_numpy(); trips = va.vid.to_numpy()
    P = {"기준선": va.excess.to_numpy() * 30.0, "GRU-A": gru_pred("A", va), "GRU-B": gru_pred("B", va), "GRU-B 사전학습": gru_pred("B_pre", va)}
    for nm in ("A", "B"):
        gb = pickle.load(open(os.path.join(MD, f"gb_{nm}.pkl"), "rb")); P[f"부스팅-{nm}"] = gb.predict(va[gb.feature_names_in_])
    res = {"MAE": {k: float(np.abs(np.maximum(v, 0) - y).mean()) for k, v in P.items()}, "짝비교": {}}
    for a, b in (("기준선", "GRU-A"), ("기준선", "GRU-B"), ("기준선", "부스팅-B"), ("부스팅-B", "GRU-B"), ("GRU-A", "GRU-B")):
        ci, m = paired(y, P[a], P[b], trips); res["짝비교"][f"{a} → {b}"] = dict(MAE_감소=m, 구간95=ci)
    pickle.dump(dict(vid=trips, ch=va.ch.to_numpy(), i=va.i.to_numpy(), y=y, **P), open(os.path.join(OUT, "cum30_검증예측.pkl"), "wb"))
    json.dump(res, open(os.path.join(OUT, "cum30_검증결과_보충.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
