"""실데이터 구간별 위험 — 운행의 어느 구간에서 이탈 위험이 큰가 (2026-11-28). 과제 아웃풋 3 '구간별 리스크·주요 관리 구간'.

위밋 실데이터만 쓴다(가상데이터 없음). 운행 = 출발 30분 / 운송 중 / 도착 30분(위치 정보가 없어 시간으로 나눈다).
지표(칸 종류별, 기록값 기준, ±100℃ 밖 제외):
  범위 밖 기록 비율            그 구간 기록 중 허용 범위 밖
  시간당 새 이탈               범위 안 → 밖으로 바뀐 횟수 ÷ 구간 시간
  상한 초과 ℃·분 / 시간        상한을 넘은 만큼의 합(정도와 길이를 같이 봄) ÷ 구간 시간
  30분 안 이탈 확률            지금 범위 안인 분 중 30분 안에 이탈이 시작되는 비율(조기 경보 정답과 같은 정의, synth/labels.py)
  상한 쪽 몫                   범위 밖 기록 중 상한 쪽
불확실성: 운행 묶음 부트스트랩 95% 구간(200회). 검증 구간과 평가 구간을 따로 내서 흔들림을 본다.
운행 시간 10등분 곡선도 같이 낸다(구간 경계 30분 선택에 결론이 기대는지 확인).
실행: SYNTH_WORK=<작업 폴더> python -m 이도겸.risk.segment_risk
"""
import os
import pickle

import numpy as np
import pandas as pd

from 이도겸.synth.labels import from_real

SEGS = ["출발 30분", "운송 중", "도착 30분"]


def per_trip_segment(D):
    """분 단위 정답 표 → 칸 운행 × 구간 집계."""
    D = D.copy()
    D["start"] = D.out_now & ~D.groupby(["trip", "ch"]).out_now.shift(1, fill_value=False)
    D["excess_up"] = np.where(D.out_now & (D["T"] > D.upper), D["T"] - D.upper, 0.0)
    D["valid"] = D["T"].notna()
    D["decile"] = (D.t_min / D.groupby(["trip", "ch"]).t_min.transform("max").clip(lower=1) * 10).clip(upper=9.999).astype(int)
    agg = dict(n=("valid", "sum"), out=("out_now", "sum"), starts=("start", "sum"), exc=("excess_up", "sum"),
               up=("out_side", lambda s: (s == "상한").sum()), w30n=("will_out_30", "count"), w30=("will_out_30", "sum"))
    G = D.groupby(["trip", "ch", "kind", "seg_time"]).agg(**agg).reset_index()
    # 점검: 도착 30분 상한 초과의 95~97%가 '운행 끝까지 계속 오르는' 칸에서 나왔다(마지막 하역 뒤 냉동기 끔·기록 연장 = 운행 종료 처리 추정).
    #  그런 칸 표시: 마지막 3분이 모두 상한 밖이고 마지막으로 범위 안이었던 뒤 5분 넘게 못 돌아옴
    endr = {}
    for (tr, ch), g in D.groupby(["trip", "ch"]):
        up = (g["T"] > g.upper).to_numpy(); o = g.out_now.to_numpy(); t = g.t_min.to_numpy()
        last_in = t[~o].max() if (~o).any() else t.min()
        endr[(tr, ch)] = bool(len(up) >= 3 and up[-3:].all() and t.max() - last_in >= 5)
    G["end_rise"] = [endr[(a, b)] for a, b in zip(G.trip, G.ch)]
    Dd = D.groupby(["trip", "ch", "kind", "decile"]).agg(**agg).reset_index()
    return G, Dd


def rates(G, key):
    g = G.groupby(["kind", key])[["n", "out", "starts", "exc", "up", "w30n", "w30"]].sum()
    h = g.n / 60.0
    return pd.DataFrame({"범위밖_비율": g.out / g.n, "시간당_새이탈": g.starts / h, "상한초과_℃분_시간당": g.exc / h,
                         "30분안_이탈확률": g.w30 / g.w30n, "상한쪽_몫": g.up / g.out.clip(lower=1), "기록분": g.n})


def bootstrap(G, key, B=200, seed=0):
    rng = np.random.default_rng(seed)
    trips = G.trip.unique()
    idx = {t: ix for t, ix in G.groupby("trip").indices.items()}
    vals = []
    for b in range(B):
        pick = rng.choice(trips, len(trips), replace=True)
        Gb = G.iloc[np.concatenate([idx[t] for t in pick])]
        vals.append(rates(Gb, key))
    V = pd.concat(vals, keys=range(B))
    lo = V.groupby(level=[1, 2]).quantile(0.025); hi = V.groupby(level=[1, 2]).quantile(0.975)
    return lo, hi


def main():
    from 이도겸.sealguard import require_open; require_open("risk/segment_risk.py")   # 사전 등록 변경 25
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    S = os.environ.get("SYNTH_WORK", ".")
    OUT = os.path.join("이도겸", "data", "risk")
    raw, L, R = pickle.load(open(os.path.join(S, "out", "real_raw_L_runs.pkl"), "rb"))
    ids = np.sort(L.vid.unique()); n = len(ids)
    parts = {"검증": ids[int(n * .6): int(n * .8)], "평가": ids[int(n * .8):]}
    allrows = []
    for pn, v in parts.items():
        Lx = L[L.vid.isin(v) & ~L.missing.astype(bool)]
        D = from_real(Lx)
        G, Dd = per_trip_segment(D)
        # 도착 30분은 '운행 끝 상승' 칸을 뺀 값을 따로 낸다(화물이 실린 동안의 위험에 가까움)
        G = pd.concat([G, G[(G.seg_time == "도착 30분") & ~G.end_rise].assign(seg_time="도착 30분(운행 끝 상승 제외)")], ignore_index=True)
        print(f"[{pn}] 운행 끝까지 오르는 칸 비율:", G[G.seg_time == "도착 30분"].groupby("kind").end_rise.mean().round(3).to_dict())
        r = rates(G, "seg_time"); lo, hi = bootstrap(G, "seg_time")
        out = r.copy()
        for c in ["범위밖_비율", "시간당_새이탈", "상한초과_℃분_시간당", "30분안_이탈확률"]:
            out[c + "_95"] = [f"{lo.loc[i, c]:.3f}~{hi.loc[i, c]:.3f}" for i in r.index]
        out = out.reset_index(); out.insert(0, "구간", pn)
        allrows.append(out)
        print(f"\n[{pn} 구간] 운행 구간별 위험"); print(out.drop(columns=["구간"]).round(3).to_string(index=False))
        dec = rates(Dd, "decile").reset_index(); dec.insert(0, "구간", pn)
        dec.round(4).to_csv(os.path.join(OUT, f"운행10등분_위험_{pn}.csv"), index=False, encoding="utf-8-sig")
        print(f"[{pn}] 운행 시간 10등분 — 30분 안 이탈 확률(냉장/냉동):")
        print(dec.pivot_table(index="decile", columns="kind", values="30분안_이탈확률").round(3).T.to_string())
        # 채널 유형별(실데이터 분류 규칙)
        G2 = G.merge(R[["vid", "ch", "cls", "chronic_type"]].rename(columns={"vid": "trip"}), on=["trip", "ch"], how="left")
        G2["유형"] = np.where(G2.cls == "chronic", "상시:" + G2.chronic_type.astype(str), G2.cls)
        ty = rates(G2.assign(kind=G2.kind + "|" + G2.유형), "seg_time")
        ty.round(4).to_csv(os.path.join(OUT, f"구간별_위험_유형별_{pn}.csv"), encoding="utf-8-sig")
    pd.concat(allrows).round(4).to_csv(os.path.join(OUT, "구간별_위험.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
