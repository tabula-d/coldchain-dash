"""평가 구간을 연 뒤의 사후 계산(판정 아님, 2026-12-01). 등록 판정(Holm_판정.json)은 바꾸지 않는다.

1) Holm 묶음 나누기 민감도: 실데이터 가설(H1·H2·H2′)과 시뮬레이터 가설(H3·H5·H3c·H5c)을 따로 Holm.
   H3c는 엄격한 p(2p)·BCa p·둘 다를 넣은 변형도 계산.
2) H1 재검증 검정력: 평가 구간 포착 차이와 그 부트스트랩 구간으로 표준오차를 어림하고,
   기준(포착 차이 하한 > −5%p)을 검정력 80%로 넘는 데 필요한 운행 수를 계산(정규 근사, 운행 수에 반비례하는 분산 가정).
읽는 파일: 이도겸/data/Holm_판정.json, data/alarm/H1_판정_봉인.json, data/alarm/H1_판정_검증_예행.json, out/routesim/h3c_method_check.json
쓰는 파일: 이도겸/data/사후_민감도_검정력.json
실행: PYTHONPATH=. .venv/Scripts/python -m 이도겸.posthoc_sealed
"""
import json
import os

from scipy.stats import norm

from 이도겸.sealguard import require_open

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = os.path.join(HERE, "data")
MARGIN = 0.05                 # 등록 기준: 포착 차이 하한 > −5%p
POWER = 0.80
MONTHS = 3                    # [가정] 실데이터는 3개월(data/raw/temperature_3months.csv)
SEALED_SHARE = 0.20           # 평가 구간 = 운행번호 80~100%


def jl(*p):
    return json.load(open(os.path.join(*p), encoding="utf-8"))


def holm(P):
    ks = sorted(P, key=P.get)
    out, run = {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * P[k]))
        out[k] = round(run, 4)
    return out


def main():
    require_open("사후 민감도·검정력")
    H = jl(D, "Holm_판정.json")
    P = {k: max(v["p"], 1 / 2001) for k, v in H.items() if not k.startswith("_")}
    real, sim = ("H1", "H2", "H2′"), ("H3", "H5", "H3c", "H5c")
    res = {"_주": "사후 계산 — 판정 아님. 등록 판정은 Holm_판정.json(7개 한 묶음).",
           "등록_7개": {k: H[k]["holm_p"] for k in P},
           "실데이터_3개": holm({k: P[k] for k in real}),
           "시뮬레이터_4개": holm({k: P[k] for k in sim})}
    hm = jl(ROOT, "out", "routesim", "h3c_method_check.json")
    lo, hi = hm["H3c_p_BCa_범위"]
    var = {"2p": 2 * P["H3c"], "BCa_하": lo, "BCa_상": hi, "2p×BCa_하": 2 * lo, "2p×BCa_상": 2 * hi}
    res["H3c_변형_시뮬레이터_4개"] = {k: dict(p=round(min(v, 1), 4), holm_p=holm(dict({s: P[s] for s in sim}, H3c=min(v, 1)))["H3c"]) for k, v in var.items()}

    s, v = jl(D, "alarm", "H1_판정_봉인.json"), jl(D, "alarm", "H1_판정_검증_예행.json")
    n = int(s["운행수"])
    se = (s["포착차이_상"] - s["포착차이_하"]) / (2 * norm.ppf(0.975))
    per_month = n / SEALED_SHARE / MONTHS
    zb = norm.ppf(POWER)
    rows = []
    for eff_lab, eff in (("평가 구간 효과", s["포착차이"]), ("검증 구간 효과(낙관)", v["포착차이"])):
        for a_lab, a in (("H1 하나만(단측 0.05)", 0.05), ("이번과 같은 보정(0.05/4)", 0.0125)):
            need = n * (se * (norm.ppf(1 - a) + zb) / (eff + MARGIN)) ** 2
            rows.append(dict(효과_가정=eff_lab, 효과=round(eff, 4), 유의수준=a_lab, 필요_운행=int(round(need, -1)),
                             개월=round(need / per_month, 2)))
    res["H1_검정력"] = dict(평가구간_운행=n, 포착차이=round(s["포착차이"], 4), 표준오차_어림=round(se, 4),
                         현재_p_b=s["p_b"], 정규근사_p_b=round(float(norm.sf((s["포착차이"] + MARGIN) / se)), 4),
                         한달_운행_어림=int(round(per_month)), 검정력=POWER, 표=rows)
    json.dump(res, open(os.path.join(D, "사후_민감도_검정력.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
