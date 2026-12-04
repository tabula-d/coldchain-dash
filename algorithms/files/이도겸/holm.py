"""핵심 가설 7개(H1·H2·H2′·H3·H5·H3c·H5c) Holm 보정 (2026-11-30, 사전 등록 2절·변경 5·변경 13-1·변경 19).

p값 정의(변경 5): 부트스트랩 한쪽 p.
  H1  = 이도겸/data/alarm/H1_판정_봉인.json 의 p_H1 (감소율 ≤ 0, 포착 차이 ≤ −5%p 중 큰 값)
  H2  = 이도겸/data/h2/H2v2_봉인_요약.csv 의 b-a_p, 실데이터 10%·25% 중 큰 값
  H2′ = 같은 표 b-c_p, 10%·25% 중 큰 값
  H3·H5 = out/routesim/compare_판정.json 의 p (T1~T3 중 두 번째로 작은 유형 p)
  H3b·H5b = out/routesim/compare_판정_30000.json (v3 확정 — 변경 19로 Holm 묶음에서 빠짐, 보고만)
  H3c·H5c = out/routesim/compare_판정_80000.json 의 p (같은 정의, 시뮬레이터 v4 확정 난수 80000번대 — 변경 19)
판정: 가설마다 자기 통과 기준(점추정·구간 조건)을 만족하고, Holm 조정 p < 0.05 여야 '통과'.
H3·H5·H3c·H5c(시뮬레이터)는 전제(처음 규칙 패턴 1·2·5 — routesim/premise.py, 봉인 구간 패턴)도 충족해야 한다. 패턴 결과가 없으면 '대기', 전제 미충족이면 '미통과'(전제 칸에 적음).
없는 값은 '대기'로 적는다(봉인 구간을 열기 전에는 H1·H2·H2′가 대기).
7개가 다 모이기 전: Holm 조정 p는 비우고, 자기 기준 미충족만 '미통과', 나머지는 '대기'. 참고로 holm_p_상한 = min(1, 7p)(Holm 조정 p는 이 값을 넘지 않음).
실행: python -m 이도겸.holm → 이도겸/data/Holm_판정.json
"""
import json
import os
import sys

import pandas as pd

from 이도겸.routesim import premise as PR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "이도겸", "data")


def load():
    P, OK = {}, {}
    f1 = os.path.join(D, "alarm", "H1_판정_봉인.json")
    if os.path.exists(f1):
        j = json.load(open(f1, encoding="utf-8")); P["H1"] = j["p_H1"]; OK["H1"] = j["통과"]
    f2 = os.path.join(D, "h2", "H2v2_봉인_요약.csv")
    if os.path.exists(f2):
        S = pd.read_csv(f2); S = S[S.실데이터비율.isin([0.10, 0.25])]
        P["H2"] = float(S["b-a_p"].max()); OK["H2"] = bool((S["b-a_95하한"] > 0).all())
        P["H2′"] = float(S["b-c_p"].max()); OK["H2′"] = bool((S["b-c_95하한"] > 0).all())
    f3 = os.path.join(ROOT, "out", "routesim", "compare_판정.json")
    if os.path.exists(f3):
        j = json.load(open(f3, encoding="utf-8"))
        for h in ("H3", "H5"):
            if h in j:
                P[h] = j[h]["p"]; OK[h] = j[h]["잠정_통과"]
    f4 = os.path.join(ROOT, "out", "routesim", "compare_판정_80000.json")
    if os.path.exists(f4):
        j = json.load(open(f4, encoding="utf-8"))
        for h in ("H3c", "H5c"):
            if h in j:
                P[h] = j[h]["p"]; OK[h] = j[h]["잠정_통과"]
    return P, OK


def holm(P, alpha=0.05):
    items = sorted(P.items(), key=lambda kv: kv[1]); m = len(items); adj, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); adj[k] = run
    return adj


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    P, OK = load()
    allh = ["H1", "H2", "H2′", "H3", "H5", "H3c", "H5c"]          # 변경 19: H3b·H5b(v3) 대신 H3c·H5c(v4)
    if len(P) < len(allh):
        print("대기 중인 가설:", [h for h in allh if h not in P], "— Holm은 7개가 다 모였을 때만 확정(지금 값은 참고)")
    SIM = ("H3", "H5", "H3c", "H5c")
    prem = PR.judge()                                   # 봉인 구간 패턴(없으면 None)
    if prem is not None and str(prem.get("판정구간")) != "봉인":   # 변경 23(감사 A-13): 봉인 구간 패턴이 아니면 전제 판정으로 쓰지 않는다
        print("전제 파일의 판정구간이 '봉인'이 아님:", prem.get("판정구간"), "— 대기로 둔다"); prem = None
    for h in list(P):                                   # 변경 23(감사 A-25): 부트스트랩 B회 중 0이면 p = 0이 아니라 1/(B+1)을 하한으로(판정 영향 없음)
        if P[h] is not None and P[h] <= 0:
            P[h] = 1 / 2001
    full = len(P) == len(allh) and prem is not None
    adj = holm(P) if full else {}             # 7개가 다 모이기 전에는 일부만으로 Holm을 계산하지 않는다(11-30 점검: 일부 묶음은 덜 보수적)
    def verdict(h):
        if h not in P:
            return "대기"
        if not OK[h] or (h in SIM and prem is not None and not prem["통과"]):
            return "미통과"
        return ("통과" if adj[h] < 0.05 else "미통과") if full else "대기"
    out = {h: dict(p=P.get(h), holm_p=adj.get(h), holm_p_상한=(min(1.0, len(allh) * P[h]) if h in P else None), 자기기준=OK.get(h),
                   전제=(None if prem is None else prem["통과"]) if h in SIM else None, 판정=verdict(h)) for h in allh}
    out["_전제"] = prem
    hm = os.path.join(ROOT, "out", "routesim", "h3c_method_check.json")       # 감사 6-21: 엄격한 p(2 × 두 번째 p)·BCa p로 바꾼 Holm 민감도(보고만)
    if full and "H3c" in P:
        sens = {}
        for lab, val in (("2p", min(1.0, 2 * P["H3c"])),) + ((("BCa_하", json.load(open(hm, encoding="utf-8"))["H3c_p_BCa_범위"][0]), ("BCa_상", json.load(open(hm, encoding="utf-8"))["H3c_p_BCa_범위"][1])) if os.path.exists(hm) else ()):
            P2 = dict(P); P2["H3c"] = val; sens[lab] = dict(p=val, holm_p=holm(P2)["H3c"])
        if os.path.exists(hm):                                   # 실험 감사 1-4: 두 엄격화를 함께(2 × BCa p)
            for lab, val in (("2p×BCa_하", min(1.0, 2 * json.load(open(hm, encoding="utf-8"))["H3c_p_BCa_범위"][0])), ("2p×BCa_상", min(1.0, 2 * json.load(open(hm, encoding="utf-8"))["H3c_p_BCa_범위"][1]))):
                P2 = dict(P); P2["H3c"] = val; sens[lab] = dict(p=val, holm_p=holm(P2)["H3c"])
        out["_민감도_H3c"] = sens
    out["_주"] = "H3·H5·H3c·H5c는 봉인 구간 패턴 전제(처음 규칙: 패턴 1·2·5, 변경 19) 판정 전이면 잠정. H3b·H5b(v3)는 Holm 밖, 보고만. H3·H3c의 G5 부호 조건은 compare_analyze 가 '잠정_통과'에 넣는다(g5_요약*.csv). H3·H5(v2 결과)의 전제도 v4 시뮬레이터 봉인 패턴으로 대신 판정한다(둘 다 자기 기준 미통과라 판정 영향 없음). p가 0으로 저장된 값은 1/2001로 둔다."
    json.dump(out, open(os.path.join(D, "Holm_판정.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
