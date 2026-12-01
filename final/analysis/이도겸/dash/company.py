"""회사(운영) 화면에 쓰는 결과를 다른 작업 폴더에서 읽어 운행별로 붙인다. 계산 규칙은 그쪽 코드를 그대로 부른다.

  제안 경보 체계  이도겸/alarm (결정 J ①~⑤). 권고안 = '제안 체계 변형 ①+A(안정 칸)+B(모든 칸)+③', 관제 화면은 같은 칸 10분 병합.
                  ① 신호가 켜진 칸의 그 뒤 경보는 관리자 대기열(실시간 아님). 값(문턱·예산)은 alarm/params.json(검증 구간에서 고른 값).
                  기준선 = 회사 회신 규칙(이탈 기록 즉시 + 같은 차량 20분, coldeye current_rule).
  할 일 카드·관제 부하·비교 표  이도겸/data/alarm/*.csv
  손실 번역(원)   이도겸/data/losslink/번역표_묶음별.csv 의 '원_공기1000℃·분당'(묶음·용도·시나리오별 계수)
  위험 점수       이도겸/data/alarm/E_위험점수_운행_0-80.csv (지표: ① 100℃·분당 1점 + 긴 이탈 1건당 1점 + 설정 문제 칸 1점)
  역할별 탭(결정 N) 기사 카드·화주 손실 번역(role_tables), 배차·계획 = out/routesim 회복 표·reweight.csv·surr/추천기_fresh.json(dispatch_tables)

모두 실데이터 0~80%(학습·검증 구간)만 쓴다. 봉인 구간(운행번호 80~100%)은 읽지 않는다.
다른 폴더의 코드·표가 바뀌거나 없으면 그 부분만 빠지고 화면은 현행 규칙만으로 돈다(오류는 화면에 문구로 보인다).
"""
import json
import os
import pickle

import numpy as np
import pandas as pd

from 이도겸.dash.runlog import ROOT

ALARM = os.path.join(ROOT, "이도겸", "data", "alarm")
LOSSL = os.path.join(ROOT, "이도겸", "data", "losslink")
TYPES = ["① 설정 점검", "② A 예고", "② B 지속", "③ 누적 노출"]
_cache = {}


def _csv(name, base=ALARM):
    p = os.path.join(base, name)
    return pd.read_csv(p, encoding="utf-8-sig") if os.path.exists(p) else None


PRESETS = {"sens": (0.8, 10, 100), "calm": (None, 15, 500)}   # 경보 설정 빠른 선택(A 문턱 배수, B 지속 분, ③ 예산) — index.html TH_PRE 와 같음. 제안 기본값 = params.json


def proposal():
    """운행별 제안 경보(관제), 관리자 대기열, 기준선(회사 규칙). 처음 한 번 30~60초. 원자료 전체(봉인 행 포함)를 메모리에 읽지만, 내보내는 값은 학습·검증 구간뿐이다(감사 B-65)."""
    if "p" in _cache:
        return _cache["p"]
    try:
        from 이도겸.alarm import data as D
        from 이도겸.alarm import run as R
        P = json.load(open(R.PARAMS, encoding="utf-8"))
        clf = pickle.load(open(os.path.join(D.CACHE, "modelA.pkl"), "rb"))
        raw, L, _ = D.load()
        ids = D.split_ids(raw, L)
        disp, mgr, base, part = [], [], [], {}
        pre = {k: dict(disp=[], mgr=[]) for k in PRESETS}
        opened = os.path.exists(os.path.join(ROOT, "이도겸", "data", "봉인_열기기록.json"))
        for nm in ("학습", "검증") + (("봉인",) if opened else ()):     # 평가 구간을 연 뒤에는 그 운행에도 제안 경보를 붙인다
            E, G = D.grid_part(L, ids[nm], nm)
            setup = R.setup_alerts(R.setup_signal(ids[nm]), G)
            sA, Es1 = R.score_A_rows(clf, G), R.stable_events(E, G).assign(stable0=True)
            for k, (fa, bm, bg) in PRESETS.items():            # 경보 설정 '빠른 선택'을 관제·알림 화면에 적용(thr_grid 와 같은 규칙)
                parts = []
                if fa:
                    parts.append(R.route(R.alerts_A(G, sA, {kk: v * fa for kk, v in P["thrA"].items()}), setup))
                if bm:
                    parts.append(R.route(R.alerts_B(G, Es1, {"chilled": bm + 1e-12, "frozen": bm + 1 + 1e-12}), setup))
                if bg:
                    parts.append(R.route(R.alerts_cum(G, {"chilled": bg, "frozen": bg}), setup))
                pre[k]["disp"].append(R.dispatch_merge(pd.concat([setup] + [p_[0] for p_ in parts], ignore_index=True)))
                pre[k]["mgr"].append(pd.concat([p_[1] for p_ in parts], ignore_index=True) if parts else setup.iloc[:0])
            A = R.alerts_A(G, sA, P["thrA"])
            Ball = R.alerts_B(G, Es1, P["thrB_all"])
            C3 = R.alerts_cum(G, P["budget3"])
            dA, mA = R.route(A, setup)
            dB, mB = R.route(Ball, setup)
            d3, m3 = R.route(C3, setup)
            disp.append(R.dispatch_merge(pd.concat([setup, dA, dB, d3])))
            mgr.append(pd.concat([mA, mB, m3]))
            base.append(R.baseline(L, ids[nm]))
            part.update({int(t): nm for t in ids[nm]})
        res = dict(ok=True, disp=pd.concat(disp, ignore_index=True), mgr=pd.concat(mgr, ignore_index=True),
                   base=pd.concat(base, ignore_index=True), part=part, params=P, seal_from=int(ids["봉인"].min()),
                   pre={k: dict(disp=pd.concat(v["disp"], ignore_index=True), mgr=pd.concat(v["mgr"], ignore_index=True)) for k, v in pre.items()})
    except Exception as e:          # 다른 작업 폴더가 바뀌는 중일 수 있다
        res = dict(ok=False, error=f"{type(e).__name__}: {e}")
    _cache["p"] = res
    return res


def coef():
    """{(용도, 시나리오, 묶음키): 원/공기 1,000℃·분}. 묶음키 = ①긴 ①짧은 ①기타 ②긴 ②짧은."""
    t = _csv("번역표_묶음별.csv", LOSSL)
    if t is None:
        return {}
    out = {}
    for g, u, sc, v in zip(t.묶음.astype(str), t.용도, t.시나리오.astype(str), t["원_공기1000℃·분당"]):
        key = "①" if g.startswith("①") else "②" if g.startswith("②") else None
        if key is None or v != v:
            continue
        key += "긴" if "긴" in g else "짧은" if ("짧" in g and "예냉" not in g) else "기타"
        out[(u, "일반" if "일반" in sc else "검수", key)] = float(v)
    return out


def tables():
    """운영 화면의 고정 표들(검증 구간 값). 없으면 None."""
    if "t" in _cache:
        return _cache["t"]
    out = {}
    cmp_ = _csv("경보비교_0-80.csv")
    if cmp_ is not None:
        v = cmp_[cmp_.구간 == "검증"]
        out["cmp"] = v[["방식", "경보_10h", "포착률", "포착률_등록", "리드_중앙", "℃분_덮음", "관리자대기열_10h", "비고"]].where(v.notna(), None).to_dict("records")
    fin = _csv("경보비교_봉인.csv")                                       # 보류해 둔 평가 구간(최종, 12-01 열기) — 요약 표만
    if fin is not None:
        out["cmp_final"] = fin[["방식", "경보_10h", "포착률", "포착률_등록", "리드_중앙"]].where(fin.notna(), None).to_dict("records")
        tr = cmp_[cmp_.구간 == "학습"]                                # 실험 감사 E5: 학습 구간 포착(우위가 검증 구간에만 있는지 보이기)
        out["cmp_train"] = tr[["방식", "포착률_등록"]].where(tr.notna(), None).to_dict("records")
    fl = _csv("④관제부하_차량수_검증.csv")
    if fl is not None:
        out["fleet"] = fl.where(fl.notna(), None).to_dict("records")
    cards = _csv("④기사_할일카드.csv")
    if cards is not None:
        out["cards"] = cards.where(cards.notna(), None).to_dict("records")
    ty = _csv("④제안체계_유형별_경보_검증.csv")
    if ty is not None:
        out["types"] = ty.to_dict("records")
    # 경보 설정 화면: 누적 노출 예산 곡선, 재알림 방식 비교, 출발 설정 점검 성능(검증 구간), 기록 신뢰(0~80%)
    for key, f in (("budget", "③누적노출_예산곡선_검증.csv"), ("realert", "⑤재알림_비교_검증.csv"), ("thr_grid", "기준값_격자_검증.csv"),
                   ("setup_perf", "①설정점검_성능.csv"), ("quality", "기록신뢰_실데이터_0-80.csv")):
        t = _csv(f)
        if t is not None:
            out[key] = t.astype(object).where(t.notna(), None).to_dict("records")
    try:
        out["params"] = json.load(open(os.path.join(ALARM, "params.json"), encoding="utf-8"))
    except OSError:
        pass
    for name, where, key in (("H1_판정_봉인.json", "봉인", "h1"), ("H1_판정_검증_예행.json", "검증 예행", "h1_val")):   # 최종(평가 구간)과 검증 구간 예행을 따로
        p = os.path.join(ALARM, name)
        if os.path.exists(p):
            out[key] = dict(json.load(open(p, encoding="utf-8")), _구간=where)
    if "h1" not in out and "h1_val" in out:
        out["h1"] = out["h1_val"]
    tr = _csv("번역표_묶음별.csv", LOSSL)
    if tr is not None:
        tot = tr[tr.묶음.astype(str).str.startswith("합계")]
        out["krw100"] = tot[["용도", "시나리오", "원_100운행", "원_100운행_5", "원_100운행_95"]].to_dict("records")
    _cache["t"] = out
    return out


def risk_scores():
    out = {}
    for f in ("E_위험점수_운행_0-80.csv", "E_위험점수_운행_봉인.csv"):    # 평가 구간은 열기 뒤 같은 함수(indicators.risk_score, 운행별 계산)로 만든 파일
        t = _csv(f)
        if t is not None:
            out.update(dict(zip(t.trip.astype(int), t.점수.astype(float))))
    return out


# ---------------------------------------------------------------- 경로·배차 시뮬레이터(이도겸/routesim, 결정 G)
ROUTE = os.path.join(ROOT, "out", "routesim")
POLICY = {"P1": "지금의 루티식(거리·업무시간)", "P1R": "루티식 + 운영 규칙", "P2": "거리 + 정차당 고정 벌점(문헌)",
          "P3": "온도 위험 인지(우리)", "P4a": "현장 관행", "P4b": "지침 준수"}
ROUTE_TYPES = {"T1": "식자재(수도권 광역)", "T2": "급식(근거리·검수 시각)", "T3": "프랜차이즈(장거리)", "T5": "새벽배송(확장)", "T6": "간선(선택)"}
ROUTE_MET = [("cmin", "공기 ℃·분"), ("n_long", "긴 이탈 수"), ("loss_won", "화물 손실"), ("km", "주행 km"), ("co2_kg", "CO₂"),
             ("wait_min", "대기 분"), ("idle_h", "공회전 h"), ("work_min", "업무 분"), ("late_min", "지각 분")]


def route_tables():
    """정책 비교: 요약 표(compare_요약.csv·판정 json)가 있으면 그것, 없으면 진행 중 원자료에서 정책별 평균의 루티식 대비 %.
    시뮬레이터 결과는 절대값이 아니라 상대 차이로만 말한다(routesim 설계 6-1)."""
    import glob
    out = dict(policy=POLICY, types=ROUTE_TYPES, metrics=[dict(k=k, name=n) for k, n in ROUTE_MET])
    try:
        import re as _re                                         # v4 확정 실행(난수 80000번대)으로 — 배정 민감도·강건성 파일은 빼기
        fs = [f for f in glob.glob(os.path.join(ROUTE, "compare_T?_80000_*.csv")) if not _re.search(r"_(a\d+|r\d)_", os.path.basename(f))]
        if fs:
            R = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in fs], ignore_index=True)
            out["live_seed"] = 80000
            rows = []
            for (t, p), g in R.groupby(["type", "policy"]):
                base = R[(R.type == t) & (R.policy == "P1") & R.scen.isin(g.scen)]
                r = dict(type=t, policy=p, n=int(g.scen.nunique()))
                for k, _ in ROUTE_MET:
                    if k in g and len(base):
                        b = base[k].mean()
                        r[k] = float((g[k].mean() - b) / b) if b else None      # 루티식 대비 비율
                        r[k + "_d"] = float(g[k].mean() - b)                   # 차이(대기·지각 분처럼 기준이 0일 때)
                rows.append(r)
            out["live"] = rows
            # 돈 손실이 어느 경로에서 나가나(지금 방식 P1, 경로 A~E 몫) · 냉장 동결 피해와 외기(상대 비교로만)
            PATHS = [c for c in R if c.startswith("loss_") and c[5:6] in "ABCDE" and c[6:7] == "_"]
            base = R[R.policy == "P1"]
            if PATHS and len(base):
                out["loss_paths"] = [dict(type=t, n=int(g.scen.nunique()), share={c[5:]: float(g[c].sum() / max(float(g[PATHS].to_numpy().sum()), 1e-9)) for c in PATHS})
                                     for t, g in base.groupby("type")]
                D = "loss_D_동결피해"
                ch = base[base.kind == "chilled"]
                if D in ch and "amb" in ch and len(ch):
                    totD = max(float(ch[D].sum()), 1e-9)
                    out["freeze_amb"] = [dict(band=lab, n=int(len(x)), share=float((x[D] > 0).mean()), dshare=float(x[D].sum() / totD),
                                              dfrac=float(x[D].sum() / max(float(x.loss_won.sum()), 1e-9)))
                                         for lo, hi, lab in ((-99, 0, "0℃ 이하"), (0, 10, "0~10℃"), (10, 20, "10~20℃"), (20, 99, "20℃ 넘게"))
                                         for x in [ch[(ch.amb > lo) & (ch.amb <= hi)]] if len(x)]
        s = os.path.join(ROUTE, "compare_요약.csv")
        if os.path.exists(s):
            S = pd.read_csv(s, encoding="utf-8-sig")
            out["summary"] = S.where(S.notna(), None).to_dict("records")
        j = os.path.join(ROUTE, "compare_판정.json")
        if os.path.exists(j):
            out["verdict"] = json.load(open(j, encoding="utf-8"))
        hf = os.path.join(ROOT, "이도겸", "data", "Holm_판정.json")     # 평가 구간을 연 뒤의 최종 판정(Holm 7개)
        if os.path.exists(hf):
            HJ = json.load(open(hf, encoding="utf-8"))
            out["final"] = {k: dict(판정=v["판정"], p=v["p"], holm_p=v["holm_p"], 자기기준=v.get("자기기준"), 전제=v.get("전제"))
                            for k, v in HJ.items() if not k.startswith("_")}
            out["final_sens"] = HJ.get("_민감도_H3c")
        j30 = os.path.join(ROUTE, "compare_판정_30000.json")        # v3 확증(H3b·H5b) — 변경 19로 보고만(판정 칩에 섞지 않음)
        if os.path.exists(j30):
            out["verdict_v3"] = json.load(open(j30, encoding="utf-8"))
        j80 = os.path.join(ROUTE, "compare_판정_80000.json")        # v4 확정(H3c·H5c, 변경 19·20, 씨드 80000번대)
        if os.path.exists(j80):
            out.setdefault("verdict", {}).update(json.load(open(j80, encoding="utf-8")))
        s80 = os.path.join(ROUTE, "compare_요약_80000.csv")
        if os.path.exists(s80):
            S80 = pd.read_csv(s80, encoding="utf-8-sig")
            out["summary80"] = S80.where(S80.notna(), None).to_dict("records")
        ph = os.path.join(ROOT, "이도겸", "data", "사후_민감도_검정력.json")      # 사후 검정력(파일럿 표본 크기) — 다음 단계 카드
        if os.path.exists(ph):
            out["posthoc"] = json.load(open(ph, encoding="utf-8"))
        dv = os.path.join(ROUTE, "dispatch_v4.json")                 # v4 정책 짝 비교(돈 손실·℃·분, 가중 없음) — routesim/dispatch_v4_summary.py
        if os.path.exists(dv):
            out["dispatch_v4"] = json.load(open(dv, encoding="utf-8"))["rows"]
        ab = os.path.join(ROUTE, "ablation_v4.json")                  # P3+ 효과 나누기(운영 수단 대 고르기, 사후 탐색) — 유형별 권고 카드용
        if os.path.exists(ab):
            out["ablation"] = json.load(open(ab, encoding="utf-8"))
        rv = os.path.join(ROUTE, "robust_v4_요약.csv")              # v4 강건성(R1·R2·R3·배정 민감도, 변경 20·21)
        if os.path.exists(rv):
            RV = pd.read_csv(rv, encoding="utf-8-sig")
            out["robust_v4"] = RV.where(RV.notna(), None).to_dict("records")
        tc = os.path.join(ROUTE, "tail_check_v4.json")              # 변경 21: 반품 꼬리 점검
        if os.path.exists(tc):
            out["tail_v4"] = json.load(open(tc, encoding="utf-8"))
        rt = os.path.join(ROUTE, "recovery_table.csv")
        if os.path.exists(rt):
            T = pd.read_csv(rt, encoding="utf-8-sig")
            out["recovery"] = T[["kind", "amb", "open_min", "unit_off", "need_min", "need_p90", "exceed_share", "cannot_hold_share", "n"]].to_dict("records")
        pf = next((os.path.join(ROUTE, f) for f in ("patterns_sealed.csv", "patterns_v4_val.csv", "patterns_v2.csv", "patterns_final.csv")
                   if os.path.exists(os.path.join(ROUTE, f))), os.path.join(ROUTE, "patterns_final.csv"))   # 시뮬레이터 v4 검증 구간(없으면 v2, v1)
        out["patterns_file"] = os.path.basename(pf)
        for key, fn in (("h3c_method", os.path.join(ROUTE, "h3c_method_check.json")), ("missing_base", os.path.join(ROOT, "out", "explore16", "missing_base.json"))):
            if os.path.exists(fn):                       # 화면 문장 연동용(H3c p의 BCa 범위, 실데이터 결측률·B 문턱·0~80% 운행 수)
                out[key] = json.load(open(fn, encoding="utf-8"))
        mc = os.path.join(ROOT, "out", "explore16", "missing_robust.csv")          # 감사 6-D17: 칸마다 따로 지운 실행(센서 고장은 여기에만)
        if os.path.exists(mc):
            MC = pd.read_csv(mc, encoding="utf-8-sig")
            out["missing_e5_ch"] = MC.groupby(["상황", "값", "방식"], sort=False)[["지운비율", "경보_10h", "포착률_등록"]].mean().reset_index().to_dict("records")
        mj = os.path.join(ROOT, "out", "explore16", "missing_robust_joint.csv")   # E5 결측 강건성(변경 22, 검증 구간, 두 칸 함께 지움)
        if os.path.exists(mj):
            MJ = pd.read_csv(mj, encoding="utf-8-sig")
            out["missing_e5"] = MJ.groupby(["상황", "값", "방식"], sort=False)[["지운비율", "경보_10h", "포착률_등록"]].mean().reset_index().to_dict("records")
        if os.path.exists(pf):
            P = pd.read_csv(pf, encoding="utf-8-sig")
            out["patterns"] = P.where(P.notna(), None).to_dict("records")
    except Exception as e:          # 다른 세션이 쓰는 중일 수 있다
        out["error"] = f"{type(e).__name__}: {e}"
    out.update(dispatch_tables())
    return out


def _ci(s):
    """reweight.csv의 '감소' 칸 "(np.float64(7.1), 4.3, 9.7)" → [7.1, 4.3, 9.7] (값 그대로)."""
    v = str(s).replace("np.float64(", "").replace("(", "").replace(")", "").split(",")
    return [float(x) for x in v] if len(v) == 3 else None


def dispatch_tables():
    """배차·계획 탭(결정 N): 이미 있는 시뮬레이터 결과 파일만 읽는다(새 계산 없음). 시뮬레이터 탐색(사후)·상대 비교."""
    out = {}
    try:
        p = os.path.join(ROUTE, "recovery_table_rise.csv")
        if os.path.exists(p):       # 칸 · 외기 · 기록에 보이는 오른 폭(℃) → 회복 분 중앙·90% 분위
            T = pd.read_csv(p, encoding="utf-8-sig")
            out["recovery_rise"] = [dict(kind=k, amb=float(a), rise=str(w), med=float(m), p90=float(q), n=int(n))
                                    for k, a, w, m, q, n in zip(T.kind, T.amb, T["폭"], T["중앙"], T["p90"], T.n)]
        p = os.path.join(ROUTE, "reweight.csv")
        if False and os.path.exists(p):                       # v2 실제 길이 가중(℃·분) — v4 화면으로 바꿔 내보내지 않음(파일은 기록으로 둠)       # 감소 = ℃·분 감소율 %(음수 = 늘어남), [추정, 95% 하, 상]
            T = pd.read_csv(p, encoding="utf-8-sig")
            out["reweight"] = [dict(w=w, scope=s, cmp=c, n=int(n), ci=_ci(v)) for w, s, c, n, v in zip(T["가중"], T["범위"], T["비교"], T["시나리오"], T["감소"])]
        p = os.path.join(ROUTE, "surr", "추천기_fresh.json")
        if False and os.path.exists(p):                       # v2 대리 모델 추천기 — 기준 미달로 쓰지 않음(유형별 권고는 ablation_v4)       # GRU 추천기, 새 시나리오(11000~11499), 가중 전
            out["recommender"] = json.load(open(p, encoding="utf-8"))
    except Exception as e:
        out["dispatch_error"] = f"{type(e).__name__}: {e}"
    return out


def role_tables():
    """기사·화주 리포트 탭(결정 N)의 고정 표. 데이터셋과 상관없이 같은 값(실데이터 0~80% 결과 파일). 봉인 구간 파일은 읽지 않는다."""
    out = {}
    cards = _csv("④기사_할일카드.csv")
    if cards is not None:
        out["cards"] = cards.where(cards.notna(), None).to_dict("records")
    tr = _csv("번역표_묶음별.csv", LOSSL)
    if tr is not None:
        cols = ["용도", "시나리오", "묶음", "사건수", "공기_℃·분", "겉면_℃·분", "속_℃·분", "원_100운행", "원_100운행_5", "원_100운행_95", "원_사건당"]
        cols += [c for c in tr.columns if c.startswith("부담_")]
        out["chain"] = tr[cols].where(tr[cols].notna(), None).to_dict("records")
    ck = _csv("구간점검_학습검증.csv", LOSSL)
    if ck is not None:                                            # 번역표가 쓴 운행 수(학습+검증, team_def 기준)
        out["chain_trips"] = int(ck.drop_duplicates("구간").운행.sum())
    try:                                                          # 감사 B-60: 운행당 화물 가치(가정값)는 손실 모델 상수에서 읽는다
        from 이도겸.loss.evidence_model import CARGO_VALUE_WON
        out["cargo_won"] = float(sum(CARGO_VALUE_WON) / 2)
    except Exception:
        pass
    LOSSD = os.path.join(ROOT, "이도겸", "data", "loss")          # 급식형 칸(설정 0℃ 초과~3.9℃) 손실·정책 — loss/school_pool·school_policy, 0~80%
    sp = _csv("검수형_급식형칸_0-80.csv", LOSSD)
    if sp is not None:
        out["school_pool"] = sp.where(sp.notna(), None).to_dict("records")
    spp = _csv("정책_비교_급식형칸_0-80.csv", LOSSD)
    if spp is not None:
        out["school_policy"] = spp.where(spp.notna(), None).to_dict("records")
    aw = _csv("내내범위밖_따로.csv", LOSSL)
    if aw is not None:
        out["always"] = aw.where(aw.notna(), None).to_dict("records")
    return out


def indicator_table():
    t = _csv("E_지표비교_0-80.csv")
    return None if t is None else t.where(t.notna(), None).to_dict("records")
