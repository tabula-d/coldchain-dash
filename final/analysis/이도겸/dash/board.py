"""'한눈에'·배차 예시 지도·'신뢰도' 화면 자료(데이터셋과 무관한 고정 자료). 새 계산 없이 파일만 읽는다.

  배차 예시    out/routesim/dash_demo.json (이도겸/routesim/dash_export.py 가 만든다. 1분 온도 기록 temp 는 화면에 안 써서 뺀다)
  변경 기록    이도겸/사전등록_2026-11-29.md 의 '## 변경 기록' 아래 '### ' 제목(날짜 — 제목 (시점 · 결정))
  가설 목록    같은 문서 '## 1.' 아래 '### H…' 제목
  패턴 검증    out/routesim/patterns_v4_val.csv (시뮬레이터 v4, 검증 구간 — 없으면 patterns_v2.csv, patterns_final.csv)
  가설 상태    Holm 결과(이도겸/data/Holm_판정.json 또는 out/ 아래 Holm*판정*.json)가 있으면 그것, 없으면 각 가설의 현재 근거 파일
  검토 기록    이도겸/dash/trust_notes.json (손으로 적는 작은 표)

build.py 는 extra.json 으로, server.py 는 /api/extra 로 낸다. 파일이 없거나 열 이름이 바뀌면 그 부분만 빠지고 errors 에 이유가 남는다.
회사 운행 원자료는 읽지 않는다(이미 집계된 결과 파일만).
"""
import datetime as dt
import glob
import json
import os
import re

import pandas as pd

from 이도겸.dash.runlog import ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
ROUTE = os.path.join(ROOT, "out", "routesim")
DATA = os.path.join(ROOT, "이도겸", "data")
PREREG = os.path.join(ROOT, "이도겸", "사전등록_2026-11-29.md")
TRUST = os.path.join(HERE, "trust_notes.json")
_rel = lambda p: os.path.relpath(p, ROOT).replace("\\", "/")


def _json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def demo():
    """배차 예시 시나리오. 차량별 1분 온도 기록(temp)은 이 화면에서 안 쓰므로 뺀다(용량 절반 이상)."""
    p = os.path.join(ROUTE, "dash_demo.json")
    if not os.path.exists(p):
        return None
    J = _json(p)
    for s in J.get("scenarios", []):
        for pol in (s.get("policies") or {}).values():
            for v in pol.get("vehicles", []):
                v.pop("temp", None)
    J["file"] = _rel(p)
    return J


_MD = re.compile(r"\*\*|`")
# 화면 용어: 봉인 구간은 '보류해 둔 평가 구간'으로 부른다
_WORDS = [("봉인 구간", "보류해 둔 평가 구간"), ("봉인 판정", "평가 구간 판정"), ("봉인 열기", "평가 구간 열기"), ("봉인 전", "평가 구간 열기 전"),
          ("봉인", "보류해 둔 평가 구간"), ("문 열림 예측", "문 열림 정보 활용")]


def screen(s):
    for a, b in _WORDS:
        s = s.replace(a, b)
    return s


def prereg():
    """사전 등록 문서에서 가설 제목과 변경 기록 제목을 뽑는다."""
    if not os.path.exists(PREREG):
        return None
    lines = open(PREREG, encoding="utf-8").read().splitlines()
    hyps, changes, sec, holm = [], [], "", None
    seen_num = False                                     # 검증 2: 첫 번호 붙은 변경을 만났는지
    for i, ln in enumerate(lines):
        if ln.startswith("## "):
            sec = ln[3:].strip()
            continue
        if not ln.startswith("### "):
            continue
        head = ln[4:].strip()
        if sec.startswith("1.") and re.match(r"H\d", head):
            m = re.match(r"(H\d′?)\.?\s*(.*?)\s*(?:\(([^()]*)\))?$", head)
            hyps.append(dict(id=m.group(1), title=screen(m.group(2)), scope=screen(m.group(3) or "")))
        elif sec.startswith("변경 기록"):
            date, _, rest = head.partition(" — ")
            m = re.match(r"(.*?)\s*\(([^()]*)\)\s*$", rest)
            title, note = (m.group(1), m.group(2)) if m else (rest, "")
            ml = re.match(r"변경\s*([\d][\d\-]*)\s*[:：]\s*(.*)", title.strip())     # 제목에 '변경 13-1:'처럼 번호가 있으면 그 번호
            if ml:
                seen_num = True
            # 검증 1·2: 번호 없는 절은 첫 번호 붙은 변경(13-1) 전까지는 순번(문서가 부르는 '변경 9'·'변경 11' 등과 같음), 그 뒤로는 '기록'
            label, title = (ml.group(1), ml.group(2)) if ml else ((str(len(changes) + 1), title) if not seen_num else ("기록", title))
            for b in lines[i + 1:]:          # 변경 안에서 새로 정한 가설(예: '- **H3b**: …')과 Holm 묶음
                if b.startswith("#"):
                    break
                mh = re.match(r"-\s*\*\*(H\d′?[a-z])\*\*\s*[:：]\s*(.*)", b)
                if mh and mh.group(1) not in {x["id"] for x in hyps}:       # 처음 정의만(뒤의 결과 기록 줄 '- **H5c**: 잠정 통과…'는 정의가 아님)
                    hyps.append(dict(id=mh.group(1), title=screen(_MD.sub("", mh.group(2)).strip())[:160], scope=f"변경 {label}에서 추가"))
                mo = re.match(r"-\s*\*\*Holm\*\*.*", b)
                if mo:
                    holm = re.findall(r"H\d′?[a-z]?", b)
            PRE = ("결과 전", "결과를 보기 전", "결과 보기 전", "결과 없음", "학습 전", "열기 전", "봉인 전", "열지 않음", "돌리지 않음", "판정 전")
            tag = "사후" if ("사후" in note or "본 뒤" in note) else "사전" if any(w in note for w in PRE) else "기록"   # 감사 B-6·검증 1: 결과를 '본 뒤'면 사후, 결과·열기·판정 '전'이면 사전
            why = ""
            for b in lines[i + 1:]:
                if b.startswith("#"):
                    break
                mb = re.match(r"-\s*\*\*(이유|계기|문제)\*\*\s*[:：]?\s*(.*)", b)
                if mb:
                    why = screen(_MD.sub("", mb.group(2)).strip())
                    break
            changes.append(dict(n=label, date=date.strip(), title=screen(title.strip()), note=screen(note.strip()), tag=tag,
                                why=why if len(why) <= 240 else why[:239] + "…"))
    return dict(file=_rel(PREREG), hyps=hyps, changes=changes, holm=holm)


def patterns():
    for name in ("patterns_sealed.csv", "patterns_v4_val.csv", "patterns_v2.csv", "patterns_final.csv"):   # 평가 구간을 연 뒤에는 최종 패턴
        p = os.path.join(ROUTE, name)
        if os.path.exists(p):
            T = pd.read_csv(p, encoding="utf-8-sig")
            return dict(file=_rel(p), rows=T.astype(object).where(T.notna(), None).to_dict("records"))
    return None


DROPPED = {"H4": "11-29 범위 줄이기에서 하지 않기로 함(한계·후속 과제)"}
REPORT_ONLY = {"H3b": "v3(급식 설정 이중 반영 모순이 있던 시뮬레이터) 결과, 변경 19로 H3c가 대신함", "H5b": "v3 결과, 변경 19로 H5c가 대신함"}
HOLM_SET = ("H1", "H2", "H2′", "H3", "H5")       # 기본값. 사전 등록 변경 기록에 '**Holm**' 줄이 있으면 마지막 것을 쓴다(변경 13-1: 7개)


def _holm_file():
    c = [os.path.join(DATA, "Holm_판정.json")] + sorted(glob.glob(os.path.join(ROOT, "out", "**", "*[Hh]olm*판정*.json"), recursive=True))
    return next((p for p in c if os.path.exists(p)), None)


def _evidence():
    """가설마다 지금 있는 근거(최종 판정 아님). {가설: 짧은 문장}"""
    ev = {}
    seal1, rehearse1 = os.path.join(DATA, "alarm", "H1_판정_봉인.json"), os.path.join(DATA, "alarm", "H1_판정_검증_예행.json")
    pct = lambda v: f"{100 * v:.0f}%"
    pp = lambda v: f"{100 * v:+.1f}%p".replace("-", "−")
    for p, where in ((seal1, "보류해 둔 평가 구간"), (rehearse1, "검증 구간 예행")):
        if os.path.exists(p):
            j = _json(p)
            try:
                ev["H1"] = (f"{where}: 경보 {pct(j['경보감소율'])} 감소 [{pct(j['감소율_하'])}, {pct(j['감소율_상'])}], "
                            f"포착 차이 {pp(j['포착차이'])} [{pp(j['포착차이_하'])}, {pp(j['포착차이_상'])}] · 자기 기준 {'충족' if j.get('통과') else '미충족'}"
                            + (f" · 관리자 대기열까지 세면 {pct(j['감소율_대기열포함'])} 감소 [{pct(j['대기열포함_하'])}, {pct(j['대기열포함_상'])}](보고만)" if "감소율_대기열포함" in j else ""))
            except KeyError:
                ev["H1"] = f"{where} 결과 파일 있음({_rel(p)})"
            break
    seal2, val2 = os.path.join(DATA, "h2", "H2v2_봉인_요약.csv"), os.path.join(DATA, "h2", "H2v2_검증_요약.csv")
    if os.path.exists(seal2):
        ev["H2"] = ev["H2′"] = f"보류해 둔 평가 구간 결과 있음({_rel(seal2)})"
        try:                                                     # 등록 비교: 실데이터 10%에서 b−a(H2), b−c(H2′) PR-AUC 차이
            r = pd.read_csv(seal2, encoding="utf-8-sig").set_index("실데이터비율").loc[0.10]
            f4 = lambda x: f"{x:+.4f}".replace("-", "−")
            ev["H2"] = f"보류해 둔 평가 구간, 실데이터 10%: 사전 학습(b) − 실데이터만(a) PR-AUC {f4(r['b-a'])} [{f4(r['b-a_95하한'])}, {f4(r['b-a_95상한'])}]"
            ev["H2′"] = f"보류해 둔 평가 구간, 실데이터 10%: 가상 사건(b) − 실배경만(c) PR-AUC {f4(r['b-c'])} [{f4(r['b-c_95하한'])}, {f4(r['b-c_95상한'])}] — 이득은 가상 사건이 아니라 배경 실운행에서 옴"
        except (KeyError, ValueError):
            pass
    elif os.path.exists(val2):
        ev["H2"] = ev["H2′"] = "검증 구간만 계산(보류해 둔 평가 구간 판정 대기)"
    for cj, ver in ((os.path.join(ROUTE, "compare_판정.json"), "v2"), (os.path.join(ROUTE, "compare_판정_30000.json"), "v3"),
                    (os.path.join(ROUTE, "compare_판정_80000.json"), "v4")):   # H3·H5(v2) · H3b·H5b(v3, 보고만) · H3c·H5c(v4 확정)
        if not os.path.exists(cj):
            continue
        for h, v in _json(cj).items():
            if isinstance(v, dict) and "p" in v:
                n = len(v.get("유형별_통과") or {}) or 3
                g5 = v.get("G5_부호바뀜") or {}
                gf = os.path.join(ROUTE, {"v2": "g5_요약.csv", "v3": "g5_요약_30000.csv", "v4": "g5_요약_80000.csv"}[ver])
                den = {}
                if os.path.exists(gf):                   # 분모 = 그 버전 G5 의 가정 칸 수(v2 70, v3·v4 92)
                    GG = pd.read_csv(gf, encoding="utf-8-sig")
                    has_eff = "기준과_같음" in GG
                    eff = GG[(GG.가정 != "기준") & (~GG["기준과_같음"].astype(bool) if has_eff else True)]   # 감사 A-2: 흔들어도 그대로인 칸은 분모에서 뺌
                    den = eff.groupby("type").size().to_dict()
                    den_lab = "유효 칸" if has_eff else "전체 칸"
                g5s = (f" · G5 부호 바뀜({den_lab if den else '분모 모름'}) " + "·".join(f"{t} {int(x)}/{den.get(t, '?')}" for t, x in g5.items())) if g5 else ""
                if g5 and ver == "v4" and os.path.exists(gf):            # 감사 6-D20: G5는 처음 100개 시나리오 — 그 표본의 기준 감소율
                    bse = GG[GG.가정 == "기준"].set_index("type").get("loss_won:P3+-P1%")
                    if bse is not None and "T2" in bse.index:
                        g5s += f"(처음 100개 시나리오 — 그 표본의 T2 기준 감소 {bse['T2']:.1f}%로 확정 전체보다 효과가 큰 표본)"
                hm = os.path.join(ROUTE, "h3c_method_check.json")
                hmt = ""
                if ver == "v4" and h == "H3c" and os.path.exists(hm):
                    HM = _json(hm); lo_, hi_ = HM["H3c_p_BCa_범위"]
                    hmt = (f" — BCa면 p {lo_:.4f}~{hi_:.4f}(7p {7 * lo_:.3f}~{7 * hi_:.3f}), '2개 이상 유형' 엄격한 p 2×p = {2 * v['p']:.4f}(7p {14 * v['p']:.3f})로는 {'최종 Holm에서 경계 밖' if _holm_file() else '순위에 따라 갈림'}")
                holm = f" · 7p < 0.05(등록 방법 기준 Holm 순위와 무관{hmt})" if ver == "v4" and h == "H3c" and 7 * v["p"] < 0.05 else (
                    " · 7p < 0.05(Holm 순위와 무관)" if ver == "v4" and 7 * v["p"] < 0.05 else "")
                fin = _holm_file() is not None                                  # 평가 구간을 연 뒤: '잠정' 대신 자기 기준(최종 판정은 판정 칸)
                ev[h] = (f"시뮬레이터 {ver} {'확정 실행' if fin else '잠정'}: {v.get('통과_유형수', '—')}/{n}개 유형 통과, p {('≤ 1/2001(부트스트랩 2,000회 중 0)' if v['p'] <= 1 / 2001 + 1e-12 else '< 0.001' if v['p'] < 0.001 else '= ' + format(v['p'], '.3g'))}"
                         f"{g5s}{holm} · {('자기 기준 충족' if v.get('잠정_통과') else '자기 기준 미충족') if fin else ('잠정 통과' if v.get('잠정_통과') else '잠정 미통과')}")
    return ev


def hypotheses(hyps, holm_plan=None):
    """H1~H5 상태. Holm 결과 파일이 없으면 Holm 칸은 '대기'."""
    hp = _holm_file()
    H = _json(hp) if hp else {}
    ev = _evidence()
    ids = [h["id"] for h in hyps]
    rows = [dict(h) for h in hyps]
    if "H2′" in H and "H2′" not in ids:            # H2 대조 갈래(변경 2)는 문서에 따로 제목이 없다
        k = ids.index("H2") + 1 if "H2" in ids else len(rows)
        rows.insert(k, dict(id="H2′", title="H2 대조 갈래(사전 등록 변경 2)", scope=""))
    for r in rows:
        h = H.get(r["id"]) if isinstance(H.get(r["id"]), dict) else None
        r["evidence"] = ev.get(r["id"])
        r["in_holm"] = h is not None
        r["p"] = h.get("p") if h else None
        r["holm_p"] = h.get("holm_p") if h else None
        r["verdict"] = (h.get("판정") or "대기") if h else "대기"
        r["in_holm_plan"] = r["id"] in (holm_plan or HOLM_SET)
        if r["id"] in DROPPED:                       # 사전 등록에서 하지 않기로 한 가설(대기로 보이지 않게)
            r["verdict"], r["evidence"] = "하지 않음", DROPPED[r["id"]]
        if r["id"] in REPORT_ONLY:                   # 변경 19: v3 확정 가설은 Holm 밖, 보고만(근거 문장은 그대로)
            r["verdict"] = "보고만"; r["evidence"] = f"{REPORT_ONLY[r['id']]} · {r['evidence'] or ''}".rstrip(" ·")
    final = bool(hp) and all(r["verdict"] != "대기" for r in rows if r["in_holm"]) and any(r["in_holm"] for r in rows)
    return dict(rows=rows, holm_plan=list(holm_plan or HOLM_SET), holm_file=_rel(hp) if hp else None, holm_note=(("전제(시뮬레이터 패턴 1·2·5)는 보류해 둔 평가 구간에서 통과해 H3·H5·H3c·H5c를 최종 판정했습니다. 판정 파일: " + _rel(hp)) if final else screen(H["_주"])) if H.get("_주") else None, final=final)


def extra_payload():
    out, err = dict(built=dt.datetime.now().strftime("%Y-%m-%d %H:%M")), {}
    try:
        out["demo"] = demo()
    except Exception as e:          # 다른 세션이 쓰는 중일 수 있다
        err["demo"] = f"{type(e).__name__}: {e}"
    T = {}
    try:
        P = prereg()
        if P:
            T.update(prereg_file=P["file"], changes=P["changes"])
            T["hyp"] = hypotheses(P["hyps"], P.get("holm"))
    except Exception as e:
        err["prereg"] = f"{type(e).__name__}: {e}"
    try:
        T["patterns"] = patterns()
    except Exception as e:
        err["patterns"] = f"{type(e).__name__}: {e}"
    try:
        if os.path.exists(TRUST):
            T["notes"] = _json(TRUST)
    except Exception as e:
        err["notes"] = f"{type(e).__name__}: {e}"
    out["trust"] = T
    if err:
        out["errors"] = err
    return out
