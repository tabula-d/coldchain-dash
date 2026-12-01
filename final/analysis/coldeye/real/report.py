"""팀 공유용 '콜드아이 실데이터 분석 결과' PDF 생성.
python -m coldeye.real.report <csv> [--pdf <경로>] [--html <경로>] [--old-root <정의 민감도·그림 폴더>]

먼저 있어야 하는 결과: out/real_loss(손실), out/abl_order·abl2_order(운행번호 순서 나눔), out/abl_random_a·b·abl2_random
(무작위 나눔 5번). 문서 틀은 docs/보고서틀/실데이터_분석결과.html이고, {{이름}} 자리에 결과 파일에서 계산한 숫자를 넣는다.
본문의 고정 숫자(2·4·6절)는 docs/실데이터_정합성·손실_시나리오(11-24)와 같은 값이며, 이 브랜치에서 다시 계산해도 같다.
"""
import argparse
import base64
import json
import os
import re
import subprocess
import tempfile

import numpy as np
import pandas as pd

from coldeye.config import Config
from coldeye.paths import REPO, raw_csv
from coldeye.core.evaluate import current_rule, events, first_alert
from coldeye.real.data import channel_runs, read_raw, replay_current, to_long
from coldeye.real.engine import prepare, real_config, split_trips
from coldeye.real.export import ARM_NAME, FINAL_ARM, METHOD_NAME, ORDER_DIRS, engine_results

SETTING = ("mode_mismatch", "setpoint_high", "no_cooling", "too_cold")
TEMPLATE = str(REPO / "docs" / "보고서틀" / "실데이터_분석결과.html")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
# 5.2절 표에 넣는 학습 방식(순서). 공백 잇기는 사건 정의가 바뀌므로 표 대신 본문에서 따로 말한다
ABL_ARMS = ["v1+전체", "v1+제외", "v2+전체", "v2+제외", "v2+제외개선", "v2+제외+예냉", "v2+제외개선+예냉",
            "v2+제외개선+예냉+모름", "v2+제외+모름"]


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


def facts(csv, root="."):
    """데이터에서 다시 세는 사실(현행 경보 재현, 놓친 중대 이탈, 표시 건수, 손실 비중)."""
    raw = read_raw(csv)
    L, Lc = to_long(raw), to_long(raw, keep_zero=True)
    del raw
    cfg0 = Config(act_def="v3")
    runs = channel_runs(L, cfg0)
    rp = replay_current(L, runs, cfg0, L_cur=Lc)
    f = dict(cur=rp)
    f["N_PRECOOL"] = int((runs.precool_min > 0).sum()); f["N_GAP"] = int((runs.gap2 > 0).sum())
    f["N_CUT_END"] = int(runs.cut_end.sum())
    f["SPIKE_UP"] = int(runs.n_spike_up.sum()); f["SPIKE_DOWN"] = int(runs.n_spike.sum() - runs.n_spike_up.sum())
    lb = pd.read_csv(os.path.join(root, "out/real_loss/run_losses_band.csv"))
    lb = lb[(lb.scenario == "기본") & (lb.item == "냉동식품")].merge(runs[["vid", "ch", "prep_run", "stable"]], on=["vid", "ch"])
    tot = lb.loss_krw.sum(); flag = lb.prep_run == "설정 불일치 의심"
    f["SET_LOSS"] = round(float(lb.loss_krw[flag].sum() / tot * 100), 1)
    f["SET_LOSS_STABLE"] = round(float(lb.loss_krw[flag & lb.stable.astype(bool)].sum() / tot * 100), 1)
    # 운행번호 순서 나눔의 평가 운행: 현행(차량 20분)이 놓친 중대 이탈과 그 이유
    cfg = real_config()
    _, _, te = split_trips(L.vid.values, 0, order=True)
    d = prepare(L[L.vid.isin(te)])
    ev = events(d[d.arrival_min.notna()], cfg).reset_index(drop=True)
    al = current_rule(Lc[Lc.vid.isin(te)], cfg, "vehicle")
    lead = first_alert(ev, al, cfg.eval_before_min)
    miss = ev[ev.act.values & ~np.isfinite(lead)]
    sup = [bool(((al.vid == e.vid) & (al.ch != e.ch) & (al.t_alert <= e.on) & (al.t_alert > e.on - 20)).any())
           for e in miss.itertuples()]
    low = (miss.kind == "chilled") & miss.low.astype(bool)
    f.update(TE_TRIPS=f"{len(te):,}", TE_SERIOUS=int(ev.act.sum()), TE_MISS=len(miss), TE_MISS_LOW=int(low.sum()),
             TE_MISS_LOW_DUR=f"{miss[low].dur.median() + 1:.0f}", TE_MISS_SUP=int(np.sum(sup)))
    return f, runs


def _img(path):
    return "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()


def _row(cells, hl=False):
    tds = "".join(f'<td class="n">{c}</td>' if i else f"<td>{c}</td>" for i, c in enumerate(cells))
    return f'<tr class="hl">{tds}</tr>' if hl else f"<tr>{tds}</tr>"


def fill(f, root=".", old_root=".", outdir="out/report"):
    from coldeye.real.viz import fig_alert_sources, fig_engine
    os.makedirs(outdir, exist_ok=True)
    EL, ES = engine_results(root)
    g = lambda arm, m: ES[(ES.arm == arm) & (ES["방식"] == METHOD_NAME.get(m, m))].iloc[0]
    mgr, drv = "엔진: 2차 + E5", "엔진: 기사 1차"
    fin, cur = g(FINAL_ARM, mgr), g(FINAL_ARM, "현행: 차량 20분")
    rng = lambda r, k, d=1, unit="": f"{r[f'무작위_{k}']:.{d}f}{unit}({r[f'무작위_{k}_최소']:.{d}f}~{r[f'무작위_{k}_최대']:.{d}f})"
    v = {"DATE": "2026-11-25", "E_A": f"{fin.순서_알림:.1f}", "E_C": f"{fin.순서_포착:.0f}", "C_A": f"{cur.순서_알림:.1f}",
         "C_C": f"{cur.순서_포착:.0f}", "E_RA": f"{fin.무작위_알림:.1f}", "E_RC": f"{fin.무작위_포착:.0f}"}
    # 5.1 표
    rows = []
    for m, label in (("현행: 차량 20분", "현행: 같은 차량 20분"), ("현행: 채널 10분", "현행: 같은 채널 10분"),
                     ("규칙: 5분 지속", "규칙: 5분 지속"), ("규칙: 10분 지속", "규칙: 10분 지속"),
                     (mgr, "엔진: 관리자 알림(중대 이탈 예측 + 설정 확인)"), (drv, "엔진: 기사 안내(이탈 시작 예측·확정)")):
        r = g(FINAL_ARM, m)
        is_drv = m == drv
        rows.append(_row([label, f"{r.순서_알림:.1f}", "—" if is_drv else f"{r.순서_포착:.0f}%", f"{r.순서_지연:.0f}분",
                          "—" if is_drv else f"{r.순서_튐알림:.0f}%",
                          f"{r.무작위_알림:.1f}" if is_drv else f"{rng(r, '알림')} · {rng(r, '포착', 0, '%')}"], hl=m == mgr))
    v["ENGINE_ROWS"] = "\n".join(rows)
    # 5.2 표
    rows, A, C, D, P = [], [], [], [], []
    arms = [a for a in ABL_ARMS if ((ES.arm == a) & (ES["방식"] == METHOD_NAME[mgr])).any()]
    for a in arms:
        r, rd = g(a, mgr), g(a, drv)
        A.append(r.순서_알림); C.append(r.순서_포착); D.append(rd.순서_알림); P.append(r.순서_PR_2차)
        rnd = f"{r.무작위_알림:.1f} · {r.무작위_포착:.0f}%" if pd.notna(r.무작위_알림) else "—"
        rows.append(_row([ARM_NAME[a], f"{r.순서_알림:.2f}", f"{r.순서_포착:.0f}%", f"{rd.순서_알림:.2f}", rnd], hl=a == FINAL_ARM))
    v["ABL_ROWS"] = "\n".join(rows)
    v["N_ARMS"] = str(len(arms)); v["ABL_A"] = f"{min(A):.1f}~{max(A):.1f}"; v["ABL_C"] = f"{min(C):.0f}~{max(C):.0f}"
    v["PR2"] = (f"약 {min(P):.2f}" if f"{min(P):.2f}" == f"{max(P):.2f}" else f"{min(P):.2f}~{max(P):.2f}")
    v["DRV_MIN"] = f"{min(D):.1f}"; v["ABL_MAX"] = f"{max(A):.1f}"
    # 공백 잇기
    br = FINAL_ARM + "+잇기"
    if ((ES.arm == br) & (ES["방식"] == METHOD_NAME[mgr])).any():
        b, bc = g(br, mgr), g(br, "현행: 차량 20분")
        n0 = int(ES[(ES.arm == FINAL_ARM) & (ES["방식"] == METHOD_NAME[mgr])]["중대사건_수(순서)"].iat[0])
        n1 = int(ES[(ES.arm == br) & (ES["방식"] == METHOD_NAME[mgr])]["중대사건_수(순서)"].iat[0])
        same = b.순서_알림 < bc.순서_알림 and b.순서_포착 >= bc.순서_포착
        rtxt = f", 무작위 5번 {b.무작위_알림:.1f}건·{b.무작위_포착:.0f}%" if pd.notna(b.무작위_알림) else ""
        v["BRIDGE"] = (f"이으면 평가 운행의 중대 이탈이 {n0}건에서 {n1}건으로 바뀌고, 엔진 관리자 알림 {b.순서_알림:.1f}건·포착 "
                       f"{b.순서_포착:.0f}%(현행 {bc.순서_알림:.1f}건·{bc.순서_포착:.0f}%){rtxt} → "
                       + ("결론 같음." if same else "<b>결론이 달라짐 — 확인 필요</b>."))
    else:
        v["BRIDGE"] = "(결과 없음)"
    # E5(설정 확인) 통계: 최종 조합, 순서 나눔
    e5 = None
    for d in ORDER_DIRS:
        p = os.path.join(root, d, "sweep_e5.csv")
        if os.path.exists(p):
            t = pd.read_csv(p); t = t[t.arm == FINAL_ARM]
            if len(t):
                e5 = t.iloc[-1]
    v["E5_HIT"] = pct(e5.E5_발송비율); v["E5_MIN"] = f"{e5.E5_시각_중앙값_분:.0f}"
    v["E5_UNST"] = pct(e5.불안정인데_E5 / e5.불안정_채널운행)
    # 현행 경보
    by = f["cur"]["vehicle"]["by_type"]
    v["CUR_H"] = f"{f['cur']['vehicle']['per_hour']:.2f}"; v["CUR_CH_H"] = f"{f['cur']['channel']['per_hour']:.2f}"
    v["CUR_EPI"] = pct(by.get("episodic", 0)); v["CUR_SET"] = pct(sum(by.get(k, 0) for k in SETTING))
    v["CUR_UNST"] = pct(by.get("unstable", 0))
    for k in ("N_PRECOOL", "N_GAP", "N_CUT_END", "SPIKE_UP", "SPIKE_DOWN", "TE_TRIPS", "TE_SERIOUS", "TE_MISS",
              "TE_MISS_LOW", "TE_MISS_LOW_DUR", "TE_MISS_SUP"):
        v[k] = f"{f[k]:,}" if isinstance(f[k], (int, np.integer)) else str(f[k])
    v["SET_LOSS"] = f"{f['SET_LOSS']:.0f}"; v["SET_LOSS_STABLE"] = f"{f['SET_LOSS_STABLE']:.0f}"
    # 그림
    p_src = os.path.join(outdir, "real_alert_sources.png")
    fig_alert_sources({k: x for k, x in by.items() if x > 0}, p_src)
    o = None
    for d in ORDER_DIRS:
        p = os.path.join(root, d, "sweep.csv")
        if os.path.exists(p):
            t = pd.read_csv(p)
            if (t.arm == FINAL_ARM).any():
                o = t[(t.arm == FINAL_ARM) & (t["정의"] == "기본(냉장30·냉동60, 하한1℃)")]
    p_eng = os.path.join(outdir, "real_engine_compare.png")
    fig_engine(o[o["방식"].isin(["현행: 차량 20분", "현행: 채널 10분", "규칙: 5분 지속", "규칙: 10분 지속", "규칙: 20분 지속",
                                 "엔진: 2차 + E5", "엔진: 보내는 알림 전체"])], p_eng,
               title="운행번호 순서 나눔의 평가 운행(학습에 안 쓴 마지막 20%) — 왼쪽 위일수록 좋다")
    figdir = os.path.join(old_root, "docs", "figures")
    v["IMG_BANDS"] = _img(os.path.join(figdir, "real_bands.png"))
    v["IMG_MARGIN"] = _img(os.path.join(figdir, "real_setpoint_margin.png"))
    v["IMG_SOURCES"] = _img(p_src); v["IMG_ENGINE"] = _img(p_eng)
    html = open(TEMPLATE, encoding="utf-8").read()
    missing = sorted(set(re.findall(r"{{(\w+)}}", html)) - set(v))
    if missing:
        raise KeyError(f"값이 없는 자리: {missing}")
    for k, x in v.items():
        html = html.replace("{{" + k + "}}", str(x))
    return html, {k: x for k, x in v.items() if not k.startswith("IMG_")}


def to_pdf(html_path, pdf_path):
    prof = tempfile.mkdtemp(prefix="chrome_pdf_")
    subprocess.run([CHROME, "--headless", "--disable-gpu", f"--user-data-dir={prof}", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", "file:///" + os.path.abspath(html_path).replace("\\", "/")],
                   check=True, capture_output=True, timeout=180)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None, help="원본 CSV(생략하면 coldeye.paths의 기본 위치)")
    ap.add_argument("--pdf", default="out/report/콜드아이 실데이터 분석 결과.pdf")
    ap.add_argument("--html", default="out/report/콜드아이 실데이터 분석 결과.html")
    ap.add_argument("--root", default="."); ap.add_argument("--old-root", default=".")
    a = ap.parse_args(argv)
    a.csv = a.csv or raw_csv()
    fp = os.path.join(a.root, "out/report/facts.json")
    if os.path.exists(fp):
        f = json.load(open(fp, encoding="utf-8"))
    else:
        f, _ = facts(a.csv, a.root)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        json.dump(f, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.item())
    html, vals = fill(f, a.root, a.old_root)
    os.makedirs(os.path.dirname(a.html), exist_ok=True)
    open(a.html, "w", encoding="utf-8").write(html)
    to_pdf(a.html, a.pdf)
    json.dump(vals, open(os.path.join(os.path.dirname(a.html), "values.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(a.pdf); print(json.dumps(vals, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
