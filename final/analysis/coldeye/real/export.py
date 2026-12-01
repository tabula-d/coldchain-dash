"""팀 공유용 분석 결과 엑셀. python -m coldeye.real.export <csv> [--out <xlsx>]
먼저 python -m coldeye.real.loss, python -m coldeye.real.analysis, (선택) python -m coldeye.real.engine --sweep 결과가 있어야 한다.
팀원 전처리 파일(콜드아이_전처리결과.xlsx)과 운행번호·채널로 이어 붙일 수 있게 만든다. 행을 지우지 않고 분류·표시만 한다."""
import argparse
import json
import os

import numpy as np
import pandas as pd

from coldeye.config import Config
from coldeye.real.data import channel_runs, episodes, read_raw, replay_current, to_long
from coldeye.paths import raw_csv, shared_dir

KIND = {"chilled": "냉장", "frozen": "냉동"}
CLS = {"clean": "이탈 없음", "episodic": "가끔 이탈", "chronic": "상시 이탈", "no_data": "유효 기록 없음"}
CTYPE = {"mode_mismatch": "운영 온도대≠설정 범위", "no_cooling": "냉각 안 됨(상온)", "setpoint_high": "냉동 설정온도 높음",
         "too_cold": "냉장 과냉", "unstable": "불안정(냉각 문제 후보)", "no_sensor": "센서 미연결(기록 없음·늘 0.0℃)", "": ""}
BAND = {"frozen": "냉동대(≤-10℃)", "between": "중간(-10~-3℃)", "chilled": "냉장대(-3~12℃)", "ambient": "상온(≥12℃)", "": ""}
# 엔진 비교 결과(python -m coldeye.real.engine --sweep). 순서 = 운행번호 순서 나눔 1번(기본), 무작위 = 나눔 5번(안정성 확인)
ORDER_DIRS = ("out/abl_order", "out/abl2_order")
RANDOM_DIRS = ("out/abl_random_a", "out/abl_random_b", "out/abl2_random")
FINAL_ARM = "v2+제외+모름"
ARM_NAME = {
    "v1+전체": "예전 방식(지난 PDF): 예전 신호, 학습 제외 없음",
    "v1+제외": "예전 신호 + 팀 규칙 학습 제외",
    "v2+전체": "새 신호, 학습 제외 없음",
    "v2+제외": "새 신호 + 팀 규칙 학습 제외",
    "v2+제외개선": "새 신호 + 개선안 학습 제외",
    "v2+제외+예냉": "새 신호 + 팀 규칙 제외 + 예냉 구간 제외",
    "v2+제외개선+예냉": "새 신호 + 개선안 제외 + 예냉 구간 제외",
    "v2+제외+모름": "최종: 새 신호 + 팀 규칙 제외 + 결말 모르는 정답 제외",
    "v2+제외+모름+잇기": "최종 + 공백 앞뒤 이탈 잇기(사건 정의 바뀜)",
    "v2+제외개선+예냉+모름": "새 신호 + 개선안 + 예냉 + 결말 모름 제외",
    "v2+제외개선+예냉+모름+잇기": "위 + 공백 잇기(사건 정의 바뀜)",
}
ENGINE_METHODS = ["현행: 차량 20분", "현행: 채널 10분", "규칙: 5분 지속", "규칙: 10분 지속", "규칙: 20분 지속",
                  "엔진: 2차 + E5", "엔진: 기사 1차", "엔진: 보내는 알림 전체"]
METHOD_NAME = {"엔진: 2차 + E5": "엔진: 관리자 알림(중대 이탈 예측 + 설정 확인)", "엔진: 기사 1차": "엔진: 기사 안내",
               "엔진: 보내는 알림 전체": "엔진: 보내는 알림 전체"}


def engine_results(root="."):
    """엔진 비교 결과를 모은다. 반환: 긴 표(나눔·조합·방식별 1행), 요약 표(조합 × 방식, 순서 나눔 값 + 무작위 평균·범위)."""
    parts = []
    for kind, dirs in (("순서", ORDER_DIRS), ("무작위", RANDOM_DIRS)):
        for d in dirs:
            p = os.path.join(root, d, "sweep.csv")
            if os.path.exists(p):
                parts.append(pd.read_csv(p).assign(나눔=kind))
    if not parts:
        return None, None
    R = pd.concat(parts, ignore_index=True)
    R = R[R["방식"].isin(ENGINE_METHODS) & (R["정의"] == "기본(냉장30·냉동60, 하한1℃)")].copy()
    R["포착"] = R["대응필요_포착"].str.rstrip("%").astype(float)
    R["튐알림"] = R["일시상승에_알림"].str.rstrip("%").astype(float)
    R = R.drop_duplicates(["나눔", "seed", "arm", "방식"], keep="last")
    o = R[R["나눔"] == "순서"].set_index(["arm", "방식"])
    g = R[R["나눔"] == "무작위"].groupby(["arm", "방식"])
    rnd = g.agg(무작위_알림=("알림_10시간당_대당", "mean"), 무작위_알림_최소=("알림_10시간당_대당", "min"),
                무작위_알림_최대=("알림_10시간당_대당", "max"), 무작위_포착=("포착", "mean"),
                무작위_포착_최소=("포착", "min"), 무작위_포착_최대=("포착", "max"), 무작위_나눔수=("seed", "nunique"))
    S = pd.DataFrame({"순서_알림": o["알림_10시간당_대당"], "순서_포착": o["포착"], "순서_지연": o["포착_지연_중앙값_분"],
                      "순서_튐알림": o["튐알림"], "순서_PR_2차": o["중대사건_PR"], "중대사건_수(순서)": o["중대사건"]})
    S = S.join(rnd, how="outer").reset_index()
    S.insert(0, "조합", S.arm.map(ARM_NAME).fillna(S.arm))
    S["방식"] = S["방식"].map(lambda m: METHOD_NAME.get(m, m))
    order = {a: i for i, a in enumerate(ARM_NAME)}
    S = S.sort_values(["arm", "방식"], key=lambda c: c.map(order) if c.name == "arm" else c.map(
        {METHOD_NAME.get(m, m): i for i, m in enumerate(ENGINE_METHODS)})).round(2)
    L = R.assign(조합=R.arm.map(ARM_NAME).fillna(R.arm), 방식=R["방식"].map(lambda m: METHOD_NAME.get(m, m)))
    L = L[["나눔", "seed", "조합", "arm", "방식", "알림_10시간당_대당", "포착", "포착_지연_중앙값_분", "튐알림", "중대사건", "사건", "중대사건_PR"]]
    return L, S


ALL_TYPES = ("episodic", "unstable", "mode_mismatch", "no_cooling", "setpoint_high", "too_cold")

EXPLAIN = [
    ("콜드아이 실데이터 분석 결과", ""),
    ("", ""),
    ("원본", "temperature_3months.csv (930,815행, 운행 5,644건, 1분 간격). 팀원 전처리 파일과 운행번호·채널로 이어 붙일 수 있다."),
    ("원칙", "행이나 채널을 지우지 않는다. 이상한 채널·구간은 '분류·표시'만 한다. 우리 과제(경보·손실)에서는 이상한 채널이 바로 찾아야 할 대상이기 때문이다. 모델 학습 때만 표시를 보고 뺀다(경보 평가·손실 계산은 전부 포함)."),
    ("팀 전처리 표시", "팀원 전처리(preprocess.py) 규칙 8개를 그대로 코드로 옮겨 표시 열로 붙였다. 건수가 팀원 결과와 같다: 결측 13,716 · 센서 이상 3,841 · 비현실 값 405 · 스파이크 321 · 값 고정 6,612(행), 설정 불일치 의심 683 · 짧은 운행 653 · 긴 운행 74(채널 운행). 이 표의 짧은 운행이 653보다 적은 것은 '사용'인데 온도가 늘 비었거나(63) 늘 0.0℃인(5) 채널 68개를 우리 표에서 뺐기 때문."),
    ("학습 제외(팀 규칙)", "짧은 운행 + 설정 불일치 의심. 엔진 기본 학습 방식."),
    ("학습 제외(개선안)", "짧은 운행 + 안정적으로 제어되는 설정 문제만. 팀 규칙에 걸려도 흔들리거나 계속 오르면(냉각 실패 후보) 학습에 남기고, 팀 규칙에 안 걸려도 우리 분류의 설정 문제 4유형은 뺀다."),
    ("출발 예냉(분)", "첫 유효 기록이 상한보다 따뜻하면 처음 범위에 들어올 때까지(최대 냉장 30·냉동 50분)를 '식히는 중'으로 표시. 이탈 사고와 섞지 않기 위함."),
    ("기록 공백·잘림", "2분 넘는 기록 공백 수와 최대 공백(분), 첫 기록이 10분 넘게 늦은 운행(앞 잘림), 마지막 기록이 운행시간보다 10분 넘게 이른 운행(끝 잘림). 표시만."),
    ("용어: 채널 운행", "운행 1건 × 채널 1개. 두 칸 차량의 운행 1건은 채널 운행 2개(전체 8,798개)."),
    ("용어: 이탈 구간", "범위 밖 기록이 이어진 덩어리. 5분 이하로 잠깐 범위 안에 들어왔다 나간 것은 같은 구간."),
    ("용어: 상시 이탈", "채널 운행의 유효 기록 90% 이상이 범위 밖."),
    ("유효 기록", "결측, 센서 이상(-300℃ 미만·100℃ 초과, 회사 정의)을 뺀 기록. -40℃ 미만·50℃ 초과는 '비현실 값'(팀 전처리와 같은 기준)으로 따로 세고 엔진 판정에서는 뺀다."),
    ("판정 용도", "라벨(냉장/냉동)이 아니라 허용 범위로 판단(최고 허용 ≤ -10℃면 냉동). 팀원 전처리와 같음."),
    ("이탈 판정", "채널별로 다시 계산. 회사 '온도상태'는 두 칸을 합친 행 단위라 한 칸이 센서 이상이면 다른 칸 이탈이 가려진다(68행)."),
    ("운영 온도대", "채널 운행의 평소 온도(중앙값)로 정한 실제 온도대. 냉동대 ≤ -10℃ < 중간 < -3℃ ≤ 냉장대 < 12℃ ≤ 상온."),
    ("안정 여부", "흔들림(표준편차) 4.5℃ 미만이고 기울기 절댓값 1.8℃/시간 미만 = 냉동기가 어떤 설정온도로 제어되고 있음."),
    ("상시 이탈 유형", "위에서부터 먼저 맞는 것. 냉각 안 됨(평소 12℃ 이상) → 운영 온도대≠설정 범위(안정적인데 다른 온도대) → 냉동 설정온도 높음(냉동 범위, 상한보다 조금 높게 안정) → 냉장 과냉(냉장 범위, 하한 아래 안정) → 불안정(그 밖: 흔들리거나 계속 오름 = 냉각 문제 후보)."),
    ("손실(기본)", "가상 제품온도(공기온도를 1차 지연으로 거름, τ 냉장 120·냉동 150분)와 품목별 유통기한 모델로 판정한 손실액. 가액 376만 원(1t × 0.7 × 5,371원/kg), 전손이면 재배송 11.5만 원. 품목이 데이터에 없어 '전부 이 품목'으로 품목마다 계산. 동결 손상(냉장 품목 제품온도가 허용 하한 - 1℃ 아래)은 팀 가정."),
    ("냉동 손실 해석", "운영 온도대≠설정 범위 채널(냉동 범위인데 +5℃ 운영)은 실제 화물을 모른다. '손실(기본)_냉동식품'은 실제 온도대로 본 값(해석 B, 냉장 화물로 봄), '..._범위기준'은 설정 범위대로 본 값(해석 A). 회사 확인 전에는 B를 기본으로 쓴다."),
    ("근거 문서", "wemeet-algo 저장소 main 브랜치: docs/결과/실데이터_정합성_2026-11-24.md, docs/결과/실데이터_엔진_2026-11-24.md, docs/결과/손실_시나리오_2026-11-24.md"),
]


def _runs_sheet(L, runs, loss_b, loss_a):
    v = L[~L.missing & ~L.sensor_err & ~L.implausible]
    mm = v.groupby(["vid", "ch"])["T"].agg(["min", "max"]).reset_index()
    r = runs.merge(mm, on=["vid", "ch"], how="left")
    tm = r.prep_run == "설정 불일치 의심"
    out = pd.DataFrame({
        "운행번호": r.vid, "채널": r.ch, "판정 용도": r.kind.map(KIND), "용도 라벨": r.label,
        "최저 허용(℃)": r.lower, "최고 허용(℃)": r.upper, "기록 수": r.n, "유효 기록 수": r.n_valid,
        "기록 구간(시간)": r.hours.round(2), "첫 기록 경과(분)": r.t_first.round(1),
        "이탈 기록 비율": r.out_share.round(3), "평소 온도(중앙값, ℃)": r.T_med.round(1),
        "흔들림(표준편차, ℃)": r.T_sd.round(2), "기울기(℃/시간)": (r.slope * 60).round(2),
        "최저 온도(℃)": r["min"].round(1), "최고 온도(℃)": r["max"].round(1),
        "운영 온도대": r.band.fillna("").map(BAND), "안정 여부": r.stable, "라벨-범위 불일치": r.label_mismatch,
        "결측 수": r.missing, "센서 이상 수": r.sensor_err, "비현실 값 수(-40℃ 미만·50℃ 초과)": r.implausible,
        "분류": r.cls.map(CLS), "상시 이탈 유형": r.chronic_type.fillna("").map(CTYPE),
        "팀 전처리 판정": r.prep_run, "스파이크 수": r.n_spike, "그중 위로 튐": r.n_spike_up, "값 고정 기록 수": r.n_flat,
        "출발 예냉(분)": r.precool_min.round(0), "2분 넘는 공백 수": r.gap2, "최대 공백(분)": r.max_gap.round(1),
        "앞 잘림(첫 기록 10분 넘게 늦음)": r.cut_start, "끝 잘림(10분 넘게 이름)": r.cut_end,
        "학습 제외(팀 규칙)": r.train_excl, "학습 제외(개선안)": r.train_excl_refined})
    for item in ("가금육", "진공 적색육", "우유", "엽채류", "조리식품", "냉동식품"):
        s = loss_b[(loss_b.scenario == "기본") & (loss_b.item == item)].set_index(["vid", "ch"]).loss_krw
        out[f"손실(기본)_{item}(원)"] = s.reindex(pd.MultiIndex.from_frame(r[["vid", "ch"]])).round().values
    s = loss_a[(loss_a.scenario == "기본") & (loss_a.item == "냉동식품")].set_index(["vid", "ch"]).loss_krw
    out["손실(기본)_냉동식품_범위기준(원)"] = s.reindex(pd.MultiIndex.from_frame(r[["vid", "ch"]])).round().values
    return out, tm


def _episodes_sheet(ev, runs):
    typ = runs.assign(t=np.where(runs.cls == "chronic", runs.chronic_type, runs.cls)).set_index(["vid", "ch"]).t
    t = typ.reindex(pd.MultiIndex.from_frame(ev[["vid", "ch"]])).values
    return pd.DataFrame({
        "운행번호": ev.vid, "채널": ev.ch, "판정 용도": ev.kind.map(KIND),
        "채널 운행 분류": [CTYPE.get(x) or CLS.get(x, x) for x in t],
        "시작 경과(분)": ev.on.round(1), "운행 첫 기록 후(분)": ev.t_from_start.round(1), "길이(분)": ev.dur.round(1),
        "방향": ev.side, "최대 초과폭(℃)": ev.peak.round(2), "초과 누적(℃·분)": ev.dm.round(1),
        "처음 3분 최대폭(℃)": ev.peak3.round(2), "처음 5분 최대폭(℃)": ev.peak5.round(2),
        "처음 10분 최대폭(℃)": ev.peak10.round(2), "직전 5분 기울기(℃/분)": ev.pre_s5.round(3),
        "회복 속도(℃/분)": ev.rec_rate.round(3), "범위 밖 기록 수": ev.n_out,
        "운행 첫 기록에서 시작": ev.at_start, "운행 끝까지 이어짐": ev.at_end})


def _summary(L, runs, tm, root, L_cur=None):
    rows = [("데이터", "")]
    rows += [("운행 수", int(L.vid.nunique())), ("채널 운행 수", len(runs)),
             ("채널 기록 중 범위 밖 비율", f"{L[~L.missing & ~L.sensor_err].out.mean():.1%}")]
    rows += [("", ""), ("채널 운행 분류", "")]
    for k, v in runs.cls.value_counts().items():
        rows.append((CLS.get(k, k), int(v)))
    rows += [("", ""), ("상시 이탈 유형", "")]
    for k, v in runs.loc[runs.cls == "chronic", "chronic_type"].value_counts().items():
        rows.append((CTYPE.get(k, k), int(v)))
    rows += [("", ""), ("팀 전처리 판정(채널 운행)", "")]
    for k, v in runs.prep_run.replace("", "해당 없음").value_counts().items():
        rows.append((k, int(v)))
    ty = np.where(runs.cls == "chronic", runs.chronic_type, runs.cls)
    rows += [("설정 불일치 의심 중 우리 분류", ", ".join(f"{CTYPE.get(k) or CLS.get(k, k)} {v}" for k, v in
                                                pd.Series(ty[tm]).value_counts().items())),
             ("학습 제외(팀 규칙) 채널 운행", int(runs.train_excl.sum())),
             ("학습 제외(개선안) 채널 운행", int(runs.train_excl_refined.sum())),
             ("출발 예냉이 있는 채널 운행", int((runs.precool_min > 0).sum())),
             ("2분 넘는 공백이 있는 채널 운행", int((runs.gap2 > 0).sum())),
             ("앞 잘림 / 끝 잘림 채널 운행", f"{int(runs.cut_start.sum())} / {int(runs.cut_end.sum())}"),
             ("사용 채널인데 온도가 늘 비었거나 0.0℃(센서 미연결 추정, 표에서 뺌)", "68 (전부 결측 63, 늘 0.0℃ 5)")]
    rp = replay_current(L, runs, Config(), L_cur=L_cur)
    rows += [("", ""), ("현행 경보 재현(같은 차량 20분 재알림 제한)", ""),
             ("알림 / 운행 1시간", round(rp["vehicle"]["per_hour"], 2)),
             ("알림 / 운행 1시간(같은 채널 10분 규칙)", round(rp["channel"]["per_hour"], 2))]
    for k, v in rp["vehicle"]["by_type"].items():
        rows.append((f"알림 출처: {CTYPE.get(k) or CLS.get(k, k)}", f"{v:.1%}"))
    _, ES = engine_results(root)
    if ES is not None:
        b = ES[ES.arm == FINAL_ARM]
        rows += [("", ""), ("엔진 비교 — " + ARM_NAME[FINAL_ARM], "운행번호 순서 나눔(기본) · 무작위 나눔 5번 평균(범위)")]
        for r in b.itertuples():
            rows.append((r.방식, f"알림 {r.순서_알림:.1f}건/10시간 · 포착 {r.순서_포착:.0f}%   |   무작위: "
                                 f"{r.무작위_알림:.1f}건({r.무작위_알림_최소:.1f}~{r.무작위_알림_최대:.1f}) · "
                                 f"{r.무작위_포착:.0f}%({r.무작위_포착_최소:.0f}~{r.무작위_포착_최대:.0f})"))
    return pd.DataFrame(rows, columns=["항목", "값"])


def _style(path):
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = load_workbook(path)
    head = PatternFill("solid", fgColor="DCE8F7")
    for ws in wb.worksheets:
        if ws.title in ("설명", "요약"):
            ws.column_dimensions["A"].width = 34; ws.column_dimensions["B"].width = 110
            for row in ws.iter_rows():
                for c in row:
                    c.alignment = Alignment(wrap_text=True, vertical="top")
            ws["A1"].font = Font(bold=True, size=13)
            continue
        for c in ws[1]:
            c.font = Font(bold=True); c.fill = head; c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.freeze_panes = "C2" if ws.title in ("채널운행_진단", "이탈구간") else "A2"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(max(10, len(str(col[0].value or "")) * 1.6), 28)
        ws.row_dimensions[1].height = 32
    wb.save(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None, help="원본 CSV(생략하면 coldeye.paths의 기본 위치)"); ap.add_argument("--out", default=None, help="생략하면 wemeet-data/shared/콜드아이_분석결과.xlsx")
    ap.add_argument("--root", default=".")
    ap.add_argument("--old-root", default=".", help="정의 민감도(out/real_sweep)가 있는 폴더")
    a = ap.parse_args(argv)
    a.csv = a.csv or raw_csv()
    a.out = a.out or str(shared_dir() / "콜드아이_분석결과.xlsx")
    cfg = Config(act_def="v3")
    raw = read_raw(a.csv)
    L, L_cur = to_long(raw), to_long(raw, keep_zero=True); runs = channel_runs(L, cfg)
    ev = episodes(L, runs, cfg, keep_types=ALL_TYPES)
    lb = pd.read_csv(os.path.join(a.root, "out/real_loss/run_losses_band.csv"))
    la = pd.read_csv(os.path.join(a.root, "out/real_loss/run_losses_range.csv"))
    R, tm = _runs_sheet(L, runs, lb, la)
    tm = tm.values
    E = _episodes_sheet(ev, runs)
    S = _summary(L, runs, tm, a.root, L_cur)
    ad = os.path.join(a.root, "out/real_analysis")
    sheets = {"설명": pd.DataFrame(EXPLAIN, columns=["항목", "설명"]), "요약": S, "채널운행_진단": R, "이탈구간": E}
    EL, ES = engine_results(a.root)
    if ES is not None:
        sheets["경보비교"] = ES
        sheets["경보비교_나눔별"] = EL
    p = os.path.join(a.old_root, "out/real_sweep/sweep_summary.csv")
    if os.path.exists(p):       # 중대 이탈 정의 6가지 민감도(예전 학습 방식, 무작위 나눔 3~5번)
        sheets["정의민감도(예전방식)"] = pd.read_csv(p)
    sheets["손실_요약(B)"] = pd.read_csv(os.path.join(a.root, "out/real_loss/summary_band.csv"))
    sheets["손실_요약(A)"] = pd.read_csv(os.path.join(a.root, "out/real_loss/summary_range.csv"))
    sheets["손실_유형별(B)"] = pd.read_csv(os.path.join(a.root, "out/real_loss/by_run_type_band.csv"))
    sheets["근거_기다림규칙"] = pd.read_csv(os.path.join(ad, "A_survival.csv"))
    sheets["근거_설정온도여유"] = pd.read_csv(os.path.join(ad, "B_margin.csv"))
    sheets["근거_경과시간"] = pd.read_csv(os.path.join(ad, "F_elapsed.csv"))
    cde = json.load(open(os.path.join(ad, "CDE.json"), encoding="utf-8"))
    pdl = [(k, kk, json.dumps(vv, ensure_ascii=False) if isinstance(vv, list) else vv)
           for k, d in cde["C_pulldown"].items() for kk, vv in d.items()]
    sheets["근거_예냉"] = pd.DataFrame(pdl, columns=["용도", "항목", "값"])
    with pd.ExcelWriter(a.out, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name, index=False)
    _style(a.out)
    print(a.out, {k: len(v) for k, v in sheets.items()})


if __name__ == "__main__":
    main()
