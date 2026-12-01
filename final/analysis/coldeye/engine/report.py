"""위밋 화면 형식의 결과 (반영요청 C 2.2).

- 운행일지·온도지표 KPI를 위밋 정의 그대로: 이탈률 = 이탈 기록 수 ÷ 수집 기록 수 × 100
  (기록 수 기준, 두 채널 중 하나라도 이탈한 기록 — 매뉴얼 온도지표 예시와 맞아떨어지는 계산, 종합 조사 2.5절)
- 옆에 사건 단위 지표(사건 수, 중대 사건, 누적 열노출 ℃·분, 최장 이탈, 시간 기준 이탈 비율)를 나란히 둔다.
  "기존 지표로는 같은 이탈률이지만 사건으로 보면 다르다"를 보여 주는 표.
- 알림 이력: 위밋 형식(차량번호, 내용, 발생일시) + 토스트(채널, 온도) + 우리 추가 열.
"""
import hashlib

import numpy as np
import pandas as pd

from coldeye.core.excursion import segments


def mask_id(x, salt=""):
    """차량번호·운행ID를 해시(회사 사내 실행 패키지의 출력용)."""
    return hashlib.sha256(f"{salt}{x}".encode()).hexdigest()[:10]


def wemeet_kpis(obs):
    """obs: 서버에 도착한 기록(채널별 long). 운행(vid)마다 위밋 운행일지·온도지표 항목."""
    rows = []
    for vid, g in obs.groupby("vid"):
        rec = g.groupby("idx" if "idx" in g else "step").agg(out=("out", "max"), t=("t_min", "first"))
        row = {"운행": vid, "총 수집 건수": len(rec), "총 이탈 건수": int(rec.out.sum()),
               "이탈률(%)": round(100 * rec.out.mean(), 2),
               "운행시간(h)": round((g.t_min.max() - g.t_min.min()) / 60, 2),
               "거리(km)": round(float(g.dist_km.max()) if "dist_km" in g else np.nan, 1)}
        for ch, c in g.groupby("ch"):
            ok = (c["T"] >= -300) & (c["T"] <= 100)                       # 센서 이상('이상')은 평균에서 뺀다
            row[f"{ch}채널 이탈 건수"] = int(c.out.sum()); row[f"{ch}채널 평균온도"] = round(c["T"][ok].mean(), 1)
        # 시간 기준 이탈 비율: 다음 기록까지 간격(최대 1분)으로 가중 — 수신 간격이 고르지 않으면 이탈률과 달라진다
        t = rec.t.values; w = np.minimum(np.r_[np.diff(t), 0.0], 1.0)
        row["이탈 시간 비율(%)"] = round(100 * float((w * rec.out.values).sum() / max(w.sum(), 1e-9)), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def event_kpis(obs, ev, merge_gap=5.0):
    """운행마다 사건 단위 지표. ev: evaluate.events(중대 여부 포함). 누적 열노출은 기록값 기준 상한 초과 ℃·분."""
    rows = []
    for vid, g in obs.groupby("vid"):
        e = ev[ev.vid == vid]
        expo = 0.0
        for _, c in g.sort_values("t_min").groupby("ch"):
            t = c.t_min.values; dt = np.minimum(np.r_[np.diff(t), 0.0], 1.0)
            expo += float((np.maximum(c["T"].values - c.upper.values, 0) * dt).sum())
        rows.append({"운행": vid, "이탈 사건 수": len(e), "중대 사건 수": int(e.act.sum()),
                     "누적 열노출(℃·분)": round(expo, 1),
                     "최장 이탈(분)": round(float(e.dur.max()), 1) if len(e) else 0.0,
                     "사건 지속 중앙값(분)": round(float(e.dur.median()), 1) if len(e) else 0.0})
    return pd.DataFrame(rows)


def side_by_side(obs, ev):
    return wemeet_kpis(obs).merge(event_kpis(obs, ev), on="운행")


def alert_history(A, base="2026-09-01 05:00:00", plates=None):
    """우리 엔진 알림을 위밋 알림 이력 형식에 추가 열을 붙여 낸다."""
    if not len(A):
        return pd.DataFrame()
    t0 = pd.Timestamp(base)
    keep = A[A.level.isin(["1차(기사)", "2차(관리자)", "E5 설정 오류", "E7 공백"])]
    out = pd.DataFrame({
        "차량번호": keep.vid.map(plates) if plates is not None else keep.vid,
        "내용": "온도 설정범위를 벗어났습니다.",
        "발생일시": t0 + pd.to_timedelta(keep.t_alert, unit="min"),
        "채널": keep.ch.astype(str) + "채널",
        "온도": keep["T"].map(lambda x: f"{x:.1f}°C" if pd.notna(x) else ""),
        "단계": keep.level,
        "사건 유형": keep.get("type", pd.Series("", index=keep.index)).fillna(""),
        "추정 원인": keep.get("cause", pd.Series("", index=keep.index)).fillna(""),
        "우선순위": keep.get("priority", pd.Series("", index=keep.index)).fillna("기사 안내"),
        "예상 손실(기본, 원)": keep.get("loss", pd.Series(None, index=keep.index)).map(
            lambda x: x["loss_krw"] if isinstance(x, dict) else ""),
    })
    out.loc[keep.level.values == "E7 공백", "내용"] = "온도 기록이 들어오지 않습니다(공백)."
    out.loc[keep.level.values == "E5 설정 오류", "내용"] = "채널 설정 범위를 점검하세요(설정 오류 의심)."
    return out.sort_values("발생일시").reset_index(drop=True)
