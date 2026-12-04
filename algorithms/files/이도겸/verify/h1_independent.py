"""H1 핵심 숫자 독립 재계산 (2026-11-30).

기존 모듈(이도겸.alarm / risk / loss)을 쓰지 않고, 문서 설명만 보고 pandas·numpy로 새로 짰다.
검증 구간(운행번호 정렬 60~80%)만 쓴다. 봉인 구간(80~100%) 행은 불러온 직후 버리고 아무 계산도 하지 않는다.
--sealed: 봉인 구간을 연 뒤(이도겸/data/봉인_열기기록.json 있을 때만) 봉인 구간 80~100%로 같은 계산을 하고 경보비교_봉인.csv 와 대조한다(11-30 봉인 열기 전 추가).

정의 해석(문서가 애매한 곳):
  - 격자: 채널 운행(vid, ch)마다 t_min 반올림 분, 첫 유효 관측 분 ~ 마지막 분. 같은 분 겹치면 마지막 값.
    T가 결측이거나 |T| >= 100 이면 결측(범위 밖 아님).
  - 이탈 사건: 범위 밖 분의 격자 위치 차이 <= 5 이면 같은 사건. 시작 s = 첫 범위 밖 분.
  - 예냉: 범위 안 5분 연속이 처음 나오는 그 5분의 첫 위치 전. s가 그 앞이면 예냉 사건(평가 제외).
  - 긴 이탈: 길이(마지막 − 첫 + 1) >= D, 예냉 사건 제외.
  - 포착(등록 정의): 같은 채널 경보 시각 t가 s−10 <= t <= s+D/2 (양끝 포함).
  - 회사 기준: 범위 밖 기록(1분 기록 표의 행, |T|<100)이 나오면 그 채널로 경보,
    같은 운행(= 차량)에서 직전 경보 뒤 20분 미만이면 생략. 같은 시각 여러 칸은 ch 순서.
  - B 지속(모든 칸): 예냉 아닌 사건마다, 경과 = m − s + 1 이 k(thrB_all) 이상이고 그 분이 범위 밖인 첫 분에 1건.
  - 10시간당 경보 = 경보 수 / Σ운행 시간 × 10, 운행 시간 = max(t_max − t_min, 1분).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PARAMS = ROOT / "이도겸" / "data" / "alarm" / "params.json"
OLD = ROOT / "이도겸" / "data" / "alarm" / "경보비교_0-80.csv"
OLD_SEALED = ROOT / "이도겸" / "data" / "alarm" / "경보비교_봉인.csv"
D = {"chilled": 30, "frozen": 60}
GAP, PRE, LEAD_BEFORE, REALERT = 5, 5, 10, 20

# 선택 사항(민감도): 회사 기준에서 |T|>=100 행도 촉발로 볼지, 포착 창 끝을 포함할지, B에서 예냉 사건도 울릴지
BASE_KEEP_ERR = "--base-err" in sys.argv
END_EXCL = "--end-excl" in sys.argv
B_PRECOOL = "--b-precool" in sys.argv
SEALED = "--sealed" in sys.argv
BASE_ALL_CH = "--base-all-ch" in sys.argv      # 회사 기준 경보를 그 분에 범위 밖인 칸 전부에 붙임(경보 수는 차량 알림 1건)


def load_val():
    raw, L, R = pd.read_pickle(ROOT / "out" / "real_raw_L_runs.pkl")
    del raw, R
    v = np.sort(L.vid.unique())
    n = len(v)
    if SEALED:
        if not (ROOT / "이도겸" / "data" / "봉인_열기기록.json").exists():
            raise SystemExit("봉인 구간은 open_sealed 로 연 뒤에만")
        val = v[int(n * 0.8):]
    else:
        val = v[int(n * 0.6):int(n * 0.8)]
    L = L.loc[L.vid.isin(val), ["vid", "ch", "t_min", "T", "lower", "upper", "kind"]].copy()  # 봉인 행 즉시 버림
    return L, val


def events_of(g):
    """한 채널 운행 → 사건 목록 (s, e 실제 분, kind, D, precool, long)."""
    t = np.round(g.t_min.to_numpy(float)).astype(int)
    T = g["T"].to_numpy(float)
    good = np.isfinite(T) & (np.abs(T) < 100)
    if not good.any():
        return [], None
    m0, m1 = t[np.flatnonzero(good)[0]], t.max()
    G = np.full(m1 - m0 + 1, np.nan)
    for ti, Ti, ok in zip(t, T, good):          # 순서대로 덮어쓰기 = 같은 분이면 마지막 값
        if ti >= m0:
            G[ti - m0] = Ti if ok else np.nan
    lo, hi = float(g.lower.iloc[0]), float(g.upper.iloc[0])
    kind = "frozen" if hi <= -10 else "chilled"
    obs = np.isfinite(G)
    out = obs & ((G > hi) | (G < lo))
    inr = obs & ~out
    pc_end = len(G)
    cnt = 0
    for i, x in enumerate(inr):
        cnt = cnt + 1 if x else 0
        if cnt == PRE:
            pc_end = i - PRE + 1
            break
    idx = np.flatnonzero(out)
    ev = []
    if len(idx):
        start = prev = idx[0]
        for i in list(idx[1:]) + [None]:
            if i is not None and i - prev <= GAP:
                prev = i
                continue
            length = prev - start + 1
            ev.append(dict(s=int(start + m0), e=int(prev + m0), kind=kind, D=D[kind],
                           precool=bool(start < pc_end), long=bool(length >= D[kind] and start >= pc_end),
                           out_m=(idx[(idx >= start) & (idx <= prev)] + m0)))
            if i is not None:
                start = prev = i
    return ev, kind


def main():
    p = json.loads(PARAMS.read_text(encoding="utf-8"))
    kB = p["thrB_all"]
    L, val = load_val()
    L = L.sort_values(["vid", "ch", "t_min"], kind="stable")

    # 운행 시간
    span = L.groupby("vid").t_min.agg(["min", "max"])
    hours = (span["max"] - span["min"]).clip(lower=1.0).sum() / 60.0

    # 사건
    evs, kind_mis = [], 0
    for (vid, ch), g in L.groupby(["vid", "ch"], sort=True):
        ev, kind = events_of(g)
        if kind is not None and kind != g.kind.iloc[0]:
            kind_mis += 1
        for e in ev:
            e.update(vid=vid, ch=ch)
            evs.append(e)
    E = pd.DataFrame(evs)
    LE = E[E.long].copy()

    # 회사 기준
    Tv = L["T"].to_numpy(float)
    okT = np.isfinite(Tv) & ((np.abs(Tv) < 100) | BASE_KEEP_ERR)
    outr = okT & ((Tv > L.upper.to_numpy()) | (Tv < L.lower.to_numpy()))
    X = L.loc[outr, ["vid", "ch", "t_min"]].sort_values(["vid", "t_min", "ch"], kind="stable")
    base = []
    for vid, g in X.groupby("vid", sort=False):
        last = -1e18
        for ch, tm in zip(g.ch.to_numpy(), g.t_min.to_numpy()):
            if tm - last >= REALERT:
                base.append((vid, ch, float(np.round(tm))))
                last = tm
    B0 = pd.DataFrame(base, columns=["vid", "ch", "t"])
    n_base = len(B0)                                  # 경보 수 = 차량 알림 수
    if BASE_ALL_CH:
        # 2026-11-30 고정 규칙: 차량 알림 1건을 그 분(반올림 분)에 범위 밖 기록이 있는 칸 전부에 붙인다(포착용)
        Xm = X.assign(t=np.round(X.t_min.to_numpy()))[["vid", "ch", "t"]].drop_duplicates()
        B0 = B0[["vid", "t"]].drop_duplicates().merge(Xm, on=["vid", "t"])[["vid", "ch", "t"]]

    # B 지속(모든 칸)
    bl = []
    for r in E.itertuples():
        if r.precool and not B_PRECOOL:
            continue
        k = kB[r.kind]
        for m in r.out_m:
            if m - r.s + 1 >= k:
                bl.append((r.vid, r.ch, float(m)))
                break
    B1 = pd.DataFrame(bl, columns=["vid", "ch", "t"])

    def capture(A, dwin=False):
        a = A.groupby(["vid", "ch"]).t.apply(np.sort).to_dict()
        hit = []
        for r in LE.itertuples():
            ts = a.get((r.vid, r.ch), np.array([]))
            hi = r.s + (r.D - 1 if dwin else r.D / 2)
            h = ((ts >= r.s - LEAD_BEFORE) & ((ts < hi) if END_EXCL else (ts <= hi))).any()
            hit.append(h)
        return np.array(hit)

    hb, h1 = capture(B0), capture(B1)
    old = pd.read_csv(OLD_SEALED if SEALED else OLD, encoding="utf-8-sig")
    old = old[old.구간 == ("봉인" if SEALED else "검증")]
    ob = old[old.방식.str.startswith("기준선")].iloc[0]
    o1 = old[old.방식.str.startswith("참고: B 지속을 모든 칸에")].iloc[0]
    rows = [
        ("운행 수(검증)", len(val), "README 1,129"),
        ("운행 시간 합(h)", round(hours, 1), ob.경보수 / ob.경보_10h * 10),
        ("긴 이탈 전체", len(LE), ob.긴이탈),
        ("  냉장", int((LE.kind == "chilled").sum()), None),
        ("  냉동", int((LE.kind == "frozen").sum()), None),
        ("회사 기준 경보 수", n_base, ob.경보수),
        ("회사 기준 10시간당", n_base / hours * 10, ob.경보_10h),
        ("회사 기준 포착률(등록)", hb.mean(), ob.포착률_등록),
        ("회사 기준 포착률(D분)", capture(B0, dwin=True).mean(), ob.포착률),
        ("B 모든 칸 경보 수", len(B1), o1.경보수),
        ("B 모든 칸 10시간당", len(B1) / hours * 10, o1.경보_10h),
        ("B 모든 칸 포착률(등록)", h1.mean(), o1.포착률_등록),
    ]
    print(f"kind 불일치 채널 {kind_mis}, 옵션 base_err={BASE_KEEP_ERR} end_excl={END_EXCL} b_precool={B_PRECOOL}")
    for name, a, b in rows:
        try:
            d = (a - b) / b * 100 if b else np.nan
            print(f"{name:24s} {a:>10.4f} {float(b):>10.4f} {d:+7.2f}%")
        except (TypeError, ValueError):
            print(f"{name:24s} {a!s:>10} {b!s:>10}")
    out = Path(__file__).with_name("_h1_independent_events" + ("_봉인" if SEALED else "") + ".pkl")
    pd.to_pickle(dict(LE=LE.drop(columns="out_m"), B0=B0, B1=B1, hb=hb, h1=h1), out)


if __name__ == "__main__":
    main()
