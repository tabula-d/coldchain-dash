"""실데이터 진단 그림 3장. python -m coldeye.real.viz [--out docs/figures]  (먼저 python -m coldeye.real.data 실행)
색: 실데이터 = 파랑(#2a78d6), 시뮬레이터 = 주황(#eb6834), 허용 범위 음영 = 회색. 글자는 검정·회색 잉크만 쓴다."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from coldeye.paths import raw_csv
from matplotlib import font_manager

_have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in _have] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REAL, SIM = "#2a78d6", "#eb6834"
INK, INK2, GRID, BAND, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#d9d8d3", "#fcfcfb"


def _style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)


def fig_bands(runs, path):
    """채널 운행의 중앙 온도 분포를 설정 범위(냉동·냉장)별로. 범위 밖에 쌓인 봉우리 = 설정과 운영이 다른 채널."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), facecolor=SURF)
    bins = np.arange(-35, 31, 1.0)
    for ax, kind, name, rng in ((axes[0], "frozen", "냉동 범위(상한 −18℃ 등)가 걸린 채널", (-30, -18)),
                                (axes[1], "chilled", "냉장 범위(0~10℃)가 걸린 채널", (0, 10))):
        r = runs[(runs.kind == kind) & runs.T_med.notna()]
        _style(ax)
        ax.axvspan(*rng, color=BAND, alpha=0.6, lw=0)
        ax.text(np.mean(rng), 0.97, "허용 범위", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8.5, color=INK2)
        ax.hist(r.T_med.clip(-35, 30), bins=bins, color=REAL, edgecolor=SURF, linewidth=1.0)
        out = (r.out_share >= 0.9).mean()
        ax.set_title(f"{name}\n채널 운행 {len(r):,}개 · 상시 이탈(90% 이상) {out:.0%}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("채널 운행의 중앙 온도(℃)", color=INK2, fontsize=9)
        ax.set_ylabel("채널 운행 수", color=INK2, fontsize=9)
    fig.suptitle("실데이터: 설정 범위와 실제 운영 온도대가 다른 채널이 많다", fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path, dpi=150, facecolor=SURF); plt.close(fig)


def fig_durations(ev_real, ev_sim, path):
    """'가끔 이탈' 채널의 이탈 구간 길이 누적분포: 실데이터 vs 시뮬레이터(real 시나리오)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURF)
    _style(ax); ax.grid(axis="x", color=GRID, lw=0.6)
    for ev, c, name, xy in ((ev_real, REAL, "실데이터", (1.1, None)), (ev_sim, SIM, "시뮬레이터", (6.0, None))):
        x = np.sort(ev.dur.values); y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", color=c, lw=2, label=f"{name} (구간 {len(x):,}개)")
        k = np.searchsorted(x, 5, side="right") / len(x)
        ax.plot([5], [k], "o", ms=8, color=c, mec=SURF, mew=2)
        # 실데이터 글자는 곡선 왼쪽 위, 시뮬레이터 글자는 곡선 오른쪽 아래(겹치지 않게)
        ty = k + 0.1 if name == "실데이터" else k - 0.13
        ax.annotate(f"{name} 5분 이하 {k:.0%}", (5, k), xytext=(xy[0], ty), fontsize=9, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xscale("log"); ax.set_xlim(1, 300); ax.set_ylim(0, 1.02)
    ax.set_xticks([1, 2, 5, 10, 30, 60, 120, 300]); ax.set_xticklabels(["1", "2", "5", "10", "30", "60", "120", "300"])
    ax.set_xlabel("이탈 구간 길이(분, 로그 눈금)", color=INK2, fontsize=9); ax.set_ylabel("누적 비율", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("이탈 구간 길이: 실데이터는 짧은 튐과 긴 이탈이 둘 다 시뮬레이터보다 많다", fontsize=10.5, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=150, facecolor=SURF); plt.close(fig)


NAMES = {"episodic": "가끔 이탈(일반 이탈 구간)", "mode_mismatch": "운영 온도대 ≠ 설정 범위", "setpoint_high": "냉동 설정온도가 범위보다 높음",
         "unstable": "불안정·계속 상승(실제 문제 후보)", "no_cooling": "냉각 안 됨(상온)", "too_cold": "냉장 과냉",
         "no_sensor": "센서 미연결(기록 없음·늘 0.0℃)"}


def fig_alert_sources(by_type, path):
    """현행 규칙(차량 20분) 알림이 어떤 채널 운행에서 나오는지."""
    s = pd.Series(by_type).rename(index=NAMES).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 3.6), facecolor=SURF)
    _style(ax); ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, lw=0.6)
    ax.barh(s.index, s.values, color=REAL, height=0.6, edgecolor=SURF, linewidth=2)
    for i, v in enumerate(s.values):
        ax.text(v + 0.008, i, f"{v:.0%}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, max(s.values) * 1.15); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="y", labelsize=9, colors=INK)
    setting = sum(by_type.get(k, 0) for k in ("mode_mismatch", "setpoint_high", "no_cooling", "too_cold"))
    ax.set_title(f"현행 규칙 알림의 출처 — 설정 문제 4종이 {setting:.0%}", fontsize=10.5, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=150, facecolor=SURF); plt.close(fig)


KIND_NAME = {"chilled": "냉장", "frozen": "냉동"}


def fig_wait(tab, path):
    """A. '이탈이 k분 이어지면 알림' 규칙: 기다리는 시간별 알림 수(10시간당)와 정밀도(유예 시간을 넘긴 비율)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), facecolor=SURF)
    for ax, kind in zip(axes, ("chilled", "frozen")):
        g = tab[tab.kind == kind].sort_values("기다림_분")
        _style(ax); ax.grid(axis="x", color=GRID, lw=0.6)
        ax.plot(g["알림_10시간당"], g["정밀도"], "-", color=REAL, lw=2)
        ax.plot(g["알림_10시간당"], g["정밀도"], "o", color=REAL, ms=8, mec=SURF, mew=2)
        for r in g.itertuples():
            if r.기다림_분 in (1, 5, 10, 20, 30):
                ax.annotate(f"{r.기다림_분}분", (r.알림_10시간당, r.정밀도), xytext=(6, 4), textcoords="offset points",
                            fontsize=8.5, color=INK)
        G = int(g["유예_분"].iat[0])
        ax.set_title(f"{KIND_NAME[kind]}: {G}분 넘게 이어질 이탈을 'k분 기다렸다' 알릴 때", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("관리자 알림 수(운행 10시간당)", color=INK2, fontsize=9)
        ax.set_ylabel(f"정밀도: 알림 중 {G}분을 넘긴 비율", color=INK2, fontsize=9)
        ax.set_ylim(0, 1.05); ax.set_xlim(left=0)
    fig.suptitle("이미 오래 이어진 이탈일수록 계속 이어진다 — 기다릴수록 알림은 줄고 정밀도는 오른다(대신 늦게 알림)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path, dpi=150, facecolor=SURF); plt.close(fig)


def fig_margin(marg, path):
    """B. 평소 온도(중앙값)의 상한까지 여유별 이탈 구간 수(시간당)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), facecolor=SURF)
    for ax, kind in zip(axes, ("chilled", "frozen")):
        g = marg[marg.kind == kind].reset_index(drop=True)
        lab = [s.replace("(-99, ", "≤ ").replace("(8, 99]", "> 8").replace("(", "").replace("]", "").replace(", ", "~")
               for s in g["상한까지_여유"]]
        lab = [x if not x.startswith("≤") else "≤ 1" for x in lab]
        _style(ax)
        ax.bar(range(len(g)), g["이탈구간_시간당"], color=REAL, width=0.7, edgecolor=SURF, linewidth=2)
        for i, (v, n) in enumerate(zip(g["이탈구간_시간당"], g["채널운행"])):
            ax.text(i, v + max(g["이탈구간_시간당"]) * 0.02, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(g))); ax.set_xticklabels(lab, fontsize=8.5)
        ax.set_xlabel("평소 온도의 상한까지 여유(℃) = 상한 − 채널 운행 중앙 온도", color=INK2, fontsize=9)
        ax.set_ylabel("이탈 구간 수(시간당)", color=INK2, fontsize=9)
        ax.set_title(f"{KIND_NAME[kind]} 채널 운행 {int(g['채널운행'].sum()):,}개(이탈 없음·가끔 이탈)", fontsize=10, color=INK, loc="left")
    fig.suptitle("평소 온도가 상한에 가까울수록 이탈이 잦다 (상관관계, 차량 성능 차이도 섞여 있음)", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path, dpi=150, facecolor=SURF); plt.close(fig)


RULE = "#1baf7a"


def fig_engine(cmp_, path, title="평가 운행(학습에 안 쓴 운행), 운행 나눔 5번 평균 — 왼쪽 위일수록 좋다"):
    """평가 운행에서 방식별 알림 수(10시간당)와 중대 사건 포착률. 색 = 방식 묶음(현행·지속시간 규칙·엔진), 점마다 이름표."""
    c = cmp_.copy()
    c["x"] = c["알림_10시간당_대당"]; c["y"] = c["대응필요_포착"].str.rstrip("%").astype(float) / 100
    groups = (("현행 규칙", c[c["방식"].str.startswith("현행")], SIM),
              ("지속시간 규칙", c[c["방식"].str.startswith("규칙")], RULE),
              ("엔진", c[c["방식"].isin(["엔진: 2차 + E5", "엔진: 보내는 알림 전체"])], REAL))
    fig, ax = plt.subplots(figsize=(8.5, 4.6), facecolor=SURF)
    _style(ax); ax.grid(axis="x", color=GRID, lw=0.6)
    for name, g, col in groups:
        ax.plot(g.x, g.y, "o", ms=9, color=col, mec=SURF, mew=2, label=name, zorder=3)
        for r in g.itertuples():
            lab = r.방식.split(": ")[1]
            # 가까운 점끼리 이름표가 겹치지 않게: 엔진 점은 왼쪽 위·위로 뺀다
            off, ha, va = {"2차 + E5": ((-8, 6), "right", "bottom"),
                           "보내는 알림 전체": ((0, 10), "center", "bottom")}.get(lab, ((7, -4), "left", "top"))
            ax.annotate(f"{lab}\n{r.x:.1f}건 · {r.y:.0%}", (r.x, r.y), xytext=off, textcoords="offset points",
                        fontsize=8, color=INK, va=va, ha=ha)
    ax.set_xscale("log"); ax.set_xlim(0.8, 60)
    ax.set_xticks([1, 2, 5, 10, 20, 50]); ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.set_ylim(0.5, 1.04)
    ax.set_xlabel("알림 수(운행 10시간당, 로그 눈금)", color=INK2, fontsize=9)
    ax.set_ylabel("중대 사건 포착률", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=150, facecolor=SURF); plt.close(fig)


def analysis_figs(adir="out/real_analysis", out="docs/figures"):
    fig_wait(pd.read_csv(os.path.join(adir, "A_survival.csv")), os.path.join(out, "real_wait_rule.png"))
    fig_margin(pd.read_csv(os.path.join(adir, "B_margin.csv")), os.path.join(out, "real_setpoint_margin.png"))


def main(argv=None):
    from coldeye.config import Config
    from coldeye.real.data import episodes, channel_runs, replay_current, sim_long, to_long, read_raw
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None, help="원본 CSV(생략하면 coldeye.paths의 기본 위치)"); ap.add_argument("--out", default="docs/figures"); ap.add_argument("--sim-n", type=int, default=300)
    a = ap.parse_args(argv)
    a.csv = a.csv or raw_csv()
    os.makedirs(a.out, exist_ok=True)
    cfg = Config()
    L = to_long(read_raw(a.csv)); runs = channel_runs(L, cfg); ev = episodes(L, runs, cfg)
    Ls = sim_long("real", a.sim_n); rs = channel_runs(Ls, cfg); evs = episodes(Ls, rs, cfg)
    fig_bands(runs, os.path.join(a.out, "real_bands.png"))
    fig_durations(ev, evs, os.path.join(a.out, "real_vs_sim_durations.png"))
    fig_alert_sources(replay_current(L, runs, cfg)["vehicle"]["by_type"], os.path.join(a.out, "real_alert_sources.png"))


if __name__ == "__main__":
    main()
