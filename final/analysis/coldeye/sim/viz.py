"""원인별 온도 패턴 그림(출원 10-2025-0122359, 책자 #3의 '패턴 시각화'에 대응, 원문 미공개라 책자 요약 기준)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from coldeye.engine.cause import pattern_curves

from matplotlib import font_manager

_have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in _have] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_patterns(d, ev, path, kinds=("chilled", "frozen")):
    fig, axes = plt.subplots(1, len(kinds), figsize=(6 * len(kinds), 4.2), sharey=False)
    for ax, kind in zip(axes, kinds):
        dk = d[d.kind == kind]; ek = ev[ev.kind == kind]
        grid, cur = pattern_curves(dk, ek)
        for c, (med, lo, hi, n) in sorted(cur.items(), key=lambda x: -x[1][3]):
            if n < 5: continue
            line, = ax.plot(grid, med, lw=2, label=f"{c} ({n}건)")
            ax.fill_between(grid, lo, hi, color=line.get_color(), alpha=0.12, lw=0)
        ax.axhline(0, color="k", lw=0.8, ls="--"); ax.axvline(0, color="gray", lw=0.8)
        ax.set_title({"chilled": "냉장 채널", "frozen": "냉동 채널"}[kind])
        ax.set_xlabel("이탈 시작 기준 시각(분)"); ax.set_ylabel("온도 - 상한(℃)")
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("원인별 이탈 전후 온도 패턴 (시뮬레이터, 중앙값과 25~75% 범위)", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
