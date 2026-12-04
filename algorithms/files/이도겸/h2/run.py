"""H2 실행: 실데이터 양(10·25·50·100%)별로 '실만 학습' 대 '가상 사전 학습 + 실 마무리 학습'.

평소 실행(검증 구간만 채점, 봉인 구간은 읽지도 않음):
    PYTHONPATH=. .venv/Scripts/python.exe -m 이도겸.h2.run
    옵션: --fracs 0.10,0.25,0.50,1.00  --seeds 0,1,2  --boot-only(저장된 검증 예측으로 표만 다시)
봉인 구간 한 번 채점(코드 고정·해시 기록 뒤 한 번만, 학습 없이 저장된 모델로):
    PYTHONPATH=. .venv/Scripts/python.exe -m 이도겸.h2.run --sealed

결과: 이도겸/data/h2/ (표), 이도겸/data/h2/models/ (모델·해시), out/runs/ (대시보드 학습 곡선)
"""
import argparse
import glob
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from 이도겸.dash.runlog import RunLogger
from 이도겸.h2 import data
from 이도겸.h2.model import CFG, DEV, Net, Seq, fit

OUT = os.path.join(data.ROOT, "이도겸", "data", "h2")
MODELS = os.path.join(OUT, "models")
PREDS = os.path.join(data.CACHE, "preds_val.npz")
N_BOOT = 2000
CRIT_FRACS = (0.10, 0.25)          # 통과 기준을 보는 비율(나머지는 보고만)


def code_hash():
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.py"))):
        h.update(open(f, "rb").read())
    return h.hexdigest()


def subsample(trips_all, f, seed):
    """씨드가 운행 순서를 정하고 앞 f 비율을 쓴다(같은 씨드에서 10% ⊂ 25% ⊂ 50% ⊂ 100%)."""
    u = np.unique(trips_all)
    perm = np.random.default_rng(seed).permutation(u)
    return np.sort(perm[: max(1, int(round(f * len(u))))])


# ---------------------------------------------------------------- 운행 단위 부트스트랩
def _ap_sorted(y, w, ends):
    """점수 내림차순으로 정렬된 y, 가중치 w, 동점 묶음의 끝 위치 ends → 평균 정밀도.
    sklearn average_precision_score 와 같은 정의: Σ (재현율 증가) × 정밀도, 문턱 = 서로 다른 점수."""
    tp = np.cumsum(w * y)[ends]; fp = np.cumsum(w * (1 - y))[ends]
    prec = tp / np.maximum(tp + fp, 1e-12)
    return float(np.sum(np.diff(np.r_[0.0, tp]) * prec) / max(tp[-1], 1e-12))


def boot_diff(y, trip, P_pre, P_real, n_boot=N_BOOT, seed=12345):
    """운행 단위 재표집. 회마다 씨드 평균 PR-AUC 차이(사전 − 실만). 반환 (구간 하한, 상한, 표본 배열)."""
    u, inv = np.unique(trip, return_inverse=True)
    orders = [np.argsort(-p, kind="stable") for p in P_pre + P_real]
    ys = [y[o] for o in orders]; invs = [inv[o] for o in orders]
    ends = [np.flatnonzero(np.r_[np.diff(p[o]) != 0, True]) for p, o in zip(P_pre + P_real, orders)]
    rng = np.random.default_rng(seed); k = len(P_pre); D = np.empty(n_boot)
    for b in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)).astype(float)
        aps = [_ap_sorted(ys[i], cnt[invs[i]], ends[i]) for i in range(len(orders))]
        D[b] = np.mean(aps[:k]) - np.mean(aps[k:])
    return float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5)), D


def tables(y, trip, preds, fracs, seeds, part):
    """preds: {(arm, f, seed): 확률}. 실행별 표·요약 표 저장, 요약 반환."""
    rows = []
    for (arm, f, s), p in preds.items():
        rows.append(dict(갈래=arm, 실데이터비율=f, seed=s, PR_AUC=average_precision_score(y, p)))
    R = pd.DataFrame(rows)
    R.round(5).to_csv(os.path.join(OUT, f"H2_{part}_실행별.csv"), index=False, encoding="utf-8-sig")
    summ = []
    for f in fracs:
        a = R[(R.실데이터비율 == f) & (R.갈래 == "실만")].set_index("seed").PR_AUC
        b = R[(R.실데이터비율 == f) & (R.갈래 == "사전학습")].set_index("seed").PR_AUC
        t0 = time.time()
        lo, hi, _ = boot_diff(y, trip, [preds[("사전학습", f, s)] for s in seeds], [preds[("실만", f, s)] for s in seeds])
        d = (b - a).reindex(seeds)
        summ.append(dict(실데이터비율=f, 실만_평균=a.mean(), 실만_최소=a.min(), 실만_최대=a.max(),
                         사전학습_평균=b.mean(), 사전학습_최소=b.min(), 사전학습_최대=b.max(),
                         차이_평균=d.mean(), 차이_최소=d.min(), 차이_최대=d.max(), 차이_95하한=lo, 차이_95상한=hi,
                         기준대상=f in CRIT_FRACS, 하한_0초과=lo > 0))
        print(f"  부트스트랩 f={f}: 차이 {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] ({time.time() - t0:.0f}s)", flush=True)
    S = pd.DataFrame(summ)
    g0 = R[R.갈래 == "가상만"].PR_AUC
    if len(g0):
        S = pd.concat([pd.DataFrame([dict(실데이터비율=0.0, 사전학습_평균=g0.mean(), 사전학습_최소=g0.min(), 사전학습_최대=g0.max(),
                                          기준대상=False)]), S], ignore_index=True)
    S.round(5).to_csv(os.path.join(OUT, f"H2_{part}_요약.csv"), index=False, encoding="utf-8-sig")
    return S


# ---------------------------------------------------------------- 평소 실행(검증 구간)
def run_validation(a):
    fracs = [float(x) for x in a.fracs.split(",")]; seeds = [int(x) for x in a.seeds.split(",")]
    os.makedirs(MODELS, exist_ok=True)
    t_all = time.time()
    va_G = data.build_real("검증")
    if a.boot_only:
        z = np.load(PREDS, allow_pickle=True)
        preds = {tuple(k): v for k, v in zip(z["keys"], z["vals"])}
        preds = {(k[0], float(k[1]), int(k[2])): v for k, v in preds.items()}
    else:
        tr_G = data.build_real("학습"); sy_tr = data.build_synth("train"); sy_va = data.build_synth("val")
        print(f"정답 분 수: 실 학습 {len(tr_G['y'])} 실 검증 {len(va_G['y'])} 가상 학습 {len(sy_tr['y'])} 가상 검증 {len(sy_va['y'])}"
              f" | 양성 비율 실 학습 {tr_G['y'].mean():.3f} 가상 학습 {sy_tr['y'].mean():.3f} | 장치 {DEV}"
              f" | 준비 {time.time() - t_all:.0f}s", flush=True)
        TR, VA, STR, SVA = Seq(tr_G), Seq(va_G), Seq(sy_tr), Seq(sy_va)
        preds, runs = {}, []
        for s in seeds:
            # 1) 가상 사전 학습(가상 검증으로 멈춤) — 씨드마다 하나, 모든 비율이 같이 씀
            log = RunLogger(f"H2 사전학습(가상) seed{s}", dict(CFG, hypothesis="H2", arm="사전학습-가상단계", seed=s,
                                                              train="v2.7 train/real-rate", stop="v2.7 val/real-rate"))
            with log:
                torch.manual_seed(s); net = Net().to(DEV)
                net, info = fit(net, STR, np.arange(len(STR)), SVA, s, log, f"사전학습 seed{s}")
                pv = VA.predict(net); ap = average_precision_score(VA.y_np, pv)
                log.finish(dict(val_pr_auc_synth=info["best_val_pr_auc"], real_val_pr_auc=ap))
            torch.save(net.state_dict(), os.path.join(MODELS, f"pre_s{s}.pt"))
            preds[("가상만", 0.0, s)] = pv
            runs.append(dict(갈래="가상만", 실데이터비율=0.0, seed=s, 검증_PR_AUC=ap, **info))
            pre_state = {k: v.clone() for k, v in net.state_dict().items()}
            for f in fracs:
                use = subsample(TR.trip, f, s)
                idx = np.flatnonzero(np.isin(TR.trip, use))
                for arm in ("실만", "사전학습"):
                    log = RunLogger(f"H2 {arm} f{f:.2f} seed{s}", dict(CFG, hypothesis="H2", arm=arm, frac=f, seed=s,
                                                                       n_trips=len(use), n_minutes=len(idx),
                                                                       stop="실데이터 검증(운행번호 60~80%)"))
                    with log:
                        torch.manual_seed(s); net = Net().to(DEV)
                        if arm == "사전학습":
                            net.load_state_dict(pre_state)
                        net, info = fit(net, TR, idx, VA, s, log, f"{arm} f{f} seed{s}")
                        pv = VA.predict(net); ap = average_precision_score(VA.y_np, pv)
                        log.finish(dict(val_pr_auc=ap, n_trips=len(use), steps=info["steps"]))
                    torch.save(net.state_dict(), os.path.join(MODELS, f"{'real' if arm == '실만' else 'pre'}_f{f:.2f}_s{s}.pt"))
                    preds[(arm, f, s)] = pv
                    runs.append(dict(갈래=arm, 실데이터비율=f, seed=s, 운행수=len(use), 정답분수=len(idx), 검증_PR_AUC=ap, **info))
        keys = list(preds); np.savez(PREDS, keys=np.array(keys, dtype=object), vals=np.stack([preds[k] for k in keys]))
        pd.DataFrame(runs).round(5).to_csv(os.path.join(OUT, "H2_검증_학습기록.csv"), index=False, encoding="utf-8-sig")
        json.dump(dict(code_sha256=code_hash(), cfg=CFG, fracs=fracs, seeds=seeds, made=time.strftime("%Y-%m-%d %H:%M:%S"),
                       train_minutes=float(time.time() - t_all) / 60),
                  open(os.path.join(MODELS, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    S = tables(va_G["y"], va_G["trip"], preds, fracs, seeds, "검증")
    print(S.round(4).to_string())
    print(f"총 시간 {(time.time() - t_all) / 60:.1f}분")


# ---------------------------------------------------------------- 봉인 구간 한 번 채점(학습 없음)
def run_sealed(a):
    # 2026-11-30 사전 등록 변경(갈래 (c)·마무리 학습 속도 고르기)으로 봉인 채점은 run2 가 맡는다.
    raise SystemExit("설계가 바뀌었다(사전등록 변경 기록 2026-11-30). 봉인 채점은 python -m 이도겸.h2.run2 --sealed 로 한다.")
    man = json.load(open(os.path.join(MODELS, "manifest.json"), encoding="utf-8"))
    done = os.path.join(OUT, "H2_봉인_요약.csv")
    if os.path.exists(done):
        raise SystemExit("봉인 구간은 이미 한 번 열었다(H2_봉인_요약.csv 있음). 다시 열지 않는다.")
    h = code_hash()
    if h != man["code_sha256"]:
        print("주의: 모델을 만든 뒤 코드가 바뀌었다(해시 불일치). 결과를 '사후'로 표시해야 한다.", flush=True)
    G = data.build_real("봉인"); SE = Seq(G)
    preds = {}
    for s in man["seeds"]:
        net = Net().to(DEV); net.load_state_dict(torch.load(os.path.join(MODELS, f"pre_s{s}.pt"), map_location=DEV))
        preds[("가상만", 0.0, s)] = SE.predict(net)
        for f in man["fracs"]:
            for arm, tag in (("실만", "real"), ("사전학습", "pre")):
                net = Net().to(DEV); net.load_state_dict(torch.load(os.path.join(MODELS, f"{tag}_f{f:.2f}_s{s}.pt"), map_location=DEV))
                preds[(arm, f, s)] = SE.predict(net)
    S = tables(G["y"], G["trip"], preds, man["fracs"], man["seeds"], "봉인")
    json.dump(dict(opened=time.strftime("%Y-%m-%d %H:%M:%S"), code_sha256=h, model_code_sha256=man["code_sha256"],
                   post_hoc=h != man["code_sha256"]), open(os.path.join(OUT, "H2_봉인_열기기록.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(S.round(4).to_string())


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fracs", default="0.10,0.25,0.50,1.00"); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--boot-only", action="store_true")
    ap.add_argument("--sealed", action="store_true", help="봉인 구간(운행번호 80~100%) 한 번 채점. 코드 고정 뒤에만.")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    run_sealed(a) if a.sealed else run_validation(a)


if __name__ == "__main__":
    main()
