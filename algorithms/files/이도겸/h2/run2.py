"""H2 보완 실행(사전 등록 변경 기록 2026-11-30): 세 갈래 + 마무리 학습 속도 고르기.

갈래 (실데이터 학습 구간의 f 비율로 마지막 학습, f = 0.10·0.25·0.50·1.00, 씨드 0·1·2, 같은 씨드 = 같은 운행 표본)
  (a) 실만        : 처음부터 실데이터 f 비율로 학습
  (b) 가상 사전   : v2.7 가상(train/real-rate)으로 사전 학습(가상 val로 멈춤, lr 1e-3) → 실데이터 f 비율로 마무리
  (c) 실배경 사전 : v2.7 학습 세트가 배경으로 쓴 실운행 1,500개(trips.csv 의 bg_trip) 기록 그대로(사건 없음,
                    같은 전처리·같은 정답 함수 from_real)로 사전 학습 → 실데이터 f 비율로 마무리.
                    사전 학습 분량 = 같은 씨드의 (b)가 고른 시점의 걸음 수(검증 없이 고정, lr 1e-3).
  참고: 가상만·실배경만(마무리 없음)도 채점한다.
마무리(=(a)의 학습) 속도: {1e-4, 3e-4}. 갈래×비율마다 실데이터 검증 PR-AUC 씨드 평균이 높은 쪽(같으면 작은 값). 세 갈래 같은 규칙.
가설: H2 = (b) − (a), H2′ = (b) − (c). 통과 기준(봉인 구간): 10%·25%에서 95% 구간 하한 > 0.

평소 실행(검증 구간만, 봉인 구간은 읽지 않음):
    PYTHONPATH=. .venv/Scripts/python.exe -m 이도겸.h2.run2  [--boot-only]
봉인 구간 한 번 채점(코드 고정·해시 기록 뒤 한 번만, 학습 없이 저장된 모델로):
    PYTHONPATH=. .venv/Scripts/python.exe -m 이도겸.h2.run2 --sealed
결과: 이도겸/data/h2/H2v2_* (표), 이도겸/data/h2/models_v2/ (모델·고른 속도·해시), out/runs/ (학습 곡선)
"""
import argparse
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
from 이도겸.h2.run import OUT, boot_diff, code_hash, subsample

MODELS = os.path.join(OUT, "models_v2")
PREDS = os.path.join(data.CACHE, "preds_val_v2.npz")
FRACS = (0.10, 0.25, 0.50, 1.00)
SEEDS = (0, 1, 2)
LRS = (1e-4, 3e-4)
# 사전 등록 변경 5(봉인 전): (a)는 처음부터 학습이라 '마무리 속도' 두 값으로는 덜 배웠다(13번이 걸음 상한 10,000에 닿음).
# (a)만 후보에 1e-3(원래 사전 등록 값)을 더하고 걸음 상한을 30,000으로. (b)·(c)는 그대로.
LRS_ARM = {"a": (1e-4, 3e-4, 1e-3), "b": LRS, "c": LRS}
MAX_CHECKS_ARM = {"a": 150}
CRIT = (0.10, 0.25)
ARMS = {"a": "(a) 실만", "b": "(b) 가상 사전", "c": "(c) 실배경 사전"}
REF = {"b0": "가상만(마무리 없음)", "c0": "실배경만(마무리 없음)"}


def build_bg():
    """v2.7 학습 세트(train/real-rate)의 배경 실운행 기록 그대로 → 격자."""
    def make():
        import pickle
        L = pickle.load(open(data.PKL, "rb"))[1]
        bg = pd.read_csv(os.path.join(data.SYN, "train", "real-rate", "trips.csv"), usecols=["bg_trip"]).bg_trip.unique()
        assert np.isin(bg, data.split_ids(L)["학습"]).all(), "배경 운행이 학습 구간 밖에 있다"
        return data.to_grid(data.from_real(L[L.vid.isin(bg)]))
    return data._cached("real_bg_v27train", make)


def mname(arm, f, s, lr=None):
    if f == 0.0:
        return f"pre{arm}_s{s}.pt"
    return f"{arm}_f{f:.2f}_s{s}_lr{lr:.0e}.pt"


def tables(y, trip, P, chosen, part):
    """P: {(arm, f, s): 확률}(고른 속도의 예측). 실행별·요약 표 저장."""
    rows = [dict(갈래=ARMS.get(a, REF.get(a + "0", a)), 실데이터비율=f, seed=s, PR_AUC=average_precision_score(y, p))
            for (a, f, s), p in P.items()]
    R = pd.DataFrame(rows); R.round(5).to_csv(os.path.join(OUT, f"H2v2_{part}_실행별.csv"), index=False, encoding="utf-8-sig")
    S = []
    for f in (0.0,) + FRACS:
        r = dict(실데이터비율=f)
        for a in "abc":
            v = np.array([average_precision_score(y, P[(a, f, s)]) for s in SEEDS if (a, f, s) in P])
            if len(v):
                r.update({f"{a}_평균": v.mean(), f"{a}_최소": v.min(), f"{a}_최대": v.max()})
                if f > 0:
                    r[f"{a}_마무리lr"] = chosen[f"{a}_{f:.2f}"]
        if f > 0:
            for x, z in (("b", "a"), ("b", "c")):
                t0 = time.time()
                lo, hi, Dz = boot_diff(y, trip, [P[(x, f, s)] for s in SEEDS], [P[(z, f, s)] for s in SEEDS])
                r.update({f"{x}-{z}": r[f"{x}_평균"] - r[f"{z}_평균"], f"{x}-{z}_95하한": lo, f"{x}-{z}_95상한": hi,
                          f"{x}-{z}_p": float((Dz <= 0).mean())})          # Holm용 한쪽 p(사전 등록 변경 5)
                print(f"  부트스트랩 f={f} {x}-{z}: {r[f'{x}-{z}']:+.4f} [{lo:+.4f}, {hi:+.4f}] ({time.time() - t0:.0f}s)", flush=True)
            r["기준대상"] = f in CRIT
        S.append(r)
    S = pd.DataFrame(S); S.round(5).to_csv(os.path.join(OUT, f"H2v2_{part}_요약.csv"), index=False, encoding="utf-8-sig")
    return S


def run_validation(a):
    os.makedirs(MODELS, exist_ok=True); t_all = time.time()
    va_G = data.build_real("검증")
    if a.boot_only or a.rerun_a:
        z = np.load(PREDS, allow_pickle=True)
        allp = {(k[0], float(k[1]), int(k[2]), float(k[3])): v for k, v in zip(z["keys"], z["vals"])}
        rec = pd.read_csv(os.path.join(OUT, "H2v2_검증_학습기록.csv"))
        if a.rerun_a:                                   # (a)만 다시: 기존 (a) 기록을 버리고 새 후보·상한으로
            TR, VA = Seq(data.build_real("학습")), Seq(va_G)
            allp = {k: v for k, v in allp.items() if k[0] != "a"}; rec = rec[rec.갈래 != "a"].to_dict("records")
            for s in SEEDS:
                for f in FRACS:
                    use = subsample(TR.trip, f, s); idx = np.flatnonzero(np.isin(TR.trip, use))
                    for lr in LRS_ARM["a"]:
                        with RunLogger(f"H2v2 a f{f:.2f} seed{s} lr{lr:.0e} (재학습)",
                                       dict(CFG, hypothesis="H2v2", arm=ARMS["a"], frac=f, seed=s, finetune_lr=lr, n_trips=len(use), max_checks=MAX_CHECKS_ARM["a"])) as log:
                            torch.manual_seed(s); net = Net().to(DEV)
                            net, info = fit(net, TR, idx, VA, s, log, f"a f{f} seed{s} lr{lr:.0e}", lr=lr, max_checks=MAX_CHECKS_ARM["a"])
                            pv = VA.predict(net); ap = average_precision_score(VA.y_np, pv)
                            log.finish(dict(val_pr_auc=ap, steps=info["steps"]))
                        torch.save(net.state_dict(), os.path.join(MODELS, mname("a", f, s, lr)))
                        allp[("a", f, s, lr)] = pv
                        rec.append(dict(갈래="a", 실데이터비율=f, seed=s, lr=lr, 검증_PR_AUC=ap, 걸음=info["steps"],
                                        에포크=info["steps"] * CFG["batch"] / len(idx), 멈춘점검=info["best_check"], 운행수=len(use)))
            keys = list(allp)
            np.savez(PREDS, keys=np.array(keys, dtype=object), vals=np.stack([allp[k] for k in keys]))
            rec = pd.DataFrame(rec); rec.round(5).to_csv(os.path.join(OUT, "H2v2_검증_학습기록.csv"), index=False, encoding="utf-8-sig")
    else:
        tr_G, sy_tr, sy_va, bg_G = data.build_real("학습"), data.build_synth("train"), data.build_synth("val"), build_bg()
        print(f"정답 분 수: 실 학습 {len(tr_G['y'])} 검증 {len(va_G['y'])} 가상 학습 {len(sy_tr['y'])} 실배경 {len(bg_G['y'])}"
              f" (배경 운행 {len(np.unique(bg_G['trip']))}) | 장치 {DEV}", flush=True)
        TR, VA, STR, SVA, BG = Seq(tr_G), Seq(va_G), Seq(sy_tr), Seq(sy_va), Seq(bg_G)
        allp, rec = {}, []
        for s in SEEDS:
            pre = {}
            # (b) 가상 사전 학습: 가상 val 로 멈춤
            with RunLogger(f"H2v2 사전(b 가상) seed{s}", dict(CFG, hypothesis="H2v2", arm="b-사전", seed=s)) as log:
                torch.manual_seed(s); net = Net().to(DEV)
                net, info = fit(net, STR, np.arange(len(STR)), SVA, s, log, f"b 사전 seed{s}")
                steps_b = (info["best_check"] + 1) * CFG["steps_per_check"]
                pv = VA.predict(net); log.finish(dict(real_val_pr_auc=average_precision_score(VA.y_np, pv), steps_used=steps_b))
            torch.save(net.state_dict(), os.path.join(MODELS, mname("b", 0.0, s))); pre["b"] = net.state_dict()
            allp[("b", 0.0, s, 0.0)] = pv
            rec.append(dict(갈래="b", 실데이터비율=0.0, seed=s, lr=CFG["lr"], 검증_PR_AUC=average_precision_score(VA.y_np, pv),
                            걸음=steps_b, 에포크=steps_b * CFG["batch"] / len(STR), 멈춘점검=info["best_check"]))
            # (c) 실배경 사전 학습: (b)와 같은 걸음 수, 검증 없이 고정
            with RunLogger(f"H2v2 사전(c 실배경) seed{s}", dict(CFG, hypothesis="H2v2", arm="c-사전", seed=s, fixed_steps=steps_b)) as log:
                torch.manual_seed(s); net = Net().to(DEV)
                net, _ = fit(net, BG, np.arange(len(BG)), None, s, log, f"c 사전 seed{s}", fixed_steps=steps_b)
                pv = VA.predict(net); log.finish(dict(real_val_pr_auc=average_precision_score(VA.y_np, pv), steps_used=steps_b))
            torch.save(net.state_dict(), os.path.join(MODELS, mname("c", 0.0, s))); pre["c"] = net.state_dict()
            allp[("c", 0.0, s, 0.0)] = pv
            rec.append(dict(갈래="c", 실데이터비율=0.0, seed=s, lr=CFG["lr"], 검증_PR_AUC=average_precision_score(VA.y_np, pv),
                            걸음=steps_b, 에포크=steps_b * CFG["batch"] / len(BG), 멈춘점검=-1))
            pre = {k: {n: v.detach().clone() for n, v in st.items()} for k, st in pre.items()}
            for f in FRACS:
                use = subsample(TR.trip, f, s); idx = np.flatnonzero(np.isin(TR.trip, use))
                for arm in "abc":
                    for lr in LRS:
                        with RunLogger(f"H2v2 {arm} f{f:.2f} seed{s} lr{lr:.0e}",
                                       dict(CFG, hypothesis="H2v2", arm=ARMS[arm], frac=f, seed=s, finetune_lr=lr, n_trips=len(use))) as log:
                            torch.manual_seed(s); net = Net().to(DEV)
                            if arm != "a":
                                net.load_state_dict(pre[arm])
                            net, info = fit(net, TR, idx, VA, s, log, f"{arm} f{f} seed{s} lr{lr:.0e}", lr=lr)
                            pv = VA.predict(net); ap = average_precision_score(VA.y_np, pv)
                            log.finish(dict(val_pr_auc=ap, steps=info["steps"]))
                        torch.save(net.state_dict(), os.path.join(MODELS, mname(arm, f, s, lr)))
                        allp[(arm, f, s, lr)] = pv
                        rec.append(dict(갈래=arm, 실데이터비율=f, seed=s, lr=lr, 검증_PR_AUC=ap, 걸음=info["steps"],
                                        에포크=info["steps"] * CFG["batch"] / len(idx), 멈춘점검=info["best_check"], 운행수=len(use)))
        keys = list(allp)
        np.savez(PREDS, keys=np.array(keys, dtype=object), vals=np.stack([allp[k] for k in keys]))
        rec = pd.DataFrame(rec); rec.round(5).to_csv(os.path.join(OUT, "H2v2_검증_학습기록.csv"), index=False, encoding="utf-8-sig")
    # 마무리 학습 속도 고르기: 갈래×비율마다 씨드 평균 검증 PR-AUC 가 높은 쪽(같으면 작은 값)
    chosen, ch_rows = {}, []
    for arm in "abc":
        for f in FRACS:
            m = {lr: rec[(rec.갈래 == arm) & np.isclose(rec.실데이터비율, f) & np.isclose(rec.lr, lr)].검증_PR_AUC.mean() for lr in LRS_ARM[arm]}
            best = max(LRS_ARM[arm], key=lambda lr: (round(m[lr], 6), -lr))
            chosen[f"{arm}_{f:.2f}"] = best
            ch_rows.append(dict(갈래=ARMS[arm], 실데이터비율=f, 고른_lr=best, **{f"검증평균_lr{lr:.0e}": m[lr] for lr in LRS_ARM[arm]}))
    pd.DataFrame(ch_rows).round(5).to_csv(os.path.join(OUT, "H2v2_검증_학습속도선택.csv"), index=False, encoding="utf-8-sig")
    P = {(arm, 0.0, s): allp[(arm, 0.0, s, 0.0)] for arm in "bc" for s in SEEDS}
    P.update({(arm, f, s): allp[(arm, f, s, chosen[f"{arm}_{f:.2f}"])] for arm in "abc" for f in FRACS for s in SEEDS})
    S = tables(va_G["y"], va_G["trip"], P, chosen, "검증")
    if not a.boot_only:
        json.dump(dict(code_sha256=code_hash(), cfg=CFG, fracs=FRACS, seeds=SEEDS, lrs={k: list(v) for k, v in LRS_ARM.items()}, max_checks_arm=MAX_CHECKS_ARM, chosen_lr=chosen,
                       made=time.strftime("%Y-%m-%d %H:%M:%S"), minutes=(time.time() - t_all) / 60),
                  open(os.path.join(MODELS, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(S.round(4).to_string()); print(f"총 시간 {(time.time() - t_all) / 60:.1f}분")


def run_sealed(a):
    man = json.load(open(os.path.join(MODELS, "manifest.json"), encoding="utf-8"))
    if os.path.exists(os.path.join(OUT, "H2v2_봉인_요약.csv")) or os.path.exists(os.path.join(OUT, "H2_봉인_요약.csv")):
        raise SystemExit("봉인 구간은 이미 한 번 열었다. 다시 열지 않는다.")
    h = code_hash()
    alw = os.path.join(MODELS, "code_hash_허용.json")            # 감사 6-2: 모델 동작과 무관한 바뀜(봉인 가드 등)으로 생긴 지문 — 근거와 함께 코드 밖에 둔다
    allowed = {man["code_sha256"]} | set(json.load(open(alw, encoding="utf-8"))["허용"] if os.path.exists(alw) else [])
    if h not in allowed:
        print("주의: 모델을 만든 뒤 코드가 바뀌었다(해시 불일치). 결과를 '사후'로 표시해야 한다.", flush=True)
    G = data.build_real("봉인"); SE = Seq(G); chosen = man["chosen_lr"]

    def pred(fn):
        net = Net().to(DEV); net.load_state_dict(torch.load(os.path.join(MODELS, fn), map_location=DEV)); return SE.predict(net)
    P = {(arm, 0.0, s): pred(mname(arm, 0.0, s)) for arm in "bc" for s in SEEDS}
    P.update({(arm, f, s): pred(mname(arm, f, s, chosen[f"{arm}_{f:.2f}"])) for arm in "abc" for f in FRACS for s in SEEDS})
    S = tables(G["y"], G["trip"], P, chosen, "봉인")
    json.dump(dict(opened=time.strftime("%Y-%m-%d %H:%M:%S"), code_sha256=h, model_code_sha256=man["code_sha256"],
                   post_hoc=h not in allowed), open(os.path.join(OUT, "H2v2_봉인_열기기록.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(S.round(4).to_string())


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot-only", action="store_true")
    ap.add_argument("--rerun-a", action="store_true", help="(a)만 새 후보(1e-3 추가)·걸음 상한 30,000으로 다시 학습(사전 등록 변경 5)")
    ap.add_argument("--sealed", action="store_true", help="봉인 구간(운행번호 80~100%) 한 번 채점. 코드 고정 뒤에만.")
    a = ap.parse_args()
    _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if a.sealed and not os.path.exists(os.path.join(_root, "이도겸", "data", "봉인_열기기록.json")):   # 감사 5-24: 봉인 구간은 open_sealed 로만
        raise SystemExit("봉인 열기 기록이 없다 — 봉인 구간은 python -m 이도겸.open_sealed 로만 연다")
    run_sealed(a) if a.sealed else run_validation(a)


if __name__ == "__main__":
    main()
