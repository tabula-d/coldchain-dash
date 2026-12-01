"""봉인 구간(운행번호 80~100%) 한 번 열기 (사전 등록 0절·변경 4·5).

순서: ① 코드가 커밋된 상태인지 확인(관련 파일에 커밋 안 된 변경이 있으면 멈춤) → ② 커밋 번호·데이터 파일 해시·고정 파일 해시·시각 기록
     → ③ H1(경보), H2·H2′(사전 학습), 시뮬레이터 패턴을 차례로 한 번씩 채점
     → ④ (11-30 봉인 열기 전 추가, 사전 등록 변경 17·열기 전 점검) E3 30분 누적 이탈 예측 봉인 평가(자료 만들기 → 저장 모델 평가),
        전제 판정(routesim/premise, 처음 규칙 패턴 1·2·5 — 변경 19), Holm 7개(holm.py), H1 독립 재계산(verify/h1_independent --sealed --base-all-ch) → ⑤ 기록 파일 저장.
이미 열린 기록(이도겸/data/봉인_열기기록.json)이 있으면 다시 열지 않는다(--force 없으면 멈춤 — 다시 돌린 결과는 '사후').
변경 23(12-01, 독립 감사 A): 시뮬레이터 환경 변수(ROUTESIM_·PLUS_)가 셸에 남아 있으면 멈추고 하위 실행에는 넘기지 않는다,
  단계가 실패(rc≠0)하면 그 자리에서 멈추고 기록한다, 판정이 읽는 결과 파일도 해시로 고정한다, 봉인 단계가 가져다 쓰는 모듈을 WATCH에 더한다.
실행: PYTHONPATH=. .venv/Scripts/python -m 이도겸.open_sealed
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC = os.path.join(ROOT, "이도겸", "data", "봉인_열기기록.json")
WATCH = ["이도겸/alarm", "이도겸/h2", "이도겸/routesim", "이도겸/risk/long_exc.py", "이도겸/loss/team_def.py", "이도겸/open_sealed.py",
         "이도겸/explore16", "이도겸/holm.py", "이도겸/verify/h1_independent.py", "이도겸/data/alarm/params.json",
         "이도겸/loss/always_out.py", "이도겸/loss/evidence_model.py", "이도겸/synth/physics.py", "이도겸/synth/labels.py", "이도겸/dash/runlog.py",   # 변경 23
         "이도겸/synth", "coldeye"]                                                                                     # 감사 5-4
FROZEN = ["이도겸/data/alarm/params.json", "이도겸/data/alarm/_cache/modelA.pkl", "이도겸/data/h2/models_v2/manifest.json", "이도겸/data/h2/models_v2/code_hash_허용.json",
          "out/routesim/calib_road.json", "out/routesim/calib_length.json",
          "out/explore16/models/gb_A.pkl", "out/explore16/models/gb_B.pkl", "out/explore16/models/gru_A.pkl", "out/explore16/models/gru_B.pkl",
          "out/explore16/models/gru_B_pre.pkl", "out/explore16/cum30_검증결과.json",
          "out/routesim/calib_t2pool.json", "out/routesim/plus/model_gru.pkl", "out/routesim/plus/model_gb.pkl",   # 변경 19: v4
          "out/routesim/compare_판정.json", "out/routesim/compare_판정_80000.json", "out/routesim/compare_요약_80000.csv",   # 변경 23: 판정이 읽는 결과 파일
          "out/routesim/g5_요약_80000.csv", "out/routesim/robust_v4_판정.json", "out/routesim/tail_check_v4.json",
          "out/routesim/cvar/cvar_판정.json", "out/routesim/h3c_method_check.json"]
ENV_BAN = ("ROUTESIM_", "PLUS_")          # 변경 23: 시뮬레이터 동작을 바꾸는 환경 변수
# 감사 5-3(12-01): 열기 전에 적어 둔 고정 파일 해시(sha256 앞 16자리). 열 때 다르면 멈춘다(--force 없으면). 변경 26 뒤 갱신(12-01 03시, compare_요약·h3c_method).
EXPECT = {
    "이도겸/data/alarm/params.json": "87e7812d1f3ec9e6",
    "이도겸/data/alarm/_cache/modelA.pkl": "fbd70a3c5a566faa",
    "이도겸/data/h2/models_v2/manifest.json": "2dfe8feb7151826d",
    "이도겸/data/h2/models_v2/code_hash_허용.json": "b91ddc4ab22ebdda",
    "out/routesim/calib_road.json": "471aea26e21e0cbb",
    "out/routesim/calib_length.json": "73d60bd3d5fde5ce",
    "out/explore16/models/gb_A.pkl": "1238bfc0170f2080",
    "out/explore16/models/gb_B.pkl": "a807436c8a700b38",
    "out/explore16/models/gru_A.pkl": "f11b8370bbaabf58",
    "out/explore16/models/gru_B.pkl": "5e069be35001611a",
    "out/explore16/models/gru_B_pre.pkl": "209c26febd6f80d1",
    "out/explore16/cum30_검증결과.json": "69cb5d4c07c66e37",
    "out/routesim/calib_t2pool.json": "59cde4c8617c58ce",
    "out/routesim/plus/model_gru.pkl": "7b09d34aa0693007",
    "out/routesim/plus/model_gb.pkl": "f273183d76ec49f1",
    "out/routesim/compare_판정.json": "9ad4946aa4b62294",
    "out/routesim/compare_판정_80000.json": "24d2531af5a7f5e0",
    "out/routesim/compare_요약_80000.csv": "fb9aad34b5af9e62",
    "out/routesim/g5_요약_80000.csv": "3720754a2bc2c3a9",
    "out/routesim/robust_v4_판정.json": "0a139fdaf997a75f",
    "out/routesim/tail_check_v4.json": "40167d6c4bf2823c",
    "out/routesim/cvar/cvar_판정.json": "67ff82a080d40251",
    "out/routesim/h3c_method_check.json": "97deff1c8da0bd5f",
    "out/routesim/vehicle_pool.csv": "bc08ec697f92da95",
    "out/routesim/vehicle_calibrated.pkl": "826679dc4310b35b",
    "out/routesim/calib_events.json": "1ed33f4a7c49ecec",
    "out/routesim/calib_habit.json": "4f2bd0afcf82b1d8",
}
# 감사 5-4: 해시로 함께 남길 원자료 묶음(정렬한 파일별 sha 목록의 sha)
EXPECT_DATA, EXPECT_BUNDLES = "8773ecbe2f38e6cd", {"원자료": "cbe2ff5ae363c724", "날씨_캐시": "bb582c8c99137801", "회복표": "dd529ad24bbab844", "확정_원자료": "02b2e4f7f8f2a79b", "G5_원자료": "4edadd3cbb2e3a87"}       # 감사 6-18: 열기 전 계산(12-01)
BUNDLES = {"원자료": "data/raw/temperature_3months.csv", "날씨_캐시": "cache/om_*.json", "회복표": "out/routesim/recovery_table.csv",
           "확정_원자료": "out/routesim/compare_T?_80000_*.csv", "G5_원자료": "out/routesim/g5_T?_80000_*.csv"}
DATA = os.path.join(ROOT, "out", "real_raw_L_runs.pkl")


def sh(*a):
    p = subprocess.run(a, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if p.returncode != 0:                                   # 감사 5-25: git 이 실패하면 '깨끗함'으로 넘어가지 않는다
        raise SystemExit(f"명령 실패({' '.join(a[:3])}…): {p.stderr.strip()[:300]}")
    return p.stdout.strip()


def sha(fn):
    h = hashlib.sha256()
    with open(fn, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bundle_sha(pat):
    import glob as _g
    fs = sorted(_g.glob(os.path.join(ROOT, pat)))
    h = hashlib.sha256(chr(10).join(f"{os.path.relpath(f, ROOT)}:{sha(f)}" for f in fs).encode("utf-8")).hexdigest()
    return dict(파일수=len(fs), sha256=h)


def run(mod, *args):
    t0 = time.time()
    env = {k: v for k, v in os.environ.items() if not k.startswith(ENV_BAN)}
    p = subprocess.run([sys.executable, "-m", mod, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       env=dict(env, PYTHONPATH=ROOT, PYTHONIOENCODING="utf-8"))
    return dict(module=mod, args=list(args), rc=p.returncode, minutes=round((time.time() - t0) / 60, 1), out_tail=p.stdout[-4000:], err_tail=p.stderr[-2000:])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true")
    ap.add_argument("--resume", action="store_true", help="감사 6-3: 중간 단계가 실패해 멈췄을 때, 성공한 단계는 건너뛰고 나머지만 이어서(사후 표시는 그대로)")
    a = ap.parse_args()
    if os.path.exists(REC) and not (a.force or a.resume):
        print("이미 열었음:", json.load(open(REC, encoding="utf-8"))["opened"], "— 다시 열지 않는다(멈춘 단계를 이어서 하려면 --resume)."); return
    if a.resume and not os.path.exists(REC):
        print("이어서 할 열기 기록이 없다."); return
    bad = sorted(k for k in os.environ if k.startswith(ENV_BAN))
    if bad:
        print("시뮬레이터 환경 변수가 남아 있어 멈춤(지우고 다시):", bad); return
    dirty = sh("git", "status", "--porcelain", "--", *WATCH)
    if dirty:
        print("커밋 안 된 변경이 있어 멈춤:\n" + dirty); return
    sim_files = ["vehicle_pool.csv", "vehicle_calibrated.pkl", "calib_events.json", "calib_habit.json"]       # git 밖(out/) 시뮬레이터 보정 결과
    now = {f: sha(os.path.join(ROOT, f))[:16] if os.path.exists(os.path.join(ROOT, f)) else None for f in EXPECT}
    diff = {f: (EXPECT[f], now[f]) for f in EXPECT if now[f] != EXPECT[f]}
    if diff and not a.force:                                  # 감사 5-3: 열기 전에 고정한 파일이 바뀌었으면 멈춤
        print("고정 파일이 열기 전 기록과 다르다 — 멈춤:", json.dumps(diff, ensure_ascii=False, indent=1)); return
    dsha = sha(DATA)
    bd = {k: bundle_sha(v) for k, v in BUNDLES.items()}
    ddiff = {k: (EXPECT_BUNDLES[k], bd[k]["sha256"][:16]) for k in EXPECT_BUNDLES if bd[k]["sha256"][:16] != EXPECT_BUNDLES[k]}
    if dsha[:16] != EXPECT_DATA:
        ddiff["DATA"] = (EXPECT_DATA, dsha[:16])
    if ddiff and not a.force:                                 # 감사 6-18: 원자료·묶음도 열기 전 기록과 대조
        print("원자료가 열기 전 기록과 다르다 — 멈춤:", ddiff); return
    if a.resume:                                              # 감사 6-3: 이어서 하기 — 성공한 단계는 건너뜀
        rec = json.load(open(REC, encoding="utf-8"))
        done = {(r["module"], tuple(r["args"])) for r in rec.get("runs", []) if r.get("rc") == 0}
        rec.setdefault("resumed", []).append(dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), commit=sh("git", "rev-parse", "HEAD"), skip=sorted(m for m, _ in done)))
        rec.pop("멈춤", None)
    else:
        done = set()
        rec = None
    rec = rec or dict(opened=time.strftime("%Y-%m-%d %H:%M:%S"), commit=sh("git", "rev-parse", "HEAD"), data_sha256=dsha,
               sim_sha256={f: sha(os.path.join(ROOT, "out", "routesim", f)) for f in sim_files},
               frozen_sha256={f: sha(os.path.join(ROOT, f)) if os.path.exists(os.path.join(ROOT, f)) else None for f in FROZEN}, post_hoc=bool(a.force), runs=[],
               env={k: os.environ[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED") if k in os.environ},
               bundles=bd, expect_diff=diff, data_diff=ddiff)
    json.dump(rec, open(REC, "w", encoding="utf-8"), ensure_ascii=False, indent=1)      # 먼저 적어 두어 두 번 열기를 막는다
    for mod, args in (("이도겸.alarm.run", ["--sealed"]), ("이도겸.h2.run2", ["--sealed"]),
                      ("이도겸.routesim.patterns", ["--sealed", "--seed", "2000", "--days", "600", "--tag", "_sealed"]),
                      ("이도겸.routesim.premise", []),                          # 변경 19 전제(처음 규칙: 패턴 1·2·5, 패턴 7은 보고만)
                      ("이도겸.explore16.cum30_data", ["--part", "봉인"]), ("이도겸.explore16.cum30_sealed", ["--part", "봉인"]),
                      ("이도겸.holm", []), ("이도겸.verify.h1_independent", ["--sealed", "--base-all-ch"])):
        if (mod, tuple(args)) in done:
            print(f"[{mod}] 이미 성공 — 건너뜀", flush=True); continue
        r = run(mod, *args); rec["runs"].append(r)
        print(f"[{mod}] rc={r['rc']} {r['minutes']}분\n{r['out_tail'][-1500:]}", flush=True)
        json.dump(rec, open(REC, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if r["rc"] != 0:                                  # 변경 23: 실패하면 그 자리에서 멈춘다(뒤 단계를 실패한 입력으로 돌리지 않음)
            rec["멈춤"] = f"{mod} rc={r['rc']}"
            json.dump(rec, open(REC, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print("단계 실패로 멈춤:", rec["멈춤"], "\n", r["err_tail"][-1500:]); return
    h2r = os.path.join(ROOT, "이도겸", "data", "h2", "H2v2_봉인_열기기록.json")   # 감사 5-25: H2 의 코드 해시 경고(사후 표시)를 함께 남긴다
    if os.path.exists(h2r):
        rec["h2_열기기록"] = json.load(open(h2r, encoding="utf-8"))
        json.dump(rec, open(REC, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("기록:", REC)


if __name__ == "__main__":
    main()
