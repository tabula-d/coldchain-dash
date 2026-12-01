"""대시보드 데이터 파일을 만들고, 비공개 저장소의 dash-data 브랜치에 올린다.

화면(공개 GitHub Pages)은 팀원 각자의 GitHub 토큰으로 이 브랜치를 읽는다. 데이터는 공개되지 않는다.

  # 데이터셋 + 학습 기록을 만들어 올리기
  .venv\\Scripts\\python -m 이도겸.dash.build --ds 이도겸/data/v2.7/enriched --push
  # 학습 중: 1분마다 학습 기록만 다시 만들어 바뀌었으면 올리기(데이터셋은 마지막에 올린 것 유지)
  .venv\\Scripts\\python -m 이도겸.dash.build --runs-only --push --watch 60
  # 파일 하나로(끌어다 놓기용). 한눈에·배차 예시 지도·신뢰도 자료(board.py)는 extra.json 으로 늘 함께 만든다
  .venv\\Scripts\\python -m 이도겸.dash.build --out out/dash_bundle.json

--ds를 안 주면 csv가 있는 가상 데이터셋을 모두 넣는다. --real이면 실데이터 3개월도 넣는다.
봉인(결정 기록 M): 실데이터 운행번호 순 80~100%, 그 운행을 배경으로 만든 가상 평가 세트, 봉인 운행의 모델 예측은 넣지 않는다(server.py).
dash-data 브랜치는 커밋 하나만 두고 매번 덮어쓴다(기록이 쌓여 저장소가 커지지 않게). 작업 폴더는 건드리지 않는다.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import time

from 이도겸.dash import board
from 이도겸.dash import server as S
from 이도겸.dash.runlog import ROOT, _clean

SPLIT_DIR = os.path.join(ROOT, "out", "dash")
BRANCH = "dash-data"


def _compact(v, nd=2):
    return [None if x is None or x != x else round(float(x), nd) for x in v]


def trip_series(ds_id, trip):
    s = S.trip_payload(ds_id, trip)
    for c in s["ch"].values():
        c["temp"] = _compact(c["temp"])
        if "cum" in c:
            c["cum"] = _compact(c["cum"], 0)      # 누적 손실 ℃·분은 정수면 충분
        for k in ("lo", "hi"):
            u = set(c[k])
            c[k] = c[k][0] if len(u) == 1 else _compact(c[k])     # 거의 늘 상수
    s["t"] = _compact(s["t"])
    s["events"] = [{k: v for k, v in e.items() if v == v} for e in s["events"]]
    return s


def _rle(v):
    out = []
    for x in v:
        if out and out[-1][0] == x: out[-1][1] += 1
        else: out.append([x, 1])
    return out


def pub_series(s):
    """공개 조각 파일용으로 줄인 운행 그래프(화면 expandSeries가 되살림): 1분 간격 시간은 시작·개수, 상태는 연속 묶음, 온도 0.1℃, 누적은 정수."""
    s = dict(s)
    t = s.get("t") or []
    if t and all(t[i] == t[0] + i for i in range(len(t))):
        s["t"], s["t0"], s["tn"] = None, t[0], len(t)
    if isinstance(s.get("status"), list):
        s["status"], s["st_rle"] = None, _rle(s["status"])
    for c in s["ch"].values():
        c["temp"] = [None if x is None else round(x, 1) for x in c["temp"]]
        if "cum" in c:
            c["cum"] = [None if x is None else int(x) for x in c["cum"]]
    return {k: v for k, v in s.items() if v is not None}


SLUG = lambda i: "real" if i == S.rel(S.REAL_CSV) else i.replace("out/", "").replace("/", "_").replace("\\", "_")
PER_FILE = 60      # 조각 파일 하나에 운행 60개(약 0.3MB)


def write_series_dir(ids, root, prefix):
    """운행 그래프 전부를 데이터셋별 조각 파일로(root/<slug>/<n>.json). 반환: 화면용 색인 {데이터셋: {dir, per, trips}}"""
    import shutil
    idx = {}
    for i in ids:
        P = S.dataset_payload(i)
        trips = sorted(int(t["trip"]) for t in P["trips"])
        d = os.path.join(root, SLUG(i))
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        for b in range(0, len(trips), PER_FILE):
            chunk = {str(t): pub_series(trip_series(i, t)) for t in trips[b:b + PER_FILE]}
            _dump(chunk, os.path.join(d, f"{b // PER_FILE}.json"))
        idx[i] = dict(dir=f"{prefix}/{SLUG(i)}", per=PER_FILE, trips=trips)
        print(f"[그래프 조각] {i}: 운행 {len(trips)}개 → {-(-len(trips) // PER_FILE)}개 파일", flush=True)
    return idx


def build_datasets(ids, real=False, max_trips=0):
    all_ds = S.list_datasets()
    ids = ids or [d["id"] for d in all_ds if d["kind"] == "synth" and d["has_trips"]]
    ids = [i.replace("\\", "/").rstrip("/") for i in ids]
    if real:
        ids = [S.rel(S.REAL_CSV)] + ids
    B = dict(built=_now(), datasets=[], ds={}, series={})
    for i in ids:
        meta = next((d for d in all_ds if d["id"] == i), dict(id=i, name=i, kind="synth", has_trips=True))
        P = S.dataset_payload(i)
        trips = [t["trip"] for t in P["trips"]]
        if max_trips:
            # 화면에서 사람들이 누르는 운행부터: 위험 순위 위쪽 2/3, 출발 설정 점검 목록 앞쪽, 운행번호 순 대응 필요 운행
            T = P["trips"]
            rk = sorted(T, key=lambda t: -((t.get("risk") if t.get("risk") is not None else -1) * 1e6 + (t.get("loss") or 0)))
            pick = [t["trip"] for t in rk[: max_trips * 2 // 3]]
            pick += [s["trip"] for s in (P.get("ops") or {}).get("setup", [])][: max_trips // 6]
            pick += sorted(t["trip"] for t in T if t["status"] == "action")
            trips = list(dict.fromkeys(pick))[:max_trips]
        B["datasets"].append(meta)
        B["ds"][i] = P
        B["series"][i] = {str(t): trip_series(i, t) for t in trips}
        print(f"[데이터셋] {i}: 운행 {P['n_trips']}개, 그래프 {len(trips)}개", flush=True)
    return B


def build_runs():
    runs = S.list_runs()
    return dict(built=_now(), runs=runs, run={r["id"]: S.run_payload(r["id"]) for r in runs}, exp=S.experiments(runs))


def write_preds(runs):
    """예측이 있는 실행마다 preds__<id>.json(브랜치 안은 폴더 없이 평평하게). 반환: {이름: 경로}"""
    out = {}
    for r in runs:
        if r.get("preds"):
            name = f"preds__{r['id']}.json"
            out[name] = _dump(S.preds_payload(r["id"]), os.path.join(SPLIT_DIR, name))
    return out


def _now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def _dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return path


def _git(*args, inp=None):
    env = dict(os.environ)
    if not subprocess.run(["git", "config", "user.email"], cwd=ROOT, capture_output=True).stdout.strip():
        # 이 PC에 git 사용자 설정이 없으면 저장소 커밋과 같은 작성자를 쓴다
        who = subprocess.run(["git", "log", "-1", "--format=%an%n%ae"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
        env.update(GIT_AUTHOR_NAME=who[0], GIT_AUTHOR_EMAIL=who[1], GIT_COMMITTER_NAME=who[0], GIT_COMMITTER_EMAIL=who[1])
    r = subprocess.run(["git", *args], cwd=ROOT, input=inp, capture_output=True, text=True, encoding="utf-8", env=env)
    if r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout.strip()


def push(files, msg):
    """files = {브랜치 안 이름: 로컬 경로}. 체크아웃 없이 커밋 하나를 만들어 dash-data에 강제로 올린다."""
    lines = [f"100644 blob {_git('hash-object', '-w', p)}\t{name}" for name, p in sorted(files.items())]
    tree = _git("mktree", "-z", inp="\0".join(lines) + "\0")   # -z: 윈도우 줄바꿈(\r)이 파일 이름에 붙지 않게
    commit = _git("commit-tree", tree, "-m", msg)
    _git("push", "-f", "origin", f"{commit}:refs/heads/{BRANCH}")
    print(f"[올림] origin/{BRANCH} ← {commit[:8]} ({', '.join(files)})", flush=True)


_BD = os.path.join(os.path.dirname(__file__), "brand")
BRAND = {"brand_logo.png": os.path.join(_BD, "logo.png"), "brand_mark.png": os.path.join(_BD, "mark.png"), "brand.json": os.path.join(_BD, "brand.json")}


RANK = os.path.join(ROOT, "out", "explore16", "rank_card.json")     # 관제 보조 순위(검증 구간 실데이터 재생, explore16/rank_card.py) — 실데이터라 비공개 브랜치에만


def rank_files():
    if not os.path.exists(RANK):
        return {}
    sj = os.path.join(ROOT, "out", "explore16", "cum30_봉인결과.json")      # 평가 구간을 연 뒤의 E3 최종 결과(요약 수치만)
    if not os.path.exists(sj):
        return {"rank.json": RANK}
    R, J = json.load(open(RANK, encoding="utf-8")), json.load(open(sj, encoding="utf-8"))
    g = J["짝비교"]["기준선 → GRU-B"]
    R["cum30_sealed"] = dict(MAE_감소=round(g["MAE_감소"], 2), ci=[round(x, 2) for x in g["구간95"]], 운행=J.get("운행"), 통과=J.get("S1", {}).get("통과"))
    p = os.path.join(ROOT, "out", "dash", "rank.json")
    json.dump(R, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    return {"rank.json": p}


def brand_files():
    """회사 로고(있으면). 공개 화면 코드에는 넣지 않고, 토큰으로 읽는 비공개 브랜치에만 둔다."""
    return {k: p for k, p in BRAND.items() if os.path.exists(p)}


def _fp(R):
    body = json.dumps(_clean({k: R[k] for k in ("runs", "run", "exp")}), sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(body.encode("utf-8")).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", action="append", help="데이터셋 폴더(저장소 기준 경로). 여러 번 쓸 수 있다")
    ap.add_argument("--real", action="store_true", help="실데이터 3개월도 넣는다")
    ap.add_argument("--max-trips", type=int, default=0, help="데이터셋마다 운행 그래프를 이만큼만(0 = 전부)")
    ap.add_argument("--runs-only", action="store_true", help="학습 기록만 다시 만든다")
    ap.add_argument("--push", action="store_true", help=f"비공개 저장소 {BRANCH} 브랜치에 올린다")
    ap.add_argument("--watch", type=int, default=0, help="이 초마다 학습 기록을 다시 만들어 바뀌면 올린다(Ctrl+C로 끝)")
    ap.add_argument("--out", default=None, help="파일 하나로 저장(끌어다 놓기용)")
    ap.add_argument("--series-dir", default=None, help="--out 과 함께: 모든 운행 그래프를 이 폴더에 조각 파일로(공개 화면이 필요할 때 읽음)")
    a = ap.parse_args(argv)
    if S.UNSEAL and not S.OPENED and (a.push or a.out):     # 평가 구간을 연 뒤(열기 기록 있음)에는 전체를 올려도 됨                     # 감사 B-64: 봉인 해제 상태로 데이터를 올리거나 묶음 파일을 만들지 않는다
        raise SystemExit("DASH_UNSEAL=1 상태에서는 --push/--out 을 하지 않는다(봉인 구간이 섞임). 환경 변수를 지우고 다시.")
    if a.real and not S.UNSEAL:                            # 감사 B-64: 화면 봉인 경계(원자료 운행번호)와 분석 봉인 경계(기록 있는 운행)가 같은지 확인
        from 이도겸.alarm import data as AD
        raw_, L_, _ = AD.load()
        c1, c2 = int(S.seal_cut(raw_.trip.unique())), int(AD.split_ids(raw_, L_)["봉인"].min())
        if c1 != c2:
            raise SystemExit(f"봉인 경계가 다르다: 화면 {c1} 대 분석 {c2} — 멈춤")

    dsp, rnp = os.path.join(SPLIT_DIR, "datasets.json"), os.path.join(SPLIT_DIR, "runs.json")
    if not a.runs_only:
        D = build_datasets(a.ds, a.real, a.max_trips)
        _dump(D, dsp)
    R = build_runs()
    _dump(R, rnp)
    print(f"[학습 기록] {len(R['runs'])}개 · 파일 {SPLIT_DIR}", flush=True)
    xp = os.path.join(SPLIT_DIR, "extra.json")     # 한눈에·배차 예시 지도·신뢰도(데이터셋과 무관, 매번 새로)
    X = board.extra_payload()
    _dump(X, xp)
    print(f"[한눈에·배차 예시·신뢰도] {xp}" + (f" · 빠진 것 {X['errors']}" if X.get("errors") else ""), flush=True)
    if a.out:
        if a.runs_only:
            D = json.load(open(dsp, encoding="utf-8"))
        preds = {r["id"]: S.preds_payload(r["id"]) for r in R["runs"] if r.get("preds")}
        rp = rank_files().get("rank.json")                     # 평가 구간 E3 결과를 붙인 것(있으면)
        rank = json.load(open(rp, encoding="utf-8")) if rp else None
        B = dict(D, preds=preds, extra=X, rank=rank, **{k: R[k] for k in ("runs", "run", "exp")})
        if a.series_dir:     # 그래프는 조각 파일로 — 묶음에는 색인만(묶음이 가벼워지고 운행 전부를 볼 수 있음)
            B["series_index"] = write_series_dir([d["id"] for d in D["datasets"]], os.path.join(ROOT, a.series_dir), "data/series")
            B["series"] = {}
        _dump(B, os.path.join(ROOT, a.out))
        print(f"[저장] {a.out} — 위밋 실운행 값이 들어 있음(공개 저장소 coldchain-dash에 올리는 것은 12-01 사용자 결정, deploy.py)")
    if not a.push:
        return
    if not os.path.exists(dsp):
        raise SystemExit("데이터셋 파일이 없습니다. 먼저 --runs-only 없이 한 번 올리세요.")
    push({"datasets.json": dsp, "runs.json": rnp, "extra.json": xp, **write_preds(R["runs"]), **rank_files(), **brand_files()}, f"dashboard data {_now()}")
    last = _fp(R)
    while a.watch:
        time.sleep(a.watch)
        R = build_runs()
        if _fp(R) != last:          # 학습 기록이 바뀌었을 때만 올린다
            _dump(R, rnp)
            push({"datasets.json": dsp, "runs.json": rnp, "extra.json": xp, **write_preds(R["runs"]), **rank_files(), **brand_files()}, f"dashboard runs {_now()}")
            last = _fp(R)


if __name__ == "__main__":
    main()
