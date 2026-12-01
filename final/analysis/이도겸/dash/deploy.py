"""대시보드 한 번에 올리기 (2026-12-01).

하는 일
  1) 데이터 다시 만들기 → 비공개 저장소 dash-data 브랜치에 올림 (build --push)
  2) 화면 파일(index.html·rank.html·truck3d.html)을 공개 저장소 coldchain-dash로 복사
  3) 바뀐 게 있으면 noreply 주소(tabula-d)로 커밋하고 올림 — 개인 메일 주소는 절대 쓰지 않는다

실행(저장소 맨 위 폴더에서)
  .venv\\Scripts\\python -m 이도겸.dash.deploy                 # 데이터 + 화면
  .venv\\Scripts\\python -m 이도겸.dash.deploy --pages-only    # 화면 코드만
  .venv\\Scripts\\python -m 이도겸.dash.deploy --data-only     # 데이터만
  .venv\\Scripts\\python -m 이도겸.dash.deploy --dry-run       # 무엇이 바뀌는지만 보기
  -m "메시지"로 공개 저장소 커밋 메시지를 정할 수 있다.
"""
import argparse
import filecmp
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DASH = os.path.join(ROOT, "이도겸", "dash")
PUBLIC = os.path.normpath(os.path.join(ROOT, "..", "coldchain-dash"))
PAGES = ("index.html", "rank.html", "truck3d.html")
BUILD_ARGS = ["--real", "--ds", "out/v27_splits/train/real-rate", "--max-trips", "150", "--push", "--out", "out/dash/dashboard_data.json"]
# 공개 화면이 토큰 없이 읽는 데이터(사용자 결정: 저장소 공개 12-01) — 공개 저장소 data/ 에 함께 올림
PUB_DATA = {"data/dashboard_data.json": os.path.join(ROOT, "out", "dash", "dashboard_data.json"), "data/rank.json": os.path.join(ROOT, "out", "dash", "rank.json")}
IDENT = {"GIT_AUTHOR_NAME": "tabula-d", "GIT_AUTHOR_EMAIL": "tabula-d@users.noreply.github.com",
         "GIT_COMMITTER_NAME": "tabula-d", "GIT_COMMITTER_EMAIL": "tabula-d@users.noreply.github.com"}
PUBLIC_REMOTE = "tabula-d/coldchain-dash"
# 공개 화면 코드에 들어가면 안 되는 것(개인 메일, 키 이름)
BAN = re.compile(r"@gmail\.com|@corecontact|serviceKey=|api[_-]?key\s*[:=]\s*['\"][A-Za-z0-9]", re.I)


def git(*a, cwd=PUBLIC, env=None):
    p = subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, encoding="utf-8", env=env)
    if p.returncode != 0:
        raise SystemExit(f"git {' '.join(a[:2])} 실패: {p.stderr.strip()[:300]}")
    return p.stdout.strip()


def data(dry):
    if os.environ.get("DASH_UNSEAL") == "1":
        raise SystemExit("DASH_UNSEAL=1 상태에서는 올리지 않는다(평가 구간 원자료가 섞임).")
    if dry:
        print("[데이터] (dry-run) build", " ".join(BUILD_ARGS)); return
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, "-m", "이도겸.dash.build", *BUILD_ARGS], cwd=ROOT, env=env, text=True, encoding="utf-8", capture_output=True)
    print("\n".join(l for l in p.stdout.splitlines() if l.startswith("[")))
    if p.returncode != 0:
        raise SystemExit(f"데이터 빌드 실패:\n{p.stderr[-1500:]}")


def pages(dry, msg):
    if not os.path.isdir(os.path.join(PUBLIC, ".git")):
        raise SystemExit(f"공개 저장소 폴더가 없다: {PUBLIC}")
    if PUBLIC_REMOTE not in git("remote", "get-url", "origin"):
        raise SystemExit("coldchain-dash의 origin이 예상한 저장소가 아니다 — 멈춤")
    if git("status", "--porcelain"):
        raise SystemExit("coldchain-dash에 커밋 안 된 변경이 있다 — 먼저 정리하고 다시")
    changed = [f for f in PAGES if not (os.path.exists(os.path.join(PUBLIC, f)) and filecmp.cmp(os.path.join(DASH, f), os.path.join(PUBLIC, f), shallow=False))]
    data_changed = [k for k, src in PUB_DATA.items() if os.path.exists(src) and not (os.path.exists(os.path.join(PUBLIC, k)) and filecmp.cmp(src, os.path.join(PUBLIC, k), shallow=False))]
    for f in changed:
        bad = BAN.search(open(os.path.join(DASH, f), encoding="utf-8").read())
        if bad:
            raise SystemExit(f"{f}에 공개하면 안 되는 문자열이 있다({bad.group(0)}) — 멈춤")
    if not changed and not data_changed:
        print("[화면] 바뀐 파일 없음"); return
    print("[화면] 바뀐 파일:", ", ".join(changed + data_changed))
    if dry:
        return
    for f in changed:
        shutil.copyfile(os.path.join(DASH, f), os.path.join(PUBLIC, f))
    for k in data_changed:
        os.makedirs(os.path.dirname(os.path.join(PUBLIC, k)), exist_ok=True)
        shutil.copyfile(PUB_DATA[k], os.path.join(PUBLIC, k))
    git("add", *(changed + data_changed))
    changed = changed + data_changed
    git("commit", "-q", "-m", msg or f"Update dashboard pages ({', '.join(changed)})", env=dict(os.environ, **IDENT))
    who = git("log", "-1", "--format=%ae %ce")
    if any(e != IDENT["GIT_AUTHOR_EMAIL"] for e in who.split()):
        raise SystemExit(f"커밋 주소가 noreply가 아니다({who}) — 올리지 않음. git reset HEAD~1 로 되돌릴 것")
    git("push", "-q", "origin", "HEAD")
    print("[화면] 올림:", git("log", "-1", "--format=%h %s"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--pages-only", action="store_true")
    g.add_argument("--data-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("-m", "--message", default=None, help="공개 저장소 커밋 메시지(영문 권장)")
    a = ap.parse_args()
    if not a.pages_only:
        data(a.dry_run)
    if not a.data_only:
        pages(a.dry_run, a.message)
    print("끝" + (" (dry-run, 아무것도 올리지 않음)" if a.dry_run else ""))


if __name__ == "__main__":
    main()
