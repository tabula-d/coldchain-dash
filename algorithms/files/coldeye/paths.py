"""데이터 위치는 이 파일 한 곳에서만 정한다 (docs/결정기록.md, 2026-11-24·11-26).

2026-11-26부터 팀 공유를 위해 데이터를 비공개 저장소 안 data/ 폴더에 올린다.
찾는 순서: 환경변수 WEMEET_DATA_DIR → 저장소 안 data/ → 저장소 옆 wemeet-data/(예전 방식).

    wemeet-algo/              코드(이 저장소)
      data/
        raw/                  위밋 원본(temperature_3months.csv). 고치지 않는다
        shared/               팀원끼리 주고받는 파일(분석결과 엑셀 등)

PowerShell에서 한 번만: [Environment]::SetEnvironmentVariable("WEMEET_DATA_DIR", "D:\\wemeet-data", "User")
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW_NAME = "temperature_3months.csv"


def data_dir():
    env = os.environ.get("WEMEET_DATA_DIR")
    if env:
        return Path(env)
    inside = REPO / "data"
    if (inside / "raw" / RAW_NAME).exists():
        return inside
    outside = REPO.parent / "wemeet-data"
    return outside if (outside / "raw" / RAW_NAME).exists() else inside


def raw_csv():
    """위밋 원본 CSV 경로. 없으면 어디에 두면 되는지 알려 준다."""
    p = data_dir() / "raw" / RAW_NAME
    if not p.exists():
        raise FileNotFoundError(f"원본 데이터가 없습니다: {p}\n"
                                f"원본 CSV를 이 위치에 두거나, 환경변수 WEMEET_DATA_DIR로 데이터 폴더를 지정하세요.")
    return str(p)


def shared_dir():
    p = data_dir() / "shared"
    p.mkdir(parents=True, exist_ok=True)
    return p
