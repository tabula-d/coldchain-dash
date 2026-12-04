"""봉인 구간(실데이터 운행번호 80~100%)을 기본으로 읽는 옛 분석 경로의 가드 (사전 등록 변경 25, 2026-12-01).

11-28 분석 스크립트 몇 개는 '평가' 분할(지금의 봉인 구간)을 기본으로 읽는다. 봉인 열기 기록(이도겸/data/봉인_열기기록.json)이
없으면 이 경로들을 돌리지 않는다. 봉인 판정은 open_sealed.py 로만 한다.
"""
import os

REC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "봉인_열기기록.json")


def require_open(what=""):
    if not os.path.exists(REC):
        raise SystemExit(f"봉인 구간(80~100%)을 읽는 옛 경로입니다{'(' + what + ')' if what else ''} — 봉인 열기 기록이 없으면 돌리지 않습니다(사전 등록 변경 25).")
