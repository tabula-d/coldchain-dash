"""사건 주입형 가상데이터 생성기 (2026-11-27, 문제 9개용 — 이도겸/synth/problems.py).

방식(통합 보고서 9.1·9.3): 위밋 실제 운행 중 전처리로 깨끗하다고 표시된 운행을 배경으로 깔고, 정답(원인·시작 시각·
품목)을 아는 사건을 물리 모델(physics.py)로 만든 편차만 더한다. 배경 덕분에 센서 흔들림·사이클·기록 간격은 실데이터 그대로다.

순환 방지(9.6): 배경은 엔진 학습 운행(운행번호 순서 앞 60%)에서만 뽑는다. 평가 운행 20%는 생성기에도 쓰지 않는다.
생성기 파라미터는 실데이터 적률과 물리 범위로만 정하고(엔진 결과를 보고 고치지 않는다), 버전 문자열을 결과에 남긴다.

실행:  python -m 이도겸.synth.generate [--n 1500] [--mode enriched|real-rate] [--agg first|mean|max] [--weather auto]
출력(out/synth/<tag>/):
  synthetic_trips.csv   위밋 원본과 같은 열(한글 머리글)의 1분 기록. 운행번호는 900000번대
  events.csv            주입 사건 정답(채널별 한 줄): 유형·원인 묶음·관련 문제·시작/끝·알림 필요 여부·파라미터·결과(이탈 여부·최대 폭)
  trips.csv             운행 정답: 배경 운행, 코스 유형, 거점·출발 시각·외기, 정차·문 개방 수, 냉동기 정지 습관, 품목
  losses.csv            채널 운행 × 배정 품목의 손실(하한·기본·상한)과 배경만 있었을 때의 손실(= 사건 탓 손실)
  weather_used.csv      쓴 외기 출처와 기간
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from coldeye.config import Config
from coldeye.core.excursion import out_flag
from 이도겸.synth import physics as ph
from 이도겸.synth.problems import DISPLAY, EVENTS, SHOULD_ALERT, SHOULD_NOT_ALERT
from 이도겸.synth.weather import get_hourly

VERSION = "synth-v2.7 (2026-11-28, v2.6 + 실데이터 냉각 사이클 보정·가정 정리; 이전: 2026-11-28, v2.5 + 대표 배경 보정; 이전: 2026-11-27, v2.4 + 조사 인사이트: 공회전 능력 저하·빈 상자 회수 개방·간선 법정 휴게·센서 치우침·국산 과채 동결점)"
# v2에서 바뀐 것(이도겸/문제정의_가상데이터_2026-11-27.md 8장, 진단: research_notes/위밋 가상데이터 보완 조사/C_가상데이터_진단):
#  1) 배경 = '깨끗한 운행'만이 아니라 학습 구간의 이탈 없음·가끔 이탈 운행 전부. 배경에 원래 있던 이탈은 'bg_episode'(원인 모름)로
#     정답표에 남기고 그 앞뒤에는 사건을 주입하지 않는다. 배경은 되도록 한 번씩만 쓴다(재사용 최소).
#  2) 배경 = 느린 기준선 + 온오프 사이클 성분. 냉동기가 꺼진 구간(정차 중 정지·제상·고장·냉각 안 됨)에서는 사이클 성분을 지운다
#     (v1은 더하기만 해서 냉동기가 꺼져도 압축기 톱니가 남았다).
#  3) 설정 문제: 운영대 불일치는 반대 칸 종류의 실제 채널 운행(기증 운행)을 그 수준으로 옮겨 쓰고, 냉각 안 됨은 물리값만 쓴다.
#  4) 센서 필터 시작값 버그 수정(physics.probe).
#  5) 사건마다 관측된 차이(max_delta_c)·관측 가능(detectable)·겹침(overlap)·채점 대상(scored) 열.
POLICY = "v2.7"          # v1 = v1.1 재현, v2 = v2.1(센서 신호 사실감 보완), v2.2 = v2.1 + 배송 유형·센서 위치·하역 중 OFF·화물 층
DETECT_C = 1.0          # 관측 가능 기준: 배경 대비 1℃ 이상 차이(실데이터 1분 변화 중앙 크기 0.3~0.9℃보다 큼)
DT = 10.0
TRIP_BASE = 900000

# 코스 유형(통합 보고서 9.4): 비중, 하루 방문지 수, 근무 시간(h), 정차 중앙값(분), 정차당 문 개방 평균, 개방 1회 중앙값(분), 출발 시각 범위(시)
# 비중은 위밋 실명 고객 대수 구성(식자재 유통 약 61%, 3PL 약 22%)을 따른다. 편의점·가정배송은 작게.
ROUTES = {
    "외식 식자재": (0.36, (10, 20), 7.0, 10.0, 2.0, 5.0, (0, 8)),
    "급식": (0.20, (5, 15), 5.0, 10.0, 2.0, 5.0, (5, 8)),
    "3PL 간선·지선": (0.22, (6, 11), 9.5, 14.0, 1.5, 5.0, (6, 15)),
    "프랜차이즈": (0.12, (8, 15), 6.0, 8.0, 2.0, 4.0, (3, 7)),
    "편의점 저온": (0.05, (15, 27), 7.0, 5.0, 1.5, 2.0, (21, 25)),
    "가정배송": (0.05, (30, 60), 8.0, 3.0, 1.2, 1.5, (22, 26)),
}
CHILLED_ITEM_MIX = {"외식 식자재": {"조리식품": .3, "엽채류": .3, "가금육": .25, "우유": .15},
                    "급식": {"조리식품": .3, "엽채류": .35, "가금육": .2, "우유": .15},
                    "3PL 간선·지선": {"조리식품": .25, "엽채류": .2, "가금육": .3, "우유": .25},
                    "프랜차이즈": {"가금육": .5, "조리식품": .3, "우유": .2},
                    "편의점 저온": {"조리식품": .5, "우유": .4, "엽채류": .1},
                    "가정배송": {"엽채류": .35, "조리식품": .3, "우유": .2, "가금육": .15}}

# 사건 비율. real-rate = 실데이터·문헌 수준, enriched = 평가에 쓸 만큼 장비 사건을 늘림(결과에 모드를 꼭 적는다)
RATES = {
    # 설정 문제 4종 비율과 설정온도 여유는 run()이 실데이터 채널 운행에서 칸 종류별로 계산한다(real_targets).
    # 장비 사건(failure·degradation)은 real-rate에서 실데이터 '불안정 상시 이탈' 4.2%에 맞춘 값, enriched는 평가용으로 늘린 값.
    "real-rate": dict(failure=0.03, degradation=0.06, overcool_2c=0.3, overcool_1c=0.05,
                      tamper=0.01,
                      gaps_per_trip=0.5, off_habit=0.25),
    "context": dict(failure=0.03, degradation=0.06, overcool_2c=0.3, overcool_1c=0.05, tamper=0.01, gaps_per_trip=0.5, off_habit=0.25),
    "enriched": dict(failure=0.08, degradation=0.15, overcool_2c=0.3, overcool_1c=0.05,
                     tamper=0.03,
                     gaps_per_trip=0.5, off_habit=0.25),
}
# v2에서만 쓰는 주입 밀도(policy=v1이면 무시 → v1 재현 유지). 배경 실제 운행에 이미 (라벨 없는) 정차·문 개방·제상·예냉이 있으므로
# 주입은 그 위에 '시험용 사건'을 얹는 것이다. 많이 얹을수록 운행 하나하나가 실데이터에서 멀어진다(판별 AUC, 600개 운행 보정):
#   주입 없음(설정·장비만) 0.50 / 문 0.3·제상 0 0.54 / 문 0.5·제상 0.3 0.57 / 문 1.0·제상 1.0 0.62 / v1 0.91.
# real-rate = 사실감 우선(낮은 밀도), enriched = 평가 표본 우선(높은 밀도, 사실감이 낮아짐을 결과에 적는다).
RATES_V2 = {
    "real-rate": dict(stop_frac=0.3, defrost_frac=0.3, precool_scale=0.6, overcool_2c=0.15, defrost_med_min=180.0, g_ac_w_k=(100.0, 400.0)),
    "enriched": dict(stop_frac=0.6, defrost_frac=0.6, precool_scale=0.6, overcool_2c=0.3, defrost_med_min=180.0, g_ac_w_k=(100.0, 400.0)),
    # 상황 정보 모드(v2.4 + context.csv용): 정차·제상을 전부 물리 계산에 넣는다 → 상황 정보(정차 비율 약 18%)와 온도가 서로 맞는다.
    #  대신 온도 사실감은 real-rate보다 낮다(판별 AUC 약 0.59). '상황 정보의 값어치' 시험용
    "context": dict(stop_frac=1.0, defrost_frac=1.0, precool_scale=0.6, overcool_2c=0.15, defrost_med_min=180.0, g_ac_w_k=(100.0, 400.0)),
}
# ───────── v2.2: 배송 유형 7개(조사 D·F, 2026-11-27) ─────────
# 위밋의 '운행'은 하루 근무가 아니라 배송 구간 하나로 보인다(운행 길이 중앙 2.9시간, 72%가 2~4시간) → 정차는 '운행 시간당'으로 준다.
# 값: (비중, 운행 시간당 정차 범위, 1.0, 정차 중앙(분), 정차당 문 열림 평균, 1회 개방 중앙(분), 미사용 — 출발 시각대는 START_V22)
# 비중은 위밋 고객 대수(2,414대, 2025-09) 기준 추정(F 0-3), 정차·시각은 2026 1톤 냉탑 구인 공고 약 150건(D 0장)과 F 0-2.
ROUTES_V22 = {
    "T1 외식 식자재": (0.38, (2.0, 4.0), 1.0, 10.0, 1.5, 5.0, None),
    "T2 급식 납품": (0.18, (1.0, 2.0), 1.0, 20.0, 1.5, 7.0, None),
    "T3 프랜차이즈": (0.20, (2.0, 4.0), 1.0, 10.0, 2.0, 4.0, None),
    "T4 편의점": (0.05, (4.0, 6.0), 1.0, 3.0, 1.5, 1.5, None),
    "T5 새벽배송": (0.02, (8.0, 10.0), 1.0, 5.0, 1.0, 1.2, None),
    "T6 3PL 간선": (0.14, (0.2, 0.5), 1.0, 40.0, 1.0, 15.0, None),
    "T7 축산·육가공": (0.03, (2.0, 3.0), 1.0, 8.0, 1.5, 4.0, None),
}
START_V22 = {"T1 외식 식자재": [(0.34, (21, 24)), (0.33, (24, 27)), (0.33, (28, 30))],
             "T2 급식 납품": [(1.0, (3.5, 5.0))],
             "T3 프랜차이즈": [(0.55, (16, 24)), (0.20, (3, 5)), (0.25, (7, 12))],
             "T4 편의점": [(0.5, (5, 6)), (0.5, (15, 19))],
             "T5 새벽배송": [(1.0, (23, 25))],
             "T6 3PL 간선": [(0.7, (22, 27)), (0.3, (8, 16))],
             "T7 축산·육가공": [(0.5, (20, 26)), (0.5, (4, 8))]}
P2COMP_V22 = {"T1 외식 식자재": 0.45, "T2 급식 납품": 0.3, "T3 프랜차이즈": 0.6, "T4 편의점": 0.7, "T5 새벽배송": 0.3,
              "T6 3PL 간선": 0.1, "T7 축산·육가공": 0.1}              # 칸막이 2칸 비율(F 0-3, 추정)
CENTER_WAIT_V22 = {"T6 3PL 간선": (0.4, 60.0, 480.0)}               # 센터·도크 대기(확률, 최소, 최대 분; D: 1~8시간)
CHILLED_MIX_V22 = {"T1 외식 식자재": {"조리식품": .25, "엽채류": .30, "가금육": .20, "우유": .15, "진공 적색육": .10},
                   "T2 급식 납품": {"엽채류": .40, "가금육": .20, "진공 적색육": .10, "우유": .15, "조리식품": .15},
                   "T3 프랜차이즈": {"가금육": .45, "조리식품": .30, "우유": .25},
                   "T4 편의점": {"조리식품": .55, "우유": .35, "엽채류": .10},
                   "T5 새벽배송": {"엽채류": .30, "조리식품": .30, "우유": .20, "가금육": .20},
                   "T6 3PL 간선": {"우유": .35, "조리식품": .25, "진공 적색육": .20, "가금육": .20},
                   "T7 축산·육가공": {"진공 적색육": .60, "가금육": .40}}
# 하차 뒤 인계까지 지상 대기(분)와 포장 보호 배수(E 5.3, 추정): 급식 대면 검수 5~20, 직입고 1~5, 편의점 3~15, 새벽배송 문 앞(보냉 포장)
STAGE_V22 = {"T1 외식 식자재": ((1, 5), 1.0), "T2 급식 납품": ((5, 20), 1.0), "T3 프랜차이즈": ((1, 5), 1.0),
             "T4 편의점": ((3, 15), 1.0), "T5 새벽배송": ((60, 480), 4.0), "T6 3PL 간선": ((10, 30), 1.0),
             "T7 축산·육가공": ((1, 5), 1.0)}
PROBE_V22 = {"F": 0.60, "M": 0.15, "RT": 0.25}      # 센서 위치: 냉각기 근처(저온 편향)·중앙·문 쪽 위(규정형). 비율은 위밋 확인 필요(E 7장)
PROBE_GAIN = {"F": (0.3, 0.6), "M": (0.6, 0.9), "RT": (0.9, 1.2)}
PRECOOL_CAP_MIN = {"chilled": 30.0, "frozen": 50.0}   # 이 안에 범위로 들어오면 '식히는 중'(정상), 못 들어오면 '예냉 실패'(엔진 E4와 같은 기준)
# v2.4 분포 보정(위밋 기준: 온도 범위, 이탈 길이와 빈도 — 실데이터 학습 구간과 비교해 맞춘다, 보정 기록은 문서 11장).
# v2.3 real-rate: 냉장 이탈 기록 0.166(실 0.200), 30분 초과 0.101(0.122), 하한 쪽 0.503(0.409), 95% 지점 냉장 11.6(13.1)·냉동 5.9(7.2)
#  → 냉장 과냉 사건을 줄이고, 장비 문제(실데이터 '불안정 상시 이탈' 4.2%에 v2.3은 0.9%)·냉각 안 됨을 실제 수준으로 올린다.
# 외기 계절: 실데이터는 '최근 3개월'(2026-11-24 수령, 위밋 11/27 노션) ≈ 8~11월. 1년치 외기를 다 쓰면 겨울 외기에서 냉장 칸이 차가워져
#  하한 쪽 이탈이 늘었다(v2.4 첫 시도 0.514 대 실 0.409). 생성 외기를 그 달로 맞춘다(조사 K2 계절 불일치).
RATES_V24 = {
    "real-rate": dict(overcool_2c=0.05, overcool_1c=0.02, failure=0.05, degradation=0.10, no_cooling_scale=1.0, season_months=(8, 9, 10, 11),
                      chilled_miss_scale=3.0, setting_scale=1.0,
                      gap_rate_long=0.08, gap_off_p=0.8, frozen_door_scale=0.6),
    "enriched": dict(overcool_2c=0.12, overcool_1c=0.03, failure=0.10, degradation=0.18, no_cooling_scale=1.0, season_months=(8, 9, 10, 11),
                     chilled_miss_scale=3.0, setting_scale=1.0, gap_rate_long=0.08, gap_off_p=0.8, frozen_door_scale=0.6),
}
RATES_V24["context"] = dict(RATES_V24["real-rate"])
# ───────── v2.5: 조사·논문 인사이트 반영(2026-11-27, 조사노트 J 7절) ─────────
# 추가분은 모두 별도 난수 흐름([seed, i, 23] · [seed, i, 29])을 쓴다 → 같은 시드의 v2.4 사건은 그대로이고 아래 추가분만 더해진다.
#  1) 공회전 능력 저하(K1): 엔진 직결식(EV 제외)은 정차 공회전 때 냉동 능력이 낮다(Carrier '2,400 rpm에서 최적 능력',
#     TK '공회전 상향' 옵션, 신윤찬 외 2014 회전수 실험). 배수 0.5~0.75(추정, 조사 K 1장). 정상 운영 사건 idle_stop
#     (문 닫은 뒤 회복이 느리다 → 느린 회복을 고장·성능 저하로 오인하는지 시험).
#  2) 빈 상자(피박스) 회수 개방(조사 D·F): 프랜차이즈·편의점·우유 노선 공고에 '피박스 회수'가 반복 → 하역 뒤 같은 정차에서 한 번 더 연다.
#     정차당 확률은 노선별 추정, 1회 길이 중앙 1분(추정).
#  3) 간선 법정 휴게(K4): 화물자동차 운수사업법 시행규칙 21조 — 2시간 연속 운전 뒤 15분 이상 휴게. T6 간선에 누적 주행 2시간마다
#     15~30분 휴게 정차(문 닫힘). 냉동기 끔 확률은 운행별 0.3~0.6(추정): 끄면 '정차 중 냉동기 정지'(대응 필요), 켜 두면 공회전(1).
#  4) 센서 치우침(H13 케이블 저항 오프셋·K7 기록계 ±1℃·Ni 2009 고장 유형): 느린 드리프트(시간당 0.3~1.5℃, 최대 4℃) 60% /
#     계단형 오프셋(1~3℃) 40%. 실제 온도(정답 T_clean)는 그대로이고 기록값만 치우친다.
#     채널 운행 비율은 실데이터로 잴 수 없다(차량 ID 없음, K7) → 가정값(real-rate 2%, enriched 6%).
#  5) 국산 과채·근채(H42 박종우 외 2016): 무·방울토마토 −0.3, 오이·대파 −0.5, 고추 −0.7℃ → 동결점 −0.5℃ 품목을 화물 층에 추가
#     (식자재·급식·새벽배송의 엽채류 몫 일부를 옮김, 비중 추정).
RATES_V25 = {
    "real-rate": dict(idle_cap=(0.5, 0.75), drift_p=0.02, rest_off_p=(0.3, 0.6), tamper_off_p=0.005, restart_fail_share=0.5),
    "enriched": dict(idle_cap=(0.5, 0.75), drift_p=0.06, rest_off_p=(0.3, 0.6), tamper_off_p=0.02, restart_fail_share=0.5),
}
RATES_V25["context"] = dict(RATES_V25["real-rate"])
# ───────── v2.6: 대표 배경(사실감 보정, 2026-11-28, 문서 16장) ─────────
# 2차 점검에서 사실감 판별 AUC를 생성에 안 쓴 실데이터(검증 구간)와 비교하니 v2.5가 0.628이었다. 차이의 대부분이 배경 선택에서 왔다
#  (상시 이탈·전처리 표시·짧은 채널을 빼서 배경의 이탈 비율 4.3% 대 실 10%, 배경 그대로 0.583). 그래서 real-rate는
#  ① 학습 구간 실운행을 채널 종류와 상관없이 배경으로 쓰고(bg_all), ② 설정 문제는 물리로 넣지 않으며(배경의 실제 상시 이탈이 그 몫,
#  원인은 실데이터 분류 규칙에 따른 추정 라벨), ③ 장비 사건·주입 문·제상을 줄인다(배경에 실제 것이 이미 있음).
#  보정은 검증 구간에 맞췄다(검증 대 판별 AUC 0.535, 냉장·냉동 지표 14개 중 13개가 실데이터 세 구간 범위 안). 보고는 평가 구간.
#  enriched(원인 시험용)는 v2.5 방식 그대로(설정 문제 물리 주입, 고른 배경).
RATES_V26 = {
    "real-rate": dict(bg_all=True, setting_scale=0.0, failure=0.02, degradation=0.04, chilled_miss_scale=7.0, stop_frac=0.08, defrost_frac=0.08),
    "context": dict(bg_all=True, setting_scale=0.0, failure=0.02, degradation=0.04, chilled_miss_scale=7.0),   # 정차·제상은 전부 물리(상황 정보와 일치)
    "enriched": {},
}
# ───────── v2.7: 이상한 가정 수정·잴 수 없는 항목 정리(2026-11-28, 문서 17장) ─────────
#  ① 물리 값을 배경 차량의 실제 냉각 사이클에서 잰다(real_cycles): 톱니의 켜짐 비율(= 부하/능력)과 꺼짐 때 상승 속도(= 부하/(공기+내벽) 열용량).
#     v2.6까지는 공학 추정값(UA 9~12 W/K, 냉장 2~3 kW)이라 부하/능력이 냉장 0.06(실 0.49)·냉동 0.33(실 0.50)이었다 →
#     부분 고장·성능 저하·공회전이 문을 닫으면 신호가 없었고, 냉동 정지 상승이 실데이터의 1/3~1/5였다.
#  ② 센서 위치 이득은 빠른 성분(문 열림 등 15분보다 짧은 변화)에만 곱한다. 오래 가는 사건은 칸 전체가 데워지므로 이득 1.
#  ③ 이중 반영 제거(대표 배경에는 실제 공백·휴게가 있다): real-rate 공백 주입 0, 휴게에도 stop_frac.
#     예냉 부족 주입은 남긴다(점검에서 이중 반영 의심이었으나 검증 구간 비교에서 빼면 지표 14개 중 9개, 남기면 11개가 실데이터 범위 안.
#     첫 기록 상한 밖 냉장: 실 0.228, 남김 0.257, 뺌 0.215 — 이중 반영은 작다). 보정 기록: data/v2.7/보정기록_검증구간.txt
#  ④ 잴 수 없는 항목은 real-rate에서 뺀다(enriched에만, 가정 표시): 탐침 고장(근거 없음), 똑딱이(발생률 모름,
#     기록은 원리상 정상처럼 보임), 1칸 과냉 토출(제어가 상쇄해 신호 없음).
#  ⑦ 센서 교정 치우침은 real-rate·context에서 뺀다: 배경은 실제 센서 기록이라 실제 교정 치우침이 이미 들어 있다(이중 반영).
#     enriched에만 견고성 시험용으로 4%(NIST IR 8457 2년 불합격 약 4%)
#  ⑥ 장비 근거 조사(2026-11-28, 가정목록): 고장은 업체 목표 고장 간격 1,200~1,800시간 → 3시간 운행당 0.17~0.25%
#     (real-rate 설정 0.004 = 배경 이탈 뒤 자리가 있을 때만 들어가 실제 약 0.2%; 0.008은 실제 0.4%였다). 성능 저하는 냉매 누설이 몇 달에 걸쳐 쌓이는 상태라
#     '저하된 채 출발, 운행 내내 일정'(능력 70% 0.93~0.99, 30% 0.6~0.9)으로. 재시동 실패는 전용 엔진이 있는 트레일러 유닛 이야기라 1톤 직결식에는 끈다.
#     공회전 배수는 Carrier 소형 직결식 성능표(압축기 1000/2400 rpm: 냉장 0.60~0.76, 냉동 0.65~0.68) → 0.55~0.75
#  ⑤ context(정차·문·제상 전부 물리)는 대표 배경 위라 실제 문·제상과 이중 반영이 남는다(냉장 이탈 기록 비율이 실데이터보다 높음).
#     고른 배경으로 되돌려 봤으나(검증 대 판별 AUC 0.71) 고른 배경에도 실제 문 열림이 있어 이중 반영은 같고 사실감만 나빠져 대표 배경을 유지한다.
RATES_V27 = {
    "real-rate": dict(gap_rate=0.0, gap_rate_long=0.0, drift_p=0.0, probe_fault_p=0.0, tamper_off_p=0.0, overcool_1c=0.0,
                      failure=0.004, restart_fail_share=0.0, idle_cap=(0.55, 0.75)),
    "context": dict(gap_rate=0.0, gap_rate_long=0.0, drift_p=0.0, probe_fault_p=0.0, tamper_off_p=0.0, overcool_1c=0.0,
                    failure=0.004, restart_fail_share=0.0, idle_cap=(0.55, 0.75)),
    # enriched는 원인 시험 표본을 위해 현실보다 크게 늘린 값이다(고장 실제 생성 약 9% = 현실 추정 0.17~0.25%의 수십 배).
    #  빈도에 흔들리는 지표(정밀도·하루 알림 수)는 enriched에서 그대로 내지 않고 현실 빈도 범위로 환산한다(가정목록 3장)
    "enriched": dict(overcool_1c=0.0, failure=0.16, degradation=0.18, drift_p=0.04, probe_fault_p=0.02, linker_buffer_min=(30.0, 240.0),
                     restart_fail_share=0.0, idle_cap=(0.55, 0.75)),     # 실제 생성 비율은 문서 17.10
}
REF_AMB_V27 = 18.0               # v2.7 단열 계산 기준 외기(Open-Meteo 8~11월 운행 평균 17℃ + 일사 약 1℃)
DEFROST_AIR_FRAC = 0.35          # v2.7 제상 열 중 공기로 가는 몫 × 냉동 능력(국산 소형은 핫가스 제상, 열 대부분은 성에·코일에 쓰임. 가정)
BOX_RETURN_V25 = {"T1 외식 식자재": 0.2, "T3 프랜차이즈": 0.7, "T4 편의점": 0.7, "T7 축산·육가공": 0.3}   # 배송지 정차당 회수 개방 확률(추정)
REST_V25 = {"T6 3PL 간선": (120.0, (15.0, 30.0))}        # (휴게 전 누적 주행 분, 휴게 길이 범위 분)
MIXED_FROZEN_V25 = {"T2 급식 납품": 0.5, "T1 외식 식자재": 0.25, "T5 새벽배송": 0.2}   # 1칸 냉장 차량에 냉동식품 혼적 확률(추정, H48)
CHILLED_MIX_V25 = {k: dict(v) for k, v in CHILLED_MIX_V22.items()}
for _r, _w in (("T1 외식 식자재", .10), ("T2 급식 납품", .15), ("T5 새벽배송", .10)):
    CHILLED_MIX_V25[_r]["엽채류"] = round(CHILLED_MIX_V25[_r]["엽채류"] - _w, 2)
    CHILLED_MIX_V25[_r]["국산 과채·근채"] = _w
# 예냉 부족(실데이터, 경과 0부터 기록 있는 채널): 상한 밖 출발 냉장 16%·냉동 47%, 초과폭 중앙 2.9·5.1℃
PRECOOL = {"chilled": (0.16, 2.9), "frozen": (0.47, 5.1)}


# ───────────────────────── 배경 ─────────────────────────
def backgrounds(L, runs, train_frac=0.6, min_valid=60, policy=POLICY, bg_all=False, split="train"):
    """배경 후보 운행: 엔진 학습 구간(운행번호 순 앞 60%)에서만.
    v1: 쓰는 채널이 모두 '이탈 없음'·전처리 표시 없음·라벨 일치·안정 제어·유효 기록 min_valid개 이상.
        → 실데이터 전체와 판별 AUC 0.83(흔들림이 실데이터의 절반, 냉동 배경 131개뿐)이라 v2에서 넓혔다.
    v2: 쓰는 채널이 모두 '이탈 없음' 또는 '가끔 이탈'(상시 이탈 아님)·전처리 표시 없음·라벨 일치·유효 기록 min_valid개 이상.
        상시 이탈(설정 문제·장비 문제)은 사건으로 주입하므로 배경에서 뺀다."""
    trips = np.sort(L.vid.unique())
    train = set(trips[: int(len(trips) * train_frac)])
    if split != "train":
        # v2.7 시험용 세트: 모델 학습에 쓰지 않은 실운행을 배경으로(검증 = 운행번호 순 60~80%, 평가 = 80~100%).
        #  학습용 가상데이터(배경 = 학습 구간)로 학습하고 같은 배경의 가상데이터로 채점하면 배경이 양쪽에 들어가 성능이 부풀려진다
        n_ = len(trips)
        train = set(trips[int(n_ * 0.6): int(n_ * 0.8)]) if split == "val" else set(trips[int(n_ * 0.8):])
    cls_ok = (runs.cls == "clean") & runs.stable.astype(bool) if policy == "v1" else runs.cls.isin(["clean", "episodic"])
    if policy in ("v2.4", "v2.5", "v2.6", "v2.7"):
        # v2.4: '불안정' 상시 이탈 채널(실데이터 채널의 약 4%, 위로 짧게 자주 튐)도 배경으로 허용한다. 빼면 배경의 냉장 이탈이
        # 하한 쪽으로 쏠려(0.49 대 실데이터 0.41) 위밋 기준(이탈 방향·빈도)이 어긋났다. 그 이탈은 원인 모름(bg_episode)으로 두고 채점하지 않는다.
        cls_ok = cls_ok | ((runs.cls == "chronic") & (runs.chronic_type == "unstable"))
    lab_ok = ~runs.label_mismatch.astype(bool)
    if policy in ("v2.4", "v2.5", "v2.6", "v2.7"):
        lab_ok = pd.Series(True, index=runs.index)     # v2.4: 라벨-범위 불일치 칸(실데이터 1.95%)도 허용 — 위밋 통계표(라벨 기준)의 '냉동 정상 최대 10℃' 같은 모양이 여기서 나온다
    ok = cls_ok & (runs.prep_run == "") & (runs.n_valid >= min_valid) & lab_ok
    if bg_all:
        # 2026-11-28 사실감 보정: 배경 선택 자체가 치우침을 만들었다(상시 이탈·전처리 표시·짧은 채널을 빼서 이탈 비율 4.3% 대 실 10%,
        #  생성에 안 쓴 실데이터와 판별 AUC 0.58). bg_all은 학습 구간 실운행을 채널 종류와 상관없이 배경으로 쓴다(데이터 없음만 뺌, 유효 기록 30개 이상).
        #  상시 이탈 채널의 원인은 실데이터 분류 규칙(coldeye channel_runs)에 따른 추정 라벨로 남긴다(정답 아님)
        ok = (runs.cls != "no_data") & (runs.n_valid >= 30)
    good = runs.assign(ok=ok).groupby("vid").ok.all()
    return sorted(v for v, g in good.items() if g and v in train)


def clean_bg_doors(bg, rng):
    """(v2.7 context) 배경 실운행에 원래 있던 문 열림·제상 흔적(짧은 급상승 → 빠른 회복)을 지운다.
    context 모드는 정차·문·제상을 전부 물리로 넣어 상황 정보와 온도를 맞추는데, 배경에도 실제 문 열림이 (시각 정보 없이) 있어
    이중 반영이 됐다(냉장 이탈 기록 0.257 대 실 0.190~0.218). 문 열림 탐지기(이도겸/door/detect.py, 판정 가능한 문 열림의 약 15~20%,
    상승이 큰 것 위주)로 찾은 '짧은 열 유입' 구간을 앞뒤 값 사이 직선 + 0.1℃ 눈금 잡음으로 메운다. 작은 문 열림(상승 1℃ 미만)은 남는다.
    반환: (지운 배경, 지운 구간 수).
    시험 결과(2026-11-28): 탐지기가 냉동 칸의 평범한 온오프 톱니까지 잡아 지워 실데이터와 판별 AUC 0.89(냉동 시간당 이탈 구간 2.3 → 1.0)
    → 쓰지 않는다(기본 꺼짐). 대신 상황 정보 값어치를 상한(context: 정차 전부 물리)·하한(real-rate: 일부만 물리, 나머지는 표시만)으로 잰다(문서 17.7)."""
    from 이도겸.door.detect import detect
    bg = bg.copy(); n_rm = 0
    for ch in sorted(bg.ch.unique()):
        m = (bg.ch == ch).to_numpy()
        g = bg[m]
        t = g.t_min.to_numpy(float); T = g["T"].to_numpy(float).copy()
        for e in detect(t, T, g.kind.iat[0]):
            if e["cls"] != "짧은 열 유입":
                continue
            a, b = e["onset"] - 1.0, e["end"] + 2.0
            w = (t > a) & (t < b)
            ia, ib = np.flatnonzero(t <= a), np.flatnonzero(t >= b)
            if not w.any() or not len(ia) or not len(ib):
                continue
            ya, yb = T[ia[-1]], T[ib[0]]
            if not (np.isfinite(ya) and np.isfinite(yb)):
                continue
            fill = np.interp(t[w], [t[ia[-1]], t[ib[0]]], [ya, yb]) + rng.normal(0, 0.05, int(w.sum()))
            T[w] = np.where(np.isfinite(T[w]), np.round(fill, 1), np.nan)
            n_rm += 1
        bg.loc[m, "T"] = T
    lo, up = bg.lower.to_numpy(float), bg.upper.to_numpy(float); Tv = bg["T"].to_numpy(float)
    bg["out"] = np.isfinite(Tv) & ((Tv > up) | (Tv < lo))
    return bg, n_rm


def bg_episodes(g, pad=10.0):
    """배경 채널(실제 기록)에 원래 있던 이탈 구간 [(시작, 끝)]. 원인을 모르므로 정답표에 'bg_episode'로 남기고,
    앞뒤 pad분 안에는 사건을 주입하지 않는다(원인이 섞이지 않게)."""
    t = g.t_min.values; o = g.out.values.astype(bool) if "out" in g else np.zeros(len(g), bool)
    eps, s = [], None
    for k in range(len(t)):
        if o[k] and s is None:
            s = t[k]
        if s is not None and (not o[k] or k == len(t) - 1):
            eps.append((float(s), float(t[k] if o[k] else t[k - 1]) + 1.0)); s = None
    return eps


def _hits(s, e, mask, pad=10.0):
    return any(s < me + pad and e > ms - pad for ms, me in mask)


def decompose(T, win=15):
    """배경 = 느린 기준선(이동 중앙값) + 사이클 성분. 냉동기가 꺼지면 사이클 성분이 사라진다."""
    s = pd.Series(T)
    base = s.rolling(win, center=True, min_periods=1).median().interpolate(limit_direction="both").to_numpy()
    return base, (s - base).to_numpy()


# ───────────────────────── 일정 ─────────────────────────
def _stops(rng, route, dur_min, table=None):
    table = table or ROUTES
    share, drops, day_h, stop_med, door_lam, door_med, _ = table[route]
    n = int(round(rng.uniform(*drops) * (dur_min / 60.0) / day_h * rng.uniform(0.85, 1.15)))
    n = max(0, min(n, int(dur_min // 8)))
    out = []
    if n:
        starts = np.sort(rng.uniform(10, max(dur_min - 8, 11), n))
        for k, s in enumerate(starts):
            nxt = starts[k + 1] if k + 1 < n else dur_min
            d = min(rng.lognormal(np.log(stop_med), 0.5), max(nxt - s - 2, 1.0))
            out.append([s, s + d, "drop"])
    cw = CENTER_WAIT_V22.get(route) if table is ROUTES_V22 else ((0.15, 60.0, 240.0) if route == "3PL 간선·지선" else None)
    if cw and rng.random() < cw[0] and dur_min > 120:     # 센터 하차 대기(v1·v2: 3PL 15%·1~4시간, v2.2: T6 40%·1~8시간)
        s = rng.uniform(dur_min * 0.3, dur_min * 0.7); d = min(rng.uniform(cw[1], cw[2]), dur_min - s - 5)
        out = [x for x in out if x[1] < s or x[0] > s + d] + [[s, s + d, "center_wait"]]
    return sorted(out)


def _doors(rng, route, stops, table=None):
    _, _, _, _, lam, med, _ = (table or ROUTES)[route]
    out = []
    for s, e, kind in stops:
        if kind == "center_wait":
            continue
        k = 1 + rng.poisson(max(lam - 1, 0.1))
        t = s + rng.uniform(0.5, 2.0)
        for _ in range(k):
            d = min(rng.lognormal(np.log(med), 0.73), e - t)
            if d < 0.2:
                break
            out.append((t, t + d, 1.0 if rng.random() < 0.6 else 0.5))     # 후문 1.0 / 측문 0.5
            t += d + rng.uniform(0.5, 3.0)
            if t >= e:
                break
    return out


# ───────────────────────── 한 운행 ─────────────────────────
def make_trip(i, bg, rng, W, sites, rates, agg="first", donors=None, policy=POLICY):
    """배경 운행 bg(1개 운행의 long 행)에 사건을 주입한다. 반환: (long 행, 사건 목록, 운행 정보)."""
    chs = sorted(bg.ch.unique())
    kinds = {ch: bg.loc[bg.ch == ch, "kind"].iat[0] for ch in chs}
    v2 = policy != "v1"
    n_bg_doors_removed = None
    if policy == "v2.7" and rates.get("bg_clean_doors"):
        bg, n_bg_doors_removed = clean_bg_doors(bg, np.random.default_rng([rates.get("_seed", 0), i, 53]))
    masks = {ch: (bg_episodes(bg[bg.ch == ch]) if v2 else []) for ch in chs}       # 배경에 원래 있던 이탈(원인 모름)
    mask_all = [w for ch in chs for w in masks[ch]]
    dur_min = float(max(bg.dur_min.iat[0], bg.t_min.max() + 1))
    v22 = policy in ("v2.2", "v2.3", "v2.4", "v2.5", "v2.6", "v2.7")
    v23 = policy in ("v2.3", "v2.4", "v2.5", "v2.6", "v2.7")
    v24 = policy in ("v2.4", "v2.5", "v2.6", "v2.7")
    v25 = policy in ("v2.5", "v2.6", "v2.7")
    v26 = policy in ("v2.6", "v2.7")
    v27 = policy == "v2.7"
    two_comp0 = len(set(kinds.values())) == 2
    if v22:
        # 칸 구성은 실제 배경 그대로이므로, 유형은 '이 칸 구성일 때의 유형 확률'로 뽑는다: P(유형|칸) ∝ 비중 × P(칸|유형)
        TAB = ROUTES_V22
        pw = np.array([v[0] * (P2COMP_V22[k] if two_comp0 else 1 - P2COMP_V22[k]) for k, v in TAB.items()])
        if v27:   # 점검(v2.7): 2시간 미만 운행이 간선이면 휴게·센터 대기가 생길 수 없다(배경 운행 길이와 유형이 따로 뽑혔다)
            pw = pw * np.array([0.05 if (k == "T6 3PL 간선" and dur_min < 120) else 1.0 for k in TAB])
        route = rng.choice(list(TAB), p=pw / pw.sum())
    else:
        TAB = ROUTES
        route = rng.choice(list(ROUTES), p=[v[0] for v in ROUTES.values()])
    site = rng.choice(sites)
    wsite = W[W.site == site]
    days = wsite.time.dt.normalize().unique()
    day = pd.Timestamp(rng.choice(days[:-2] if v22 else days[:-1]))      # v2.2: 자정 넘는 출발(최대 30시) 대비
    if v22:
        mixs = START_V22[route]
        h0, h1 = mixs[rng.choice(len(mixs), p=[m[0] for m in mixs])][1]
    else:
        h0, h1 = ROUTES[route][6]
    start = day + pd.Timedelta(hours=float(rng.uniform(h0, h1)))
    n = int(dur_min * 60 / DT) + 1
    t_s = np.arange(n) * DT
    T_amb, RH, solar = (np.interp(t_s, (wsite.time - start).dt.total_seconds().values, wsite[c].values) for c in ("T", "RH", "solar"))

    two_comp = len(set(kinds.values())) == 2
    comps = sorted(set(kinds.values())) if two_comp else [kinds[chs[0]]]
    drive = "EV" if rng.random() < 0.03 else ("standby" if rng.random() < 0.08 else "engine")
    off_habit = drive != "EV" and rng.random() < rates["off_habit"]
    p_off = rng.uniform(0.3, 0.7) if off_habit else 0.0
    stops = _stops(rng, route, dur_min, TAB)
    stops_sched = [x[:] for x in stops]                       # v2.2 화물 층용: 주입으로 솎기 전 전체 일정
    stops_masked = []
    if v2:
        # 배경 이탈 앞뒤 10분과 겹치는 정차는 주입하지 않는다. 배경 운행에는 이미 실제 정차·문 개방이 (라벨 없이) 들어 있으므로
        # 주입 정차는 stop_frac만큼만 남긴다(보정 손잡이: 이탈 기록 비율·이탈 구간 수를 실데이터에 맞춤).
        keep_, stops_masked = [], []                       # (난수 쓰는 순서는 v2~v2.3과 같다)
        stops_listed = []                                  # v2.7: 물리에 안 넣은 예정 정차(상황 정보에는 정차로만 표시, 온도 반응 없음 → 하한 시험)
        for x in stops:
            if x[2] == "center_wait":
                (stops_masked if _hits(x[0], x[1], mask_all) else keep_).append(x)
            elif _hits(x[0], x[1], mask_all):
                stops_masked.append(x)                     # 배경 이탈과 겹쳐 물리 계산에서 뺀 정차(상황 정보에는 정차로 남긴다)
            elif rng.random() < rates.get("stop_frac", 1.0):
                keep_.append(x)
            else:
                stops_listed.append(x)
        stops = keep_
    doors = _doors(rng, route, stops, TAB)
    ev = []                                                    # (ch 또는 comp, type, on, end, params)

    def tidx(m):
        return int(np.clip(m * 60 / DT, 0, n - 1))

    unit_on = np.ones(n)                                       # 차량 냉동기 전체(한 대)
    uoff_stop = np.zeros(n, bool); uoff_door = np.zeros(n, bool)  # 상황 정보용: 냉동기가 꺼진 이유(정차 중 / 하역 중)
    for s, e, kind in stops:
        if rng.random() < (p_off if kind == "drop" else (0.6 if off_habit else 0.2)):
            unit_on[tidx(s):tidx(e)] = 0
            uoff_stop[tidx(s):tidx(e)] = True
            ev.append(("all", "unit_off_stop", s, e, dict(stop=kind, minutes=round(e - s, 1))))
    # v2.2: 문 열기 전에 냉동기를 끄는 것은 제조사 권장 절차(TK V-Series, GCCA; 국내 하역 관찰 — 조사 A·D·E) → 정상 운영(문 개방의 일부).
    #       기사마다 그렇게 하는 비율이 다르다. 문을 닫은 채 정차 내내 끄는 습관(off_habit)만 '정차 중 냉동기 정지'(대응 필요)로 남긴다.
    p_unload_off = float(rng.uniform(0.3, 0.9)) if (v22 and drive != "EV") else 0.0
    for s, e, deg in doors:
        target = "all" if not two_comp else rng.choice(["chilled", "frozen", "all"], p=[0.5, 0.3, 0.2])
        uoff = bool(v22 and rng.random() < p_unload_off)
        if uoff:
            unit_on[tidx(s):tidx(e)] = 0
            uoff_door[tidx(s):tidx(e)] = True
        ev.append((target, "door_open", s, e, dict(degree=deg, minutes=round(e - s, 1), **({"unit_off": True} if uoff else {}))))
    tamper_off = None                                          # v2.5 '똑딱이'(냉동기 끔 + 기록 정상)
    if v25:
        # 2차 조사: 식약처 적발 2020(점검 11곳 중 3곳·8대, 우유 실제 10~13.2℃, 아이스크림 −17~−2℃)·2024(냉동 실제 −5.4℃ → 기록 −20.9℃,
        #  냉장 12.8~17.8℃ → 4.7~9.7℃, 조작 장치 약 4,900대 유통). 연료 절감(시간당 1.7~1.8 L). 냉동기를 끄고 기록계에는 정상처럼 보이는 값을 남긴다.
        #  발생률은 적발 통계로 알 수 없다(가정: real-rate 운행당 0.5%, enriched 2%). 전기차는 제외
        r10 = np.random.default_rng([rates.get("_seed", 0), i, 43])
        if drive != "EV" and dur_min > 90 and r10.random() < rates.get("tamper_off_p", 0.0):
            s_t = float(r10.uniform(0.05, 0.5) * dur_min)       # 배경 이탈과 겹쳐도 넣는다(현실에서도 겹칠 수 있다. 겹치면 채점에서만 빠짐)
            tamper_off = (s_t, dur_min)
            unit_on[tidx(s_t):] = 0
    idle = np.ones(n)                                          # v2.5 공회전 능력 배수(1 = 주행 중과 같음)
    if v25:
        r5 = np.random.default_rng([rates.get("_seed", 0), i, 23])
        # (2) 빈 상자 회수: 하역 문 개방이 끝난 뒤 같은 정차에서 한 번 더 연다(정상 운영)
        p_box = BOX_RETURN_V25.get(route, 0.0)
        for s, e, kind in stops:
            if kind != "drop" or r5.random() >= p_box:
                continue
            last = max([b for a, b, _d in doors if s <= a < e], default=s)
            t0 = last + r5.uniform(0.3, 1.5)
            d = min(r5.lognormal(np.log(1.0), 0.5), e - t0 - 0.1)
            if d < 0.3:
                continue
            doors.append((t0, t0 + d, 1.0))
            target = "all" if not two_comp else r5.choice(["chilled", "frozen", "all"], p=[0.5, 0.3, 0.2])
            uoff = bool(r5.random() < p_unload_off)
            if uoff:
                unit_on[tidx(t0):tidx(t0 + d)] = 0
                uoff_door[tidx(t0):tidx(t0 + d)] = True
            ev.append((target, "door_open", t0, t0 + d, dict(degree=1.0, minutes=round(d, 1), box_return=True,
                                                             **({"unit_off": True} if uoff else {}))))
        doors.sort()
        # (3) 간선 법정 휴게: 누적 주행 2시간마다 15~30분(문 닫힘). 15분 이상 정차(하역·센터 대기)가 있으면 누적을 0으로
        if route in REST_V25:
            lim, (r_lo, r_hi) = REST_V25[route]
            p_roff = float(r5.uniform(*rates.get("rest_off_p", (0.3, 0.6)))) if drive != "EV" else 0.0
            busy = sorted((a, b) for a, b, _k in stops)
            m_, acc, rests = 0.0, 0.0, []
            while m_ < dur_min - 20:
                nb = next(((a, b) for a, b in busy if b > m_), None)
                if nb and nb[0] <= m_:
                    if nb[1] - nb[0] >= 15:
                        acc = 0.0
                    m_ = nb[1]
                    continue
                run_to = min(nb[0] if nb else dur_min, m_ + (lim - acc))
                acc += run_to - m_
                m_ = run_to
                if acc >= lim - 1e-6:
                    d = float(r5.uniform(r_lo, r_hi))
                    if m_ + d >= dur_min - 10:
                        break                                    # 운행 끝 경계: 곧 도착하므로 휴게 없이 끝난다(허용)
                    # 독립 점검(10): 겹치면 건너뛰고 누적을 0으로 되돌려 2시간 넘게 쉬지 않는 간선 운행이 남았다 → 겹친 구간 뒤로 미룬다
                    clash = [b for a, b in busy if a < m_ + d and b > m_] + [e_ + 10.0 for s_, e_ in mask_all if s_ - 10.0 < m_ + d and e_ + 10.0 > m_]
                    if clash:
                        m_ = max(clash)
                        continue
                    rests.append([m_, m_ + d, "rest"])
                    m_ += d
                    acc = 0.0
            if v27:   # 점검(v2.7): 일반 정차는 stop_frac만 남기는데 휴게는 전부 들어가 간선에 사건이 몰렸다
                keep_r = [r5.random() < rates.get("stop_frac", 1.0) for _x in rests]
                stops_listed += [x for x, k_ in zip(rests, keep_r) if not k_]      # 뺀 휴게도 GPS에는 정차로 보인다
                rests = [x for x, k_ in zip(rests, keep_r) if k_]
            for s, e, _k in rests:
                if r5.random() < p_roff:
                    unit_on[tidx(s):tidx(e)] = 0
                    uoff_stop[tidx(s):tidx(e)] = True
                    ev.append(("all", "unit_off_stop", s, e, dict(stop="rest", minutes=round(e - s, 1))))
            stops = sorted(stops + rests)
        # (1) 공회전 능력 저하: 냉동기가 켜져 있는 정차(배송지·센터 대기·휴게) 동안
        if drive != "EV":
            m_idle = float(r5.uniform(*rates.get("idle_cap", (0.5, 0.75))))
            for s, e, kind in stops:
                k0, k1 = tidx(s), tidx(e)
                on_ = unit_on[k0:k1] > 0.5
                if on_.sum() * DT / 60 >= 2.0:
                    seg = idle[k0:k1]
                    seg[on_] = m_idle                            # 능력 저하는 정차 전체(문 열린 동안 포함)
                    # 독립 점검(4): 정차 전체를 사건으로 잡으면 같은 정차의 문 개방과 84%가 겹쳐 '공회전 결과'가 사실상 문 개방 결과였다.
                    #  사건(정답) 구간은 마지막 문 닫힘 뒤 ~ 정차 끝으로 줄인다(문 없이 공회전만 있는 구간). 2분 미만이면 사건으로 두지 않는다
                    s_i = max([b for a, b, _d in doors if s <= a < e] + [s])
                    if e - s_i >= 2.0:
                        ev.append(("all", "idle_stop", s_i, e, dict(stop=kind, capacity=round(m_idle, 2), minutes=round(e - s_i, 1))))
    # v2.3 공백 계획(물리 계산 전에 정한다: 긴 공백은 기사 휴게·시동 끔과 겹쳐 냉동기도 꺼질 수 있다 — 조사 K4·K5).
    #  실데이터 학습 구간: 2분 넘는 공백 운행당 0.54건, 60분 넘는 공백 뒤 온도 중앙 +1.05℃(40%가 +2℃ 이상), 공백은 하역·휴게와 겹침.
    #  배경 운행에 실제 공백이 이미 있으므로 주입은 gap_rate만큼만(기본 0.25/운행) 하고, 길이는 실데이터 공백 분포에서 뽑는다.
    #  종류: 유실(앱 꺼짐 → 기록 없음) / 백필(메모리 링커 → 기록은 있지만 재연결 때 한꺼번에 도착). 비율은 위밋 확인 필요(기본 50%).
    gaps_plan = []
    if v23:
        pool = rates.get("gap_pool")
        # 짧은 공백(15분 미만)과 긴 공백(15분 이상)을 따로 넣는다. 깨끗한 배경 운행에는 긴 공백이 적어서(가상 0.003/운행 대 실제 0.012)
        # 긴 공백은 실데이터 발생률(15분 이상 약 0.04/운행)만큼 따로 넣는다.
        short = pool[pool < 15] if pool is not None and len(pool) else np.array([2.4])
        long_ = pool[pool >= 15] if pool is not None and len(pool) else np.array([60.0])
        draws = [float(rng.choice(short)) for _ in range(rng.poisson(rates.get("gap_rate", 0.2)))]
        draws += [float(rng.choice(long_)) for _ in range(rng.poisson(rates.get("gap_rate_long", 0.04)))]
        # v2.5 법정 휴게 정차는 공백 위치 후보에서 뺀다: 정차가 없던 간선 운행에 휴게가 생기면 공용 난수를 한 번 더 써서
        #  뒤 운행 전체의 난수 순서가 어긋났다(v2.4와 같은 시드 비교가 깨짐). 휴게 중 냉동기 끔·공회전은 위에서 따로 넣었다.
        stops_g = [x for x in stops if x[2] != "rest"]
        for d in draws:
            d = min(d, max(dur_min - 10, 1.0))
            if stops_g and rng.random() < 0.6:
                s0, e0, _k = stops_g[rng.integers(len(stops_g))]; s_ = rng.uniform(s0, max(e0, s0 + 0.1))
            else:
                s_ = rng.uniform(5, max(dur_min - d - 2, 6))
            if _hits(s_, s_ + d, mask_all) and not v24:     # v2.4: 공백은 배경 이탈과 겹쳐도 넣는다(기록이 없거나 늦게 오는 구간은 채점하지 않음).
                continue                                     #  v2.3은 겹치면 건너뛰어 긴 공백이 실제의 절반이었다(0.006 대 0.012/운행)
            off = bool(d >= 20 and drive != "EV" and rng.random() < rates.get("gap_off_p", 0.6))
            if off:
                unit_on[tidx(s_):tidx(s_ + d)] = 0
                uoff_stop[tidx(s_):tidx(s_ + d)] = True
            kind_g = "gap_backfill" if rng.random() < rates.get("backfill_share", 0.5) else "data_gap"
            gaps_plan.append((s_, s_ + d, kind_g, off))
            if v25 and off:
                # 점검(2차): 공백 중 냉동기를 꺼서 물리에는 상승이 있는데 정답표에 원인이 없었다 → '정차 중 냉동기 정지'(공백 중) 사건
                ev.append(("all", "unit_off_stop", s_, s_ + d, dict(stop="gap", minutes=round(d, 1))))
    cap = np.ones(n)
    # v2: 고장·성능 저하는 운행 끝까지 이어지므로, 시작을 배경 이탈(원인 모름)이 끝난 뒤로 잡는다(겹치면 원인을 가를 수 없어 채점 불가)
    last = max([e for _, e in mask_all], default=-1e9) + 10.0
    if rng.random() < rates["failure"]:
        lo_f = max(0.2 * dur_min, last)
        on = rng.uniform(lo_f, 0.8 * dur_min) if (v2 and lo_f < 0.8 * dur_min) else rng.uniform(0.2, 0.8) * dur_min
        full = rng.random() < 0.5
        part = rng.uniform(0.2, 0.5) if not full else 0.0
        restart = False
        if v25:
            # 2차 조사: Thermo King 측 "가장 흔한 고장은 냉동기가 다시 켜지지 않는 것, 주원인은 배터리 충전 부족"(FleetOwner 2021, 업체 주장).
            #  냉동기를 끈 정차(정차 중 정지·휴게 끔)가 배경 이탈 뒤에 있으면 절반(가정)은 그 정차가 끝날 때 재시동 실패(완전 고장)로 옮긴다
            r9 = np.random.default_rng([rates.get("_seed", 0), i, 41])
            offs_ = [e for _t, typ_, s, e, _p in ev if typ_ == "unit_off_stop" and e >= lo_f and e < 0.9 * dur_min]
            if offs_ and r9.random() < rates.get("restart_fail_share", 0.5):
                on = float(offs_[int(r9.integers(len(offs_)))]); full, restart = True, True
        no_room = v25 and not (lo_f < 0.8 * dur_min)       # 점검(2차): 자리가 없으면 아무 데서나 시작해 37%가 배경 이탈과 겹쳤다 → v2.5는 넣지 않음
        if restart and not (v27 and no_room):     # 점검(v2.7): 자리가 없으면 고장을 안 넣으므로 정차 라벨도 지우지 않는다
            # 점검(2차): 재시동 실패는 '정차 중 냉동기 끔'과 한 원인 사슬이다 → 그 정차 사건을 지우고 고장을 정차 시작부터 둔다(물리는 그대로)
            hit_ = [x for x in ev if x[1] == "unit_off_stop" and abs(x[3] - on) < 1e-9]
            if hit_:
                ev.remove(hit_[0]); on_lab = float(hit_[0][2])
            else:
                on_lab = on
        else:
            on_lab = on
        if not no_room:
            cap[tidx(on):] = 0.0 if full else part
            ev.append(("all", "failure", on_lab, dur_min, dict(complete=bool(full), **({"restart_fail": True} if restart else {}))))
    elif v27 and rng.random() < rates["degradation"]:
        # v2.7: 저하된 상태로 출발해 운행 내내 같은 능력(문헌: 누설·오염은 몇 달에 걸친 상태, 능력 −7~−11%가 흔하고 심하면 더 큼).
        #  평소에는 부하를 감당해 잘 안 보이고, 문 열림 뒤 회복이 느려지거나 더운 시간에 드러난다. 배경 이탈과 겹쳐도 차량 상태이므로 넣는다(겹치면 채점에서만 빠짐)
        # 강도(문헌): 냉매 10% 부족 −3.5%, 25% 부족 −20%(Goswami 2001·Kim & Braun 2012, 요약), 부족 −6.9%(Catrini 2025),
        #  응축기 오염 −10.9%(Bell & Groll 2010, 요약) → 흔한 경우 0.93~0.99(70%), 심한 꼬리 0.6~0.9(30%, 비율은 가정)
        u_ = rng.uniform(0.0, 1.0)
        floor = 0.93 + (u_ / 0.7) * 0.06 if u_ < 0.7 else 0.6 + ((u_ - 0.7) / 0.3) * 0.3
        cap[:] = floor
        ev.append(("all", "degradation", 0.0, dur_min, dict(final_capacity=round(floor, 2), from_start=True)))
    elif (not v27) and rng.random() < rates["degradation"]:
        lo_d = max(0.0, last)
        on = rng.uniform(lo_d, max(0.3 * dur_min, lo_d + 1)) if (v2 and lo_d < 0.6 * dur_min) else rng.uniform(0, 0.3) * dur_min
        floor = rng.uniform(0.3, 0.6)
        if not (v25 and not (lo_d < 0.6 * dur_min)):           # 점검(2차): 배경 이탈 뒤 자리가 없으면 v2.5는 넣지 않음
            k0 = tidx(on); cap[k0:] = np.linspace(1.0, floor, n - k0)
            ev.append(("all", "degradation", on, dur_min, dict(final_capacity=round(floor, 2))))

    info_ch, out_rows = {}, []
    ck_trace = None                                            # v2.5: 같은 운행 냉장 칸 (t_min, 온도) — 냉동기 공유형 불일치용
    shared_trip = False                                        # v2.5: 화물 층 '냉각기 1대 2칸'을 온도 신호와 일치시킨다
    probe_zone, cool_w = {}, {}
    curtains = {}                                              # v2.5 화물 층: 칸별 문 커튼(물리와 같은 값)
    comp_state = {}
    for comp in comps:
        box = ph.sample_box(comp, rng, g_ac_w_k=rates.get("g_ac_w_k", (20.0, 60.0)), aging_v25=bool(rates.get("aging_v25", False)))
        curtains[comp] = bool(box.curtain)
        if v24 and comp == "frozen":     # v2.4: 냉동 칸 문 개방 상승이 실제 상승 사건보다 컸다(중앙 4.8 대 3.3℃) → 사건 모양 비교로 보정
            box.door_eff *= rates.get("frozen_door_scale", 1.0)
        if v23:   # 3절점·토출 혼합 파라미터는 별도 난수(센서 신호 쪽 난수 흐름은 v2.2와 같게)
            r3 = np.random.default_rng([rates.get("_seed", 0), i, 11, int(comp == "frozen")])
            box.C_w = float(r3.uniform(60, 150)); box.G_aw = float(r3.uniform(150, 400)) / 1000.0
            mix_wd, mix_mf = float(r3.uniform(0.3, 0.6)), float(r3.uniform(0.3, 0.7))
        comp_chs = [ch for ch in chs if kinds[ch] == comp] if two_comp else chs
        comp_mask = [w for ch in comp_chs for w in masks[ch]]
        door = np.zeros(n)
        for tgt, typ, s, e, p in ev:
            if typ == "door_open" and tgt in ("all", comp):
                door[tidx(s):tidx(e)] = np.maximum(door[tidx(s):tidx(e)], p["degree"])
        on_c = unit_on.copy(); heat = np.zeros(n); reset = np.zeros(n, bool)
        part_ua = np.zeros(n); T_other = np.zeros(n)
        # 제상: 국산 시간 종료형 1·2·10분, 히터 0.5~1.5kW. 간격은 v1 1.5~3시간 → v2 중앙 3시간(1~8시간, 조사 A 0장:
        # TK V-Series '냉각 1~8시간 후', 국산 타이머 3시간). 첫 제상은 출발 뒤 그 간격의 일부 시점(이전 운행에서 이어짐)
        if v2:
            gap = lambda: float(np.clip(rng.lognormal(np.log(rates.get("defrost_med_min", 180.0)), 0.45), 60, 480))
            nxt = gap() * rng.uniform(0.2, 1.0)
        else:                                                        # v1 재현용(1.5~3시간)
            gap = lambda: float(rng.uniform(90, 180))
            nxt = rng.uniform(60, 180)
        while nxt < dur_min - 2:
            d = rng.choice([1.0, 2.0, 10.0], p=[0.3, 0.4, 0.3])
            # v2: 배경 이탈과 겹치면 건너뜀. 배경 실제 운행에도 (라벨 없는) 실제 제상이 이미 있으므로 주입은 defrost_frac만큼만
            if _hits(nxt, nxt + d, comp_mask) or (v2 and rng.random() >= rates.get("defrost_frac", 1.0)):
                nxt += d + gap()
                continue
            k0, k1 = tidx(nxt), tidx(nxt + d)
            on_c[k0:k1] = 0; heat[k0:k1] = rng.uniform(0.5, 1.5); reset[k1] = True
            ev.append((comp, "defrost", nxt, nxt + d, dict(minutes=float(d))))
            nxt += d + gap()
        # 냉장 과냉: 2칸 차량 칸막이 누설(냉동 칸 강운전 구간) 또는 1칸 차량 토출 냉기
        if comp == "chilled":
            p_oc = rates["overcool_2c"] if two_comp else rates["overcool_1c"]
            if rng.random() < p_oc:
                for _ in range(rng.integers(1, 5)):
                    s = rng.uniform(5, max(dur_min - 30, 6)); d = rng.uniform(10, 40)
                    if _hits(s, s + d, comp_mask):
                        continue
                    ua =rng.uniform(10, 30) / 1000 if two_comp else rng.uniform(5, 15) / 1000
                    if v27 and two_comp:
                        # 점검(v2.7): 칸막이 전도는 약 1~3 W/K(2.6 m²)라 10~30은 박스 전체 UA와 맞먹었다. 틈새 공기 누설까지 범위로 두고
                        #  실데이터 냉장 하한 쪽 비율(검증 구간)로 고른다(part_ua_w_k). 건너편 온도는 이 운행 냉동 칸 배경의 중앙값
                        lo_u, hi_u = rates.get("part_ua_w_k", (10.0, 30.0))
                        ua = (lo_u + (ua * 1000 - 10.0) / 20.0 * (hi_u - lo_u)) / 1000   # 같은 난수를 범위만 옮겨 쓴다
                    part_ua[tidx(s):tidx(s + d)] = ua
                    T_other[tidx(s):tidx(s + d)] = (-20.0 if not v27 else float(np.nanmedian(bg.loc[bg.kind == "frozen", "T"]))) if two_comp else -10.0
                    ev.append((comp, "overcool", s, s + d, dict(ua_w_k=round(ua * 1000, 1), source="partition" if two_comp else "supply")))
        # 채널별 배경 기준(설정 대리값) = 배경 중앙값
        g0 = bg[bg.ch == comp_chs[0]]
        T_sp = float(np.nanmedian(g0["T"])); lo, up = g0.lower.iat[0], g0.upper.iat[0]
        # 설정 문제(채널 운행 전체) — 칸 단위로 하나만
        setting, level = None, None
        # 설정 대리값(배경 중앙값)을 실데이터 같은 칸 종류의 '상한까지 여유' 분포에서 다시 뽑는다(이탈 없음·가끔 이탈 채널 운행).
        # 깨끗한 배경은 한계에서 멀리 떨어져 있어서 그대로 쓰면 이탈이 너무 적다(보정 1차, 통합 보고서 9.5 '설정온도 분포').
        pool = rates.get("margin_pool", {}).get(comp)
        shift = 0.0
        # v2: 배경에 가끔 이탈 운행까지 들어가 설정온도 여유가 이미 실데이터 분포라서 옮기지 않는다(margin_shift=False)
        if rates.get("margin_shift", not v2) and pool is not None and len(pool):
            shift = (up - float(rng.choice(pool))) - T_sp
            T_sp += shift
        # 설정 문제: 실데이터 같은 칸 종류 안의 비율(냉동 칸은 운영대 불일치 17.5%·설정 높음 9.6% 등, run()이 계산)
        kr = rates.get("kind_rates", {}).get(comp, {})
        r = rng.random(); c = np.cumsum([kr.get(k, 0.0) for k in ("mode_mismatch", "setpoint_high", "too_cold", "no_cooling")])
        if r < c[0]:
            setting, level = "setting_mode_mismatch", (rng.uniform(2, 7) if comp == "frozen" else rng.uniform(-22, -15))
        elif r < c[1]:
            setting, level = "setting_high", rng.uniform(-15, -11)
        elif r < c[2]:
            # v2.4: 실데이터 '과냉 설정' 채널은 하한 아래에 안정적으로 머문다(이탈 구간의 0.8%). 하한 바로 아래면 톱니 때문에 한계를 넘나들어
            #  구간이 잘게 쪼개졌다(가상 5%) → v2.4는 하한 아래 1.5~4℃(같은 난수 하나를 쓰므로 v2.3 이하 재현은 그대로)
            u_ = rng.uniform(0.5, 3.0)
            setting, level = "setting_too_cold", lo - ((u_ - 0.5) / 2.5 * 2.5 + 1.5 if v24 else u_)
        elif r < c[3]:
            setting = "setting_no_cooling"
        sp_run = T_sp if level is None else level
        T_a0 = T_c0 = None
        if setting == "setting_no_cooling":
            on_c[:] = 0; T_a0 = T_c0 = float(T_amb[0] - rng.uniform(0, 3))
        elif setting is None:
            p_pc, med = PRECOOL[comp]
            p_pc = p_pc * rates.get("precool_scale", 1.0)
            if rng.random() < p_pc and not _hits(0.0, 30.0, comp_mask, pad=0.0):
                T_a0 = up + rng.lognormal(np.log(med), 0.8)
                T_c0 = sp_run + (T_a0 - sp_run) * rng.uniform(0.3, 1.0)
        if v27:
            # 실데이터 냉각 사이클 보정: 이 배경 채널(같은 차량)의 톱니에서 잰 켜짐 비율 duty(= 부하/능력)와 꺼짐 상승 속도 r_up(℃/분,
            #  = 부하/공기 유효 열용량). 톱니를 못 재는 채널(상시 이탈 등)은 같은 칸 종류의 '이탈 없음' 채널 분포에서 뽑는다.
            r47 = np.random.default_rng([rates.get("_seed", 0), i, 47, int(comp == "frozen")])
            cyc = rates.get("cycle_ch", {}).get((int(bg.vid.iat[0]), int(comp_chs[0])))
            if cyc is None:
                pool_ = rates.get("cycle_pool", {}).get(comp)
                cyc = tuple(pool_[int(r47.integers(len(pool_)))]) if pool_ is not None and len(pool_) else (0.48, 0.3)
            duty_, r_up_ = float(np.clip(cyc[0], 0.15, 0.9)), float(np.clip(cyc[1], 0.05, 1.0))
            # 단열(UA)은 차량 고정값이라 이 운행 외기가 아니라 계절 기준 외기(8~11월 평균 17℃ + 일사 1℃)로 한 번 정한다.
            #  (처음에는 이 운행의 외기로 나눠, 서늘한 날 UA가 커지고 밤에 외기가 설정보다 낮아지면 칸이 과하게 식었다 — 원인 없는 하한 이탈 3%)
            # 꺼짐 몇 분 동안은 공기와 내벽이 같이 데워진다 → 부하 = 상승 속도 × (공기 + 내벽 열용량).
            #  이렇게 해야 센서에 보이는 정지 초기 상승(3분)이 실측 꺼짐 상승(냉장 0.25·냉동 0.43℃/분)과 맞는다(공기만 쓰면 1/3)
            load_ = r_up_ / 60.0 * (box.C_a + box.C_w)                       # kW
            box.UA = load_ / max(REF_AMB_V27 - T_sp, 10.0)
            # 물리 모델의 능력은 30℃ 기준이고 외기 1℃ 낮을 때마다 derate만큼 커진다 → 기준 외기(18℃)에서 켜짐 비율이 duty가 되게 나눈다
            box.Q_rated = load_ / duty_ / max(0.2, 1 - box.derate * (REF_AMB_V27 - 30.0))
            # 점검(v2.7): 켜짐 비율이 아주 낮은 채널은 능력이 25 kW까지 커져(1톤 실제 최대 약 3.5 kW: Carrier Xarios 350 0℃ 3.73 kW,
            #  TK V-300 MAX 3.52 kW) 10초 간격 계산이 발산했다(±25만℃). 능력 상한(냉장 4 kW, 냉동 −20℃ 기준 2.5 kW)과
            #  제어 이득 상한(10초 한 걸음에 공기 온도 편차의 30% 넘게 줄이지 않음)을 둔다
            box.Q_rated = min(box.Q_rated, 4.0 if comp == "chilled" else 2.5)
            box.K = min(box.Q_rated / 2.0, 0.3 * box.C_a / DT)
            if comp == "frozen":
                # 문헌(제조사 성능표 Carrier Xarios·Thermo King V, ATP 외기 30℃): 0℃ 대 −20℃ 능력비 1.8~2.3 → −20℃ 대비 −5℃ 약 1.8배
                #  (−5℃ 실측표는 없어 직선 보간, 추정). 칸이 데워지면 냉동기 능력이 커져 문 열림·정지 뒤 회복이 빨라진다
                box.cap_temp_k = 0.8 / 15.0
            heat = heat * box.Q_rated * DEFROST_AIR_FRAC                     # 히터 0.5~1.5 → 능력의 0.18~0.53배(평균 0.35)
            cycle_info = dict(duty=round(duty_, 3), r_up=round(r_up_, 3), cyc_src="own" if (int(bg.vid.iat[0]), int(comp_chs[0])) in rates.get("cycle_ch", {}) else "pool")
        else:
            cycle_info = {}
        comp_state[comp] = dict(on=on_c * unit_on, heat=heat, cap=cap, idle=idle, uoff_door=uoff_door, uoff_stop=uoff_stop, setting=setting,
                                tamper=((np.arange(n) >= tidx(tamper_off[0])) if tamper_off is not None else None))
        drv = ph.Drivers(t=t_s, T_amb=T_amb, RH=RH, solar=solar, door=door, unit_on=on_c * unit_on, cap_mult=cap * idle,
                         heat_kw=heat, part_ua=part_ua, T_other=T_other, defrost_reset=reset)
        if v23:
            T_a, T_c, F, Qx = ph.simulate(box, drv, sp_run, T_a0, T_c0, DT, return_q=True)
        else:
            T_a, T_c, F = ph.simulate(box, drv, sp_run, T_a0, T_c0, DT)
        theta = T_a - T_sp                                                # 배경 기준 대비 편차(설정 문제면 수준 이동 포함)
        # v2: 사건 편차(이 운행의 제어 수준 sp_run 기준)와 수준 이동(sp_run - T_sp)을 나눈다. 프로브 위치 이득은 짧은 사건 편차에만
        # 곱한다(v1은 설정 수준 이동에도 0.5~1.0을 곱해 운영대 불일치 수준이 줄었다). 예냉 부족·냉각 안 됨은 정상 상태 값이라 이득 1.
        theta_ev = T_a - sp_run
        T_a_b = Qx_b = None
        if v27 and setting != "setting_no_cooling":
            # 점검(v2.7 독립): 능력을 실측 켜짐 비율로 잡자 더운 시간에는 사건이 없어도 물리상 설정을 못 지켜(냉장 켜짐 0.65·외기 30℃ +1.7℃)
            #  원인 없는 차이가 배경에 더해졌다. 배경 실운행에는 그날의 실제 날씨 반응이 이미 있으므로, 같은 차량·같은 외기로 사건 없이 돌린
            #  계산을 빼서 '사건이 만든 차이'만 더한다(문·정지·제상·고장·저하·공회전·과냉·예냉 모두 사건).
            drv0 = ph.Drivers(t=t_s, T_amb=T_amb, RH=RH, solar=solar, door=np.zeros(n), unit_on=np.ones(n), cap_mult=np.ones(n),
                              heat_kw=np.zeros(n), part_ua=np.zeros(n), T_other=np.zeros(n), defrost_reset=None)
            T_a_b, _tc_b, _f_b, Qx_b = ph.simulate(box, drv0, sp_run, None, None, DT, return_q=True)
            theta_ev = T_a - T_a_b
        level_shift = sp_run - T_sp
        # 냉동기 냉각 가중(0 = 꺼짐): 이 값만큼 배경의 온오프 사이클 성분을 남긴다. 1.5분 지연으로 부드럽게.
        w_cool = on_c * unit_on * np.clip((cap * idle - 0.2) / 0.6, 0.0, 1.0)
        if setting == "setting_no_cooling":
            w_cool[:] = 0.0
        w_min = ph.to_minutes(t_s, ph.probe(w_cool, 1.0, 1.5, DT), "mean")
        cool_w[comp] = w_min
        donor = None
        if v2 and setting == "setting_mode_mismatch" and donors:
            other = "chilled" if comp == "frozen" else "frozen"
            if donors.get(other):
                donor = donors[other][int(rng.integers(len(donors[other])))]
        # v2.5 냉동기 공유형 운영대 불일치(조사 E 박명수 2017: 냉각기 1대로 두 칸을 쓰면 냉동 칸 평균 4.73±1.77℃).
        #  실데이터 두 칸 운행에서 냉동 칸이 냉장 온도대인 경우(16.4%) 냉동 칸 중앙값 4.75±2.92℃, 두 칸 1분 변화 상관 0.57
        #  (냉동 정상 0.21, 같은 칸 2점 0.86). v2.4까지는 반대 온도대 다른 운행을 빌려 써서 상관이 0이었다 → 같은 운행 냉장 칸과 섞는다.
        #  냉각기 1대 차량인지, 칸막이를 빼고 냉장만 실은 운행인지는 온도만으로 못 가른다(위밋 확인 질문).
        shared = bool(v25 and two_comp and comp == "frozen" and setting == "setting_mode_mismatch")
        w_sh = float(np.random.default_rng([rates.get("_seed", 0), i, 31]).uniform(0.35, 0.6)) if shared else 0.0
        shared_trip = shared_trip or shared
        if setting:
            ev.append((comp, setting, 0.0, dur_min, dict(level=None if level is None else round(level, 1),
                                                         **({"shared_unit": True} if shared else {}))))
        if T_a0 is not None and setting is None:
            back = np.flatnonzero(T_a <= up)
            end = t_s[back[0]] / 60 if len(back) else dur_min
            ev.append((comp, "precool", 0.0, end, dict(start_excess=round(T_a0 - up, 1),
                                                        **({"recovered_in_cap": bool(end <= PRECOOL_CAP_MIN[comp])} if v22 else {}))))
        for j, ch in enumerate(comp_chs):
            g = bg[bg.ch == ch].copy()
            g["T"] = g["T"] + shift
            if v22:
                pzone = rng.choice(list(PROBE_V22), p=list(PROBE_V22.values())) if j == 0 else ("RT" if probe_zone.get(comp_chs[0]) == "F" else "F")
                probe_zone[ch] = str(pzone)
                gain = rng.uniform(*PROBE_GAIN[pzone])
            else:
                gain = rng.uniform(0.5, 1.0) if j == 0 else rng.uniform(0.3, 0.9)
            mi = None
            if not v2:
                pr = ph.probe(theta, gain, rng.uniform(0.5, 2.0), DT, start_zero=True)   # v1 재현(시작값 0 버그 그대로)
                pm = ph.to_minutes(t_s, pr, agg)
                mi = np.clip(np.floor(g.t_min.values).astype(int), 0, len(pm) - 1)
                g["T_bg"] = g["T"].values
                g["T"] = np.round(g["T"].values + pm[mi], 1)
            else:
                if T_a0 is not None or setting == "setting_no_cooling":
                    gain = 1.0
                th_ch = theta_ev
                if v23 and probe_zone.get(ch) == "F":          # 냉각기 근처 센서: 토출 냉기 혼합
                    th_ch = ph.discharge_mix(T_a, Qx, mix_wd, mix_mf) - (sp_run if T_a_b is None else ph.discharge_mix(T_a_b, Qx_b, mix_wd, mix_mf))
                lag_ = rng.uniform(0.5, 2.0)
                if v27:   # 점검(v2.7): 이득은 15분보다 짧은 변화에만(오래 가는 사건은 칸 전체가 데워져 위치 차이가 사라진다)
                    slow_ = ph.probe(th_ch, 1.0, 15.0, DT)
                    pm = ph.to_minutes(t_s, ph.probe(slow_ + gain * (th_ch - slow_), 1.0, lag_, DT), agg)
                else:
                    pm = ph.to_minutes(t_s, ph.probe(th_ch, gain, lag_, DT), agg)
                mi = np.clip(np.floor(g.t_min.values).astype(int), 0, len(pm) - 1)
                Tb = g["T"].values.astype(float)
                bg_err = None
                if v27:
                    # 점검(v2.7): 배경 실운행의 센서 이상값(±100℃ 밖, 예: −4852)을 그대로 두면 냉동기가 꺼진 동안 사이클 성분과 함께
                    #  줄어들어 정답 온도에 수천℃ 값이 생겼다(화물 겉면 1만℃, v2.2부터). 합성 전에 앞뒤 값으로 메우고,
                    #  원래 이상값은 기록값에만 되돌린다(정답 T_clean·배경 T_bg에는 없음)
                    errm = np.isfinite(Tb) & (np.abs(Tb) >= 100)
                    if errm.any():
                        bg_err = np.where(errm, Tb, np.nan)
                        Tb = pd.Series(np.where(errm, np.nan, Tb)).interpolate(limit_direction="both").to_numpy()
                        Tb = np.where(np.isnan(g["T"].values.astype(float)), np.nan, Tb)
                g["T_bg"] = Tb
                w = w_min[np.clip(mi, 0, len(w_min) - 1)]
                if setting == "setting_no_cooling":
                    # 냉각이 없으면 사이클도 기준선도 없다: 물리 공기온도(외기 쪽) + 센서 잡음
                    Tn = T_sp + level_shift + pm[mi] + rng.normal(0, 0.05, len(mi))
                elif donor is not None:
                    # 운영대 불일치: 반대 칸 종류의 실제 채널 운행(기증)을 이 수준으로 옮겨 쓴다(사이클 모양이 그 온도대의 실제 모양)
                    dv = donor[np.arange(len(mi)) % len(donor)]
                    db, dc = decompose(dv)
                    Tn = db - np.nanmedian(dv) + sp_run + w * dc + pm[mi]
                else:
                    base, cyc = decompose(Tb)
                    # 냉동기가 꺼지면 사이클은 지우되 센서 잡음(0.1℃ 눈금 흔들림)은 남긴다(조사 B 2장: 사이클만 지우고 잔차는 유지)
                    Tn = base + level_shift + w * cyc + (1 - w) * rng.normal(0, 0.05, len(mi)) + pm[mi]
                Tn = np.where(np.isnan(Tb), np.nan, Tn)                     # 배경의 기록 빠짐은 그대로
                if bg_err is not None:
                    g["_bg_err"] = bg_err
                if v25 and two_comp and comp == "chilled" and ck_trace is None:
                    ck_trace = (g.t_min.values.astype(float), Tn.copy())
                if shared and ck_trace is not None and np.isfinite(ck_trace[1]).sum() > 10:
                    tc_, Tc_ = ck_trace; okc = np.isfinite(Tc_)
                    ck_i = np.interp(g.t_min.values.astype(float), tc_[okc], Tc_[okc])
                    med_ = np.nanmedian(Tn)
                    Tn = med_ + (1 - w_sh) * (Tn - med_) + w_sh * (ck_i - np.nanmedian(ck_i))
                g["T"] = np.round(Tn, 1)
            g["dT"] = g["T"].values - g["T_bg"].values
            if v2 and setting is None:
                for s, e in masks[ch]:                                    # 배경 이탈(원인 모름)도 정답표에 남긴다
                    p_bg = dict(source="real_background")
                    if v26:
                        # 약한 라벨(원인 아님): 위치·방향·채널 종류(실데이터 분류 규칙 coldeye channel_runs에 따른 추정)
                        wv = (g.t_min >= s) & (g.t_min <= e)
                        Tw = g.loc[wv, "T_bg"] if "T_bg" in g else g.loc[wv, "T"]
                        p_bg.update(pos="시작" if s <= g.t_min.min() + 10 else ("끝까지" if e >= g.t_min.max() - 5 else "중간"),
                                    side=("상한" if float(np.nanmedian(Tw)) > up else "하한") if len(Tw) and np.isfinite(Tw).any() else "",
                                    bg_class=rates.get("bg_cls", {}).get((int(bg.vid.iat[0]), int(ch)), ""), minutes=round(e - s, 1))
                    ev.append((f"#ch{ch}", "bg_episode", s, e, p_bg))
            out_rows.append(g)
            info_ch[ch] = dict(kind=comp, gain=round(gain, 2), UA_w_k=round(box.UA * 1000, 1), Q_kw=round(box.Q_rated, 2),
                               T_sp_bg=round(T_sp, 1), sp_shift=round(shift, 1), setting=setting or "", **cycle_info)
    G = pd.concat(out_rows, ignore_index=True)
    vid = rates.get("_trip_base", TRIP_BASE) + i
    G["vid"] = vid
    # 기록 조작: 60~180분 동안
    #  평탄(tamper_flat) = 값 고정(센서 고착·위조), 오프셋(tamper_offset) = 실제 온도에서 일정 값을 빼서 기록.
    #  v2: 2024년 국내 적발 기록계는 조작 범위 ±24.9℃의 오프셋형(실제 −5.4℃ → 기록 −20.9℃, 조사 A 0장) → 절반을 오프셋형으로.
    #  오프셋은 켜는 순간 계단처럼 떨어지고, 그 뒤 변화 모양은 그대로다(평탄형과 달리 흔들림이 남아 범위 안으로 보임).
    if v25 and tamper_off is not None:
        # 똑딱이 기록: 그 구간은 '정상이었다면'의 온도(배경 실제 운행 + 시작 직전 수준 차이)를 기록한다. 실제(정답)는 냉동기 끔 물리 결과
        s_t = tamper_off[0]
        for ch in chs:
            m_ = (G.ch == ch).to_numpy(); tm_ = G.loc[m_, "t_min"].to_numpy()
            pre = (tm_ >= s_t - 30) & (tm_ < s_t)
            Tv, Tb_ = G.loc[m_, "T"].to_numpy(float), G.loc[m_, "T_bg"].to_numpy(float)
            sh_ = float(np.nanmedian(Tv[pre] - Tb_[pre])) if pre.any() and np.isfinite(Tv[pre] - Tb_[pre]).any() else 0.0
            G["T_rec_tamper"] = G.get("T_rec_tamper", np.nan)
            G.loc[m_, "T_rec_tamper"] = np.where(tm_ >= s_t, np.round(Tb_ + sh_, 1), np.nan)
        ev.append(("all", "tamper_unit_off", s_t, dur_min, dict(minutes=round(dur_min - s_t, 1))))
    if v25:
        G["T_clean"] = G["T"]
        if "_bg_err" in G:                                         # v2.7: 배경의 실제 센서 이상값은 기록값에만
            m_e = G["_bg_err"].notna()
            G.loc[m_e, "T"] = G.loc[m_e, "_bg_err"]
            G = G.drop(columns=["_bg_err"])
        # 독립 점검: 정답 온도는 기록 조작·품질 층·센서 치우침 전(v2.4는 조작 뒤라 조작이 가린 이탈이 정답에서 빠졌다)
    if "T_rec_tamper" in G:                                         # 똑딱이 구간의 기록값 = 정상처럼 보이는 값(정답 T_clean은 위에서 보관)
        m_ = G["T_rec_tamper"].notna()
        G.loc[m_, "T"] = G.loc[m_, "T_rec_tamper"]
        G = G.drop(columns=["T_rec_tamper"])
    if rng.random() < rates["tamper"] and dur_min > 120:
        s = rng.uniform(20, dur_min - 80); d = min(rng.uniform(60, 180), dur_min - s - 5)
        offset = v2 and rng.random() < rates.get("tamper_offset_share", 0.5)
        off_c = float(rng.uniform(5, 15)) if offset else 0.0
        for ch in chs:
            m = (G.ch == ch) & (G.t_min >= s) & (G.t_min < s + d)
            if m.any():
                G.loc[m, "T"] = (G.loc[m, "T"] - off_c).round(1) if offset else G.loc[m, "T"].iat[0]
        ev.append(("all", "tamper_offset" if offset else "tamper_flat", s, s + d,
                   dict(minutes=round(d, 1), **({"offset_c": round(off_c, 1)} if offset else {}))))
    # v2.3: 미리 정한 공백을 적용(유실 = 기록 삭제, 백필 = 기록 유지 + 도착 시각 = 재연결 시각)
    G_truth = G[["ch", "t_min", "T_clean"]].copy() if (v25 and "T_clean" in G) else None   # 점검(2차): 화물 층 정답은 공백 전 전체 기록
    G["arrival_min"] = G["t_min"]
    buf_ = rates.get("linker_buffer_min") if policy == "v2.7" else None
    buf_min = float(np.random.default_rng([rates.get("_seed", 0), i, 59]).uniform(*buf_)) if buf_ else None
    for s_, e_, kind_g, off in gaps_plan:
        m = (G.t_min > s_) & (G.t_min < e_)
        extra = {}
        if kind_g == "data_gap":
            G = G[~m]
        elif buf_min is not None and e_ - s_ > buf_min:
            # v2.7 링커 메모리 넘침(위밋 서비스 문서: 오래 끊기면 저장 용량을 넘은 만큼 '가장 오래된 기록부터' 지운다).
            #  재연결 때 마지막 buf_min분만 늦게 도착하고 앞부분은 사라진다. 버퍼 크기는 모름(가정 30~240분, 위밋 질문)
            lost = (G.t_min > s_) & (G.t_min < e_ - buf_min)
            G = G[~lost]
            m = (G.t_min > s_) & (G.t_min < e_)
            G.loc[m, "arrival_min"] = e_
            extra = dict(overflow_lost_min=round(e_ - buf_min - s_, 1), buffer_min=round(buf_min, 1))
        else:
            G.loc[m, "arrival_min"] = e_
        ev.append(("all", kind_g, s_, e_, dict(minutes=round(e_ - s_, 1), unit_off=off, **extra)))
    # 기록 공백(v1·v2·v2.2): 운행당 평균 0.5건, 길이 lognormal(중앙 4분), 60%는 정차 중
    for _ in range(0 if v23 else rng.poisson(rates["gaps_per_trip"])):
        if stops and rng.random() < 0.6:
            s0, e0, _k = stops[rng.integers(len(stops))]; s = rng.uniform(s0, e0)
        else:
            s = rng.uniform(1, dur_min - 1)
        d = min(rng.lognormal(np.log(4), 1.2), 300.0)
        G = G[~((G.t_min > s) & (G.t_min < s + d))]
        ev.append(("all", "data_gap", s, s + d, dict(minutes=round(d, 1))))
    G["vid"] = vid
    # 점검(2차): v2.5는 관측 차이(dT, max_delta_c·detectable에 쓰임)를 정답 온도로 잰다. 기록값으로 재면 똑딱이·기록 조작 구간에서 0이 됐다
    G["dT"] = (G["T_clean"] if (v25 and "T_clean" in G) else G["T"]) - G["T_bg"]
    if v24 and rates.get("export_context", True):            # 상황 정보(분 단위, 이도겸/synth/context.py) — 별도 난수라 온도는 그대로
        from 이도겸.synth import context as cx
        ch_comp = {ch: (kinds[ch] if two_comp else comps[0]) for ch in chs}
        info_ctx = cx.build(rates.get("_trip_base", TRIP_BASE) + i, np.sort(G.t_min.unique()), t_s, DT, start, route,
                            (sorted(stops) if policy == "v2.7" else sorted(stops + stops_masked)), doors, gaps_plan,
                            comp_state, ch_comp, T_amb, masks, dur_min, np.random.default_rng([rates.get("_seed", 0), i, 17]),
                            drops_all=([(a, b) for a, b, k_ in stops_sched if k_ == "drop"] if v25 else None),
                            stops_listed=(sorted(stops_listed + stops_masked) if (policy == "v2.7" and v2) else None),
                            doors_listed=(_doors(np.random.default_rng([rates.get("_seed", 0), i, 61]), route,
                                                 [x for x in sorted(stops_listed + stops_masked) if x[2] == "drop"], TAB)
                                          if (policy == "v2.7" and v2) else None))
    else:
        info_ctx = None
    if v24 and rates.get("artifacts"):
        # v2.4 데이터 품질 층(이도겸/synth/artifacts.py, 박상원 방식 개선): 센서 이상값·결측·비현실 값을 학습 구간 실데이터 모양대로.
        # 정답 계산용 깨끗한 온도(T_clean)는 따로 두고, CSV에 나가는 T에만 넣는다(−4852 같은 값이 '이탈' 정답을 오염시키지 않게).
        from 이도겸.synth import artifacts as af
        ra = np.random.default_rng([rates.get("_seed", 0), i, 13])
        if "T_clean" not in G:
            G["T_clean"] = G["T"]
        if v25:                                              # v2.5 센서 치우침(기록값만 바뀐다. 정답 온도 T_clean은 그대로)
            r6 = np.random.default_rng([rates.get("_seed", 0), i, 29])
            for ch in chs:
                if v27:
                    # 점검(v2.7, 현실성): 문헌의 교정 드리프트는 연 0.1~0.5℃이고, 교정 때 허용오차 밖 비율은 2년에 약 4%(NIST IR 8457, 2023).
                    #  그래서 '센서 치우침'은 운행 내내 고정된 ±1~2℃(정확도 등급 1~2 K)로 둔다(drift_p = 채널 운행당 비율, 근거 있음).
                    #  운행 중간에 생기는 경사·계단(이전 모양, 시간당 최대 1.5℃)은 교정 드리프트가 아니라 탐침 고장(이탈·접촉 불량)이라
                    #  따로 둔다(probe_fault_p, 근거 수치 없음 → enriched만)
                    u_cal, u_flt = r6.random(), r6.random()
                    if u_cal < rates.get("drift_p", 0.0):
                        mk = (G.ch == ch).to_numpy()
                        c_d = float(r6.uniform(1.0, 2.0)) * (1.0 if r6.random() < 0.5 else -1.0)
                        G.loc[mk, "T"] = np.round(G.loc[mk, "T"].to_numpy(float) + c_d, 1)
                        ev.append((f"#ch{ch}", "sensor_drift", 0.0, dur_min, dict(mode="calibration_offset", offset_c=round(c_d, 1))))
                        continue
                    if u_flt >= rates.get("probe_fault_p", 0.0):
                        continue
                elif r6.random() >= rates.get("drift_p", 0.0):
                    continue
                mk = (G.ch == ch).to_numpy()
                tm = G.loc[mk, "t_min"].to_numpy(float)
                s_d = float(r6.uniform(0.1, 0.7) * dur_min)
                sign = 1.0 if r6.random() < 0.5 else -1.0
                if r6.random() < 0.6:
                    rate_d = float(r6.uniform(0.3, 1.5))
                    off_d = sign * np.minimum(np.clip(tm - s_d, 0, None) / 60 * rate_d, 4.0)
                    pd_ = dict(mode="ramp", rate_c_per_h=round(sign * rate_d, 2))
                else:
                    c_d = float(r6.uniform(1.0, 3.0))
                    off_d = np.where(tm >= s_d, sign * c_d, 0.0)
                    pd_ = dict(mode="step", offset_c=round(sign * c_d, 1))
                G.loc[mk, "T"] = np.round(G.loc[mk, "T"].to_numpy(float) + off_d, 1)
                ev.append((f"#ch{ch}", "sensor_drift", s_d, dur_min, pd_))
        # 센서 이상값은 장치 단위 고장이 많다: 실데이터 두 칸 차량에서 이상 행의 89%가 두 칸 동시(학습 구간).
        # 그래서 두 칸 차량은 이상 구간을 운행 단위로 한 번 정하고, 0.89 확률로 두 칸 모두 같은 시각에 넣는다.
        joint_err = None
        if len(chs) == 2:
            A0 = rates["artifacts"][kinds[chs[0]]]
            n0 = int((G.ch == chs[0]).sum())
            if A0["err_runs"] and n0 > 5 and ra.random() < max(rates["artifacts"][kinds[c]]["p_err"] for c in chs):
                pattern = A0["err_runs"][ra.integers(len(A0["err_runs"]))]
                joint_err = [(int(ra.integers(0, max(n0 - min(l, n0 - 2), 1))), int(min(l, max(n0 - 2, 1)))) for l in pattern]
                both = ra.random() < 0.89
                only = chs[int(ra.integers(2))]
        for ch in chs:
            m = (G.ch == ch).to_numpy()
            if m.sum() < 5:
                continue
            # 결측: 냉동 칸은 배경 운행·공백 모델로 이미 실데이터 수준(1.2%)이라 냉장 칸에만 더한다
            which = ("err", "miss", "imp") if kinds[ch] == "chilled" else ("err", "imp")
            if len(chs) == 2:
                which = tuple(w for w in which if w != "err")      # 두 칸 차량의 이상값은 아래에서 운행 단위로
            A_ = dict(rates["artifacts"][kinds[ch]])
            if kinds[ch] == "chilled":
                A_["p_miss"] = min(1.0, A_["p_miss"] * rates.get("chilled_miss_scale", 1.0))
            Tn, logs = af.apply_artifacts(G.loc[m, "T"].to_numpy(float), A_, ra, which=which)
            if joint_err is not None and (both or ch == only):
                vals = rates["artifacts"][kinds[ch]]["err_vals"] or [-4852.0]
                for s0, l0 in joint_err:
                    s0 = min(s0, max(len(Tn) - 1, 0)); Tn[s0:s0 + l0] = vals[ra.integers(len(vals))]
                    logs.append(("센서 이상값", s0, l0))
            G.loc[m, "T"] = np.round(Tn, 1)
            tm = G.loc[m, "t_min"].to_numpy()
            for kind_a, s0, l0 in logs:
                if kind_a == "센서 이상값":
                    ev.append((f"#ch{ch}", "sensor_error", float(tm[s0]), float(tm[min(s0 + l0, len(tm) - 1)]), dict(minutes=int(l0))))
    # 사건을 채널별 줄로 펼친다
    rows = []
    for k, (tgt, typ, s, e, p) in enumerate(ev):
        targets = (chs if tgt == "all" else [int(tgt[3:])] if str(tgt).startswith("#ch")
                   else [ch for ch in chs if kinds[ch] == tgt])
        for ch in targets:
            rows.append(dict(trip=vid, ch=ch, event_id=f"{vid}-{k}", type=typ, display=DISPLAY[typ], group=EVENTS[typ][0],
                             problems=",".join(EVENTS[typ][1]), onset_min=round(s, 2), end_min=round(e, 2),
                             should_alert=typ in SHOULD_ALERT, normal_ops=typ in SHOULD_NOT_ALERT, params=json.dumps(p, ensure_ascii=False)))
    items = {}
    for ch in chs:
        if kinds[ch] == "frozen":
            items[ch] = "냉동식품"
        else:
            mix = (CHILLED_MIX_V25 if v25 else CHILLED_MIX_V22)[route] if v22 else CHILLED_ITEM_MIX[route]
            items[ch] = rng.choice(list(mix), p=list(mix.values()))
    info = dict(trip=vid, bg_trip=int(bg.vid.iat[0]), **({} if n_bg_doors_removed is None else {"bg_doors_removed": n_bg_doors_removed}), route=route, site=site, start=str(start), dur_min=round(dur_min, 1),
                layout="2칸" if two_comp else ("같은 칸 2점" if len(chs) == 2 else "1채널"), drive=drive, off_habit=off_habit,
                n_stops=len(stops), n_center_wait=sum(k == "center_wait" for *_, k in stops), n_doors=len(doors),
                T_amb_mean=round(float(T_amb.mean()), 1), T_amb_max=round(float(T_amb.max()), 1), RH_mean=round(float(RH.mean()), 1),
                **{f"ch{ch}_{k}": v for ch, d in info_ch.items() for k, v in d.items()},
                **{f"ch{ch}_item": v for ch, v in items.items()})
    if v22:
        info["probe_zones"] = ",".join(f"ch{c}:{z}" for c, z in sorted(probe_zone.items()))
        info["_ctx"] = dict(route=route, dur_min=dur_min, probe_zone=probe_zone,
                            drops=[(a, b) for a, b, k in stops_sched if k == "drop"],
                            doors=([(a, b) for a, b, _d in _doors(np.random.default_rng([rates.get("_seed", 0), i, 7]), route, stops_sched, TAB)] if not v25 else
                                   # 점검(2차): 화물 층 문을 따로 뽑아 센서가 본 문과 상자가 받은 문이 달랐다 → 물리에 넣은 문(정도·칸 대상)을 그대로 쓰고,
                                   #  물리에 안 넣은 예정 배송지(배경 실제 운행이 실제 정차를 따로 담고 있어 솎은 것)만 별도 난수로
                                   [(s_, e_, p_["degree"], tg_) for tg_, ty_, s_, e_, p_ in ev if ty_ == "door_open"]
                                   + [(a, b, d_, "all") for a, b, d_ in _doors(np.random.default_rng([rates.get("_seed", 0), i, 7]), route,
                                                                               [x for x in stops_sched if x not in stops], TAB)]),
                            T_amb_min=ph.to_minutes(t_s, T_amb, "mean"), cool_w_min=cool_w,
                            items={"chilled": (CHILLED_MIX_V25 if v25 else CHILLED_MIX_V22)[route], "frozen": {"냉동식품": 1.0}},
                            stage_min=STAGE_V22[route][0], pack_mult=STAGE_V22[route][1],
                            single_evap=(shared_trip if v25 else bool(two_comp and np.random.default_rng([rates.get("_seed", 0), i, 8]).random() < 0.3)))
        if v27:
            # 점검(v2.7, 현실성): '냉동' 칸이 운행 내내 냉장 온도대(운영대 불일치)면 냉동식품이 아니라 냉장품을 싣고 있을 가능성이 크다
            #  (냉동식품을 실은 채 +4℃로 몇 시간 달리는 것으로 손실을 계산하면 손실이 터무니없이 커진다) → 그 칸 품목은 노선의 냉장 구성으로
            mm_f = (comp_state.get("frozen", {}).get("setting") == "setting_mode_mismatch"
                    or any(str(rates.get("bg_cls", {}).get((int(bg.vid.iat[0]), int(c_)), "")).endswith("mode_mismatch")
                           for c_ in chs if kinds[c_] == "frozen"))
            if mm_f:
                info["frozen_carries_chilled"] = True
            # 점검(v2.7 독립 3차): 반대 방향(냉동 온도로 운행하는 '냉장' 칸에 엽채류·우유 → 동결 전손, 손실 합계의 약 10%)도 같은 원리로.
            #  채널마다 실제 운행 수준(정답 온도 중앙값)으로 싣는 품목을 정한다: 냉장 칸인데 −5℃ 이하면 냉동품, 냉동 칸인데 −5℃ 이상이면 냉장품
            goods, bginfo = {}, {}
            for c_ in chs:
                med_ = float(np.nanmedian(G.loc[G.ch == c_, "T_clean"])) if (G.ch == c_).any() else np.nan
                kc_ = kinds[c_] if two_comp else comps[0]
                goods[c_] = ("frozen" if (kc_ == "chilled" and med_ <= -5.0) else
                             "chilled" if (kc_ == "frozen" and (med_ >= -5.0 or mm_f)) else kc_)
                bginfo[c_] = dict(bg_class=str(rates.get("bg_cls", {}).get((int(bg.vid.iat[0]), int(c_)), "")), bg_median=round(med_, 2))
            info["_ctx"]["goods_kind"] = goods
            info["_ctx"]["bg_info"] = bginfo
        if v25:
            # 화물 층 적재함 안 요소(센서 신호는 그대로):
            #  커튼: 상자 문 노출 ×0.75(Tso 2002: −10℃에서 2분 뒤 커튼 없음 +24℃, 스트립 커튼 +18℃). 물리(센서) 쪽은 ×0.5(기존 보정값)
            #  혼적(H48 김윤화·이연경 2012: 급식 영양사 80.4%가 냉장·냉동 혼적 배송 경험, 검수 온도 유지 어려운 품목 2위 냉동식품 30.3%):
            #   1칸 냉장 차량의 급식·식자재·새벽배송 운행 일부가 냉동식품을 냉장 칸 냉각기 앞에 같이 싣는다(확률 추정)
            r8 = np.random.default_rng([rates.get("_seed", 0), i, 37])
            info["_ctx"]["door_mult"] = {c: (0.75 if curtains.get(c) else 1.0) for c in comps}
            info["_ctx"]["respiration"] = True
            info["_ctx"]["v25"] = True
            info["_ctx"]["latent_frozen"] = (policy == "v2.7")          # v2.7: 냉동품 잠열(cargo.latent_mult)
            info["_ctx"]["inspect_by_route"] = (policy == "v2.7")       # v2.7: 급식 기준은 급식 납품에만
            info["_ctx"]["phase_exposure"] = (policy == "v2.7")         # v2.7: 상차·운송·인계 구간별 노출 열
            info["_ctx"]["truth"] = G_truth
            info["_ctx"]["mixed_frozen"] = bool((not two_comp) and comps == ["chilled"] and r8.random() < MIXED_FROZEN_V25.get(route, 0.0))
    if info_ctx is not None:
        info["_context"] = info_ctx
    return G, rows, info


def outcomes(L, E, no_record_unscored=False, v27=False):
    """사건마다 관측 결과: 시작~끝+10분 사이 범위 밖 기록이 있었나, 첫 이탈 시각, 최대 폭."""
    key = L.groupby(["vid", "ch"]).indices
    Tsrc = L["T_clean"].where(L["T_clean"].notna(), L["T"]) if "T_clean" in L else L["T"]     # v2.4: 품질 층(이상값) 넣기 전 온도
    t_all, T_all, lo_all, up_all, o_all = L.t_min.values, Tsrc.values, L.lower.values, L.upper.values, L.out.values
    dT_all = L["dT"].values if "dT" in L else None
    res, nrec = [], []
    for r in E.itertuples():
        idx = key.get((r.trip, r.ch))
        if idx is None:
            res.append((False, np.nan, 0.0, 0.0)); nrec.append(0); continue
        t = t_all[idx]; m = (t >= r.onset_min) & (t <= r.end_min + 10)
        nrec.append(int(m.sum()))
        o = o_all[idx][m]
        exc = np.maximum(T_all[idx][m] - up_all[idx][m], lo_all[idx][m] - T_all[idx][m])
        dT = np.abs(dT_all[idx][m]) if dT_all is not None else np.array([])
        res.append((bool(o.any()), float(t[m][o][0]) if o.any() else np.nan, float(np.nanmax(exc)) if np.isfinite(exc).any() else 0.0,
                    float(np.nanmax(dT)) if np.isfinite(dT).any() else 0.0))
    E = E.copy()
    E["caused_out"], E["first_out_min"], E["max_excess_c"], E["max_delta_c"] = zip(*res) if res else ([], [], [], [])
    # v2 라벨 타당성(진단: '알림 필요' 사건의 45%가 범위 밖으로 안 나가고 20%는 한계보다 2℃ 넘게 안쪽):
    #  detectable = 범위 밖으로 나갔거나, 배경 대비 관측 차이가 DETECT_C 이상(온도만 보는 엔진이 볼 수 있는 흔적이 있음)
    #  overlap    = 같은 채널에서 '대응 필요' 사건(장비·운영·설정·평탄·배경 이탈)과 시간이 겹침 → 원인 하나로 채점하기 어려움.
    #               정상 운영(문 개방·제상)끼리 겹치거나, 긴 장비 사건 중에 문이 열리는 것은 자연스러우므로 겹침으로 치지 않는다
    #               (정상 운영 사건은 대응 필요 사건과 겹치면 '오경보' 채점에서 뺀다 — 그때 알림은 정당하다)
    #  scored     = 엔진 채점에 쓰는 사건: 배경 이탈(원인 모름)·기록 공백이 아니고 겹치지 않음. 포착률은 scored ∧ detectable로 낸다
    E["detectable"] = E.caused_out.astype(bool) | (E.max_delta_c >= DETECT_C)
    act = ~E.type.isin(list(SHOULD_NOT_ALERT) + ["data_gap", "gap_backfill", "sensor_error", "sensor_drift"])          # 대응 필요 또는 원인 모름
    ov = np.zeros(len(E), bool)
    for _, g in E[~E.type.isin(["data_gap", "gap_backfill", "sensor_error", "sensor_drift"])].groupby(["trip", "ch"]):
        s, e, ix = g.onset_min.values, g.end_min.values, g.index.values
        ga = act.loc[ix].values
        for a in range(len(g)):
            hit = (s < e[a]) & (e > s[a]) & (np.arange(len(g)) != a) & ga & (g.event_id.values != g.event_id.values[a])
            ov[E.index.get_loc(ix[a])] = bool(hit.any())
    E["overlap"] = ov
    # 독립 점검(2): 센서 치우침이 시작된 뒤 같은 채널의 다른 사건은 기록값이 치우쳐 있어 엔진 채점(오경보·포착)이 왜곡된다 → 겹침으로 처리
    dr = E[E.type.eq("sensor_drift")].groupby(["trip", "ch"]).onset_min.min()
    if len(dr):
        d_on = pd.Series([dr.get((a, b), np.nan) for a, b in zip(E.trip, E.ch)], index=E.index)
        E["overlap"] = E["overlap"] | ((E.end_min > d_on) & ~E.type.eq("sensor_drift"))
    # 독립 점검(3): 치우침 행의 caused_out·max_delta_c는 정답 온도로 재면 뜻이 없다 → 기록값 기준(기록만 범위 밖·기록과 정답의 차이)
    if "T_clean" in L and (E.type == "sensor_drift").any():
        Trec = L["T"].values
        for ix in E.index[E.type.eq("sensor_drift")]:
            r = E.loc[ix]; idx = key.get((r.trip, r.ch))
            if idx is None:
                continue
            m = t_all[idx] >= r.onset_min
            rec = np.where(np.abs(Trec[idx][m]) < 100, Trec[idx][m], np.nan); cl = T_all[idx][m]
            lo_, up_ = lo_all[idx][m], up_all[idx][m]
            o_rec = ((rec > up_) | (rec < lo_)) & ~((cl > up_) | (cl < lo_)) & np.isfinite(rec)
            E.at[ix, "caused_out"] = bool(o_rec.any())
            E.at[ix, "first_out_min"] = float(t_all[idx][m][o_rec][0]) if o_rec.any() else np.nan
            E.at[ix, "max_delta_c"] = float(np.nanmax(np.abs(rec - cl))) if np.isfinite(rec - cl).any() else 0.0
            E.at[ix, "max_excess_c"] = float(np.nanmax(np.maximum(rec - up_, lo_ - rec))) if np.isfinite(rec).any() else 0.0
        E.loc[E.type.eq("sensor_drift"), "detectable"] = E.caused_out.astype(bool) | (E.max_delta_c >= DETECT_C)
    if v27 and "T_clean" in L:
        # 점검(v2.7): 기록 조작의 관측 가능 여부는 정답 온도의 물리 차이가 아니라 기록값으로 본다.
        #  똑딱이: 기록은 '정상이었다면'의 값이라 온도 기록만으로는 원리상 볼 수 없다 → 관측 불가(대응 필요는 그대로 = 놓칠 수밖에 없는 사건)
        #  평탄값·오프셋: 기록과 정답의 차이(조작 크기). 평탄값은 60분 넘게 같은 값이라 모양으로 보인다 → 관측 가능
        Trec = L["T"].values
        for ix in E.index[E.type.isin(["tamper_flat", "tamper_offset"])]:
            r = E.loc[ix]; idx = key.get((r.trip, r.ch))
            if idx is None:
                continue
            m = (t_all[idx] >= r.onset_min) & (t_all[idx] <= r.end_min)
            rec = np.where(np.abs(Trec[idx][m]) < 100, Trec[idx][m], np.nan); cl = T_all[idx][m]
            E.at[ix, "max_delta_c"] = float(np.nanmax(np.abs(rec - cl))) if np.isfinite(rec - cl).any() else 0.0
            E.at[ix, "detectable"] = bool(r.type == "tamper_flat" or E.at[ix, "max_delta_c"] >= DETECT_C)
        E.loc[E.type.eq("tamper_unit_off"), "detectable"] = False
        E.loc[E.type.eq("sensor_drift") & E.params.astype(str).str.contains("calibration_offset"), "detectable"] = False   # 운행 내내 고정 치우침은 온도만으로 원리상 못 봄
    E["scored"] = ~E.type.isin(["bg_episode", "data_gap", "gap_backfill", "sensor_error", "sensor_drift"]) & ~E.overlap
    if no_record_unscored:                                     # 점검(2차): 사건 창 전체가 공백이면(기록 0개) 알림이 날 수 없어 채점에서 뺀다
        E["scored"] = E["scored"] & (np.array(nrec) > 0)
    # v2.2 '대응이 실제로 필요했나'(반사실 근사, 조사 B 3장): 알림 필요 사건 중
    #  - 예냉: 냉장 30·냉동 50분 안에 범위로 못 들어옴(엔진 E4 기준) / 식히는 중이면 정상
    #  - 그 밖: 범위 밖으로 나갔거나 배경 대비 2℃ 이상 벌어짐(관측 가능 기준 1℃보다 엄격)
    rec = E.params.apply(lambda p: json.loads(p).get("recovered_in_cap") if isinstance(p, str) else None)
    E["needs_action"] = E.type.isin(list(SHOULD_ALERT)) & np.where(
        E.type.eq("precool"), rec.eq(False), E.caused_out.astype(bool) | (E.max_delta_c >= 2.0))
    if v27:
        # 점검(v2.7): 설정 문제는 SHOULD_ALERT에 없어 대응 필요가 늘 거짓이었다 → '운행당 1회 알림 필요'를 따로 단다
        E["alert_once_trip"] = E.type.str.startswith("setting_") & (E.caused_out.astype(bool) | (E.max_delta_c >= 2.0))
        # 여러 조건이 겹친 이탈: 같은 채널에서 시간이 겹친 다른 사건 유형(배경 이탈 포함)을 적는다(주 원인 = type, 보탠 원인 = co_causes)
        co = [""] * len(E)
        pos = {ix: k for k, ix in enumerate(E.index)}
        for _, g in E[~E.type.isin(["data_gap", "gap_backfill", "sensor_error"])].groupby(["trip", "ch"]):
            s_, e_, ty_ = g.onset_min.values, g.end_min.values, g.type.values
            for a, ix in enumerate(g.index):
                hit = (s_ < e_[a]) & (e_ > s_[a]) & (np.arange(len(g)) != a)
                co[pos[ix]] = ",".join(sorted(set(ty_[hit])))
        E["co_causes"] = co
        # 점검(v2.7): '대응 필요'의 주 정답을 범위 이탈 기준으로(위밋 알림 기준이고 실데이터에서도 보이는 기준).
        #  기존 needs_action(범위 이탈 또는 배경 대비 2℃)은 보조. 대응 필요 사건의 46~60%가 범위 밖으로 한 번도 안 나갔다
        # 점검(v2.7 3차): 운행 전체에 걸친 사건(성능 저하·고장)의 창에는 배경 실운행에 원래 있던 이탈이 들어가, 범위 기준 양성의 약 절반이
        #  배경 이탈로 켜졌다 → '이 사건이 일으킨 이탈' = 같은 채널의 배경 이탈 구간(앞뒤 1분)을 뺀 기록에서 범위 밖이 있는가
        bgi = {k: g[["onset_min", "end_min"]].to_numpy() for k, g in E[E.type.eq("bg_episode")].groupby(["trip", "ch"])}
        own = np.zeros(len(E), bool)
        for j, r in enumerate(E.itertuples()):
            idx = key.get((r.trip, r.ch))
            if idx is None or r.type == "bg_episode":
                continue
            t = t_all[idx]; m = (t >= r.onset_min) & (t <= r.end_min + 10)
            o = o_all[idx][m].astype(bool); tm = t[m]
            iv = bgi.get((r.trip, r.ch))
            if iv is not None and len(iv):
                inbg = ((tm[:, None] >= iv[:, 0] - 1) & (tm[:, None] <= iv[:, 1] + 1)).any(axis=1)
                o = o & ~inbg
            own[j] = bool(o.any())
        E["caused_out_own"] = own
        E["needs_action_range"] = E.type.isin(list(SHOULD_ALERT)) & np.where(E.type.eq("precool"), rec.eq(False), own)
        # 이탈 길이 유형(Overhaul의 단일·지속 이탈 구분): 사건 창(시작~끝+10분) 안 범위 밖 기록 분 수와 가장 긴 연속 이탈
        tot, lng = np.zeros(len(E)), np.zeros(len(E))
        for j, r in enumerate(E.itertuples()):
            idx = key.get((r.trip, r.ch))
            if idx is None:
                continue
            t = t_all[idx]; m = (t >= r.onset_min) & (t <= r.end_min + 10)
            o = o_all[idx][m].astype(bool); tm = t[m]
            if not o.any():
                continue
            tot[j] = float(o.sum())
            run_, best = 0, 0
            for k in range(len(o)):
                run_ = run_ + 1 if (o[k] and (k == 0 or tm[k] - tm[k - 1] <= 1.5 or not o[k - 1])) else (1 if o[k] else 0)
                best = max(best, run_)
            lng[j] = float(best)
        E["out_minutes"] = tot; E["out_longest_min"] = lng
        E["out_type"] = np.where(lng == 0, "이탈 없음", np.where(lng < 5, "짧게 튐(5분 미만)", np.where(lng < 30, "중간(5~30분)", "지속(30분 이상)")))
    return E


def to_wemeet_csv(L, path):
    """long 행을 위밋 원본과 같은 열(한글 머리글)로 쓴다. 쓰지 않는 채널은 '미사용'."""
    lab = {"chilled": "냉장", "frozen": "냉동"}
    base = L[["vid", "dur_min", "t_min"]].drop_duplicates(["vid", "t_min"]).sort_values(["vid", "t_min"])
    out = pd.DataFrame({"운행번호(trip_id)": base.vid.values, "운행시간_초(trip_duration_sec)": (base.dur_min.values * 60).round().astype(int),
                        "경과시간_초(elapsed_sec)": (base.t_min.values * 60).round().astype(int)})
    for ch in (1, 2):
        g = L[L.ch == ch].set_index(["vid", "t_min"])
        k = pd.MultiIndex.from_arrays([base.vid.values, base.t_min.values])
        used = g.reindex(k)
        lbl = used["label"].fillna("미사용").values if "label" in used else np.full(len(k), "미사용")
        out[f"채널{ch}_용도(ch{ch}_usage)"] = lbl
        out[f"채널{ch}_온도(ch{ch}_temp)"] = used["T"].values
        out[f"채널{ch}_최저허용(ch{ch}_min_temp)"] = used["lower"].values
        out[f"채널{ch}_최고허용(ch{ch}_max_temp)"] = used["upper"].values
    o1 = out_flag(out.iloc[:, 4].values, out.iloc[:, 5].values, out.iloc[:, 6].values)
    o2 = out_flag(out.iloc[:, 8].values, out.iloc[:, 9].values, out.iloc[:, 10].values)
    # 위밋 규칙(행 단위): 한 칸이라도 센서 이상값이면 '이상', 아니면 한 칸이라도 범위 밖이면 '이탈'(v2.4 품질 층에서 이상값이 생김)
    from coldeye.core.excursion import sensor_error
    e1 = sensor_error(out.iloc[:, 4].values) & pd.notna(out.iloc[:, 4].values)
    e2 = sensor_error(out.iloc[:, 8].values) & pd.notna(out.iloc[:, 8].values)
    out["온도상태(temp_status)"] = np.where(e1 | e2, "이상", np.where(o1 | o2, "이탈", "정상"))
    out.to_csv(path, index=False, encoding="utf-8-sig")
    return out


def real_gap_pool(L, train_frac=0.6):
    """실데이터 학습 구간의 공백 길이(분, 2분 넘는 기록 간격 − 1)."""
    trips = np.sort(L.vid.unique()); train = set(trips[: int(len(trips) * train_frac)])
    out = []
    for (_v, _c), g in L[L.vid.isin(train)].groupby(["vid", "ch"], sort=False):
        dt = np.diff(g.t_min.to_numpy())
        out += list(dt[dt > 2.0] - 1.0)
    return np.array(out)


def cycle_estimate(T, hyst=0.3, max_up_rate=0.6):
    """(v2.7 수정) 톱니 구간 단위 추정: 1분 기록을 0.3℃ 넘게 꺾이는 지점으로 오름·내림 구간으로 나눈다.
    켜짐 비율 = 내림 구간 시간 비율, 꺼짐 상승 속도 = 오름 구간(상승폭/시간)의 중앙값. 분당 0.6℃ 넘는 오름(문 열림 급상승)은 뺀다.
    처음 쓴 방식(1분 변화의 오름·내림 평균)은 0.1℃ 눈금 잡음만 있어도 0.507이 나와 0.5 쪽으로 끌렸고, 문 급상승이 섞여
    냉동 꺼짐 상승을 3배(0.89 대 0.30℃/분) 부풀렸다. 이 방식은 켜짐 비율·상승 속도를 아는 인공 톱니(켜짐 0.2~0.65, 주기 8~20분,
    잡음 0.05℃)에서 켜짐 비율 ±0.06, 상승 속도 ±15% 안으로 맞고, 순수 잡음에서는 값을 내지 않는다. 반환 (켜짐 비율, 상승 속도) 또는 None."""
    s = np.asarray(T, float)
    s = s[np.isfinite(s)]
    if len(s) < 20:
        return None
    ext, direc = [0], 0
    for k in range(1, len(s)):
        if direc != -1 and s[k] < s[ext[-1]] - hyst:
            ext.append(k); direc = -1
        elif direc != 1 and s[k] > s[ext[-1]] + hyst:
            ext.append(k); direc = 1
        elif (direc == 1 and s[k] > s[ext[-1]]) or (direc == -1 and s[k] < s[ext[-1]]):
            ext[-1] = k
    seg = [(ext[i + 1] - ext[i], s[ext[i + 1]] - s[ext[i]]) for i in range(len(ext) - 1)]
    up = [(d, a) for d, a in seg if a > 0 and d > 0 and a / d <= max_up_rate]
    jump = [j for j, (d, a) in enumerate(seg) if a > 0 and d > 0 and a / d > max_up_rate]
    after_jump = {j + 1 for j in jump}                      # 점검(v2.7 독립): 문 급상승 뒤 회복 내림은 냉동기 켜짐 시간이 아니다
    dn = [(d, a) for j, (d, a) in enumerate(seg) if a < 0 and d > 0 and j not in after_jump]
    if len(up) < 3 or len(dn) < 3:
        return None
    tu, td = sum(d for d, _ in up), sum(d for d, _ in dn)
    return float(td / (tu + td)), float(np.median([a / d for d, a in up]))


def real_cycles(L, runs, train_set, skip_min=20, own_set=None):
    """(v2.7) 실데이터 냉각 사이클: 채널 운행마다 켜짐 비율(= 부하/능력)과 꺼짐 상승 속도 r_up(℃/분, = 부하/(공기+내벽 열용량))을
    cycle_estimate(톱니 구간 단위)로 잰다. 예냉(처음 skip_min분)은 뺀다. 학습 구간 '이탈 없음' 중앙값: 냉장 0.48·0.25, 냉동 0.69·0.43.
    학습 구간만 쓴다. 차량별 값(cycle_ch)은 '이탈 없음·가끔 이탈' 채널, 분포(cycle_pool)는 '이탈 없음' 채널에서."""
    ok_ch = runs[runs.vid.isin(set(train_set) | set(own_set or ())) & runs.cls.isin(["clean", "episodic"])]
    keys = set(zip(ok_ch.vid.astype(int), ok_ch.ch.astype(int)))
    clean = set(zip(ok_ch.vid[ok_ch.cls == "clean"].astype(int), ok_ch.ch[ok_ch.cls == "clean"].astype(int)))
    Lx = L[L.vid.isin(ok_ch.vid.unique()) & L["T"].notna() & (L["T"].abs() < 100)]
    if "missing" in Lx:
        Lx = Lx[~Lx.missing.astype(bool)]
    cyc, pool = {}, {"chilled": [], "frozen": []}
    for (v, ch), g in Lx.sort_values(["vid", "ch", "t_min"]).groupby(["vid", "ch"], sort=False):
        k = (int(v), int(ch))
        if k not in keys:
            continue
        T = g["T"].to_numpy(float)[skip_min:]
        if len(T) < 50:
            continue
        val = cycle_estimate(T)
        if val is None:
            continue
        cyc[k] = val
        if k in clean and g.kind.iat[0] in pool and int(v) in train_set:
            pool[g.kind.iat[0]].append(val)
    return cyc, {kk: np.array(vv) for kk, vv in pool.items()}


def real_targets(runs):
    """실데이터에서 칸 종류별 보정 목표: 상한까지 여유 분포(이탈 없음·가끔 이탈 채널 운행)와 설정 문제 4유형 비율."""
    typ = np.where(runs.cls == "chronic", runs.chronic_type, runs.cls)
    pool, kr = {}, {}
    for k in ("chilled", "frozen"):
        m = (runs.kind == k).values
        ok = m & np.isin(runs.cls, ["clean", "episodic"])
        pool[k] = (runs.upper - runs.T_med).values[ok]
        pool[k] = pool[k][np.isfinite(pool[k])]
        kr[k] = {t: float((typ[m] == t).mean()) for t in ("mode_mismatch", "setpoint_high", "too_cold", "no_cooling")}
    return dict(margin_pool=pool, kind_rates=kr)


def run(n=1500, seed=0, mode="enriched", agg="first", weather="auto", out_dir=None, L=None, runs=None, W=None, rate_override=None,
        policy=POLICY):
    """가상데이터를 만든다. L·runs(실데이터 long·채널 운행)와 W(외기)를 주지 않으면 기본 위치에서 읽는다."""
    from coldeye.real.data import channel_runs, read_raw, to_long
    if L is None:
        from coldeye.paths import raw_csv
        L = to_long(read_raw(raw_csv()))
    if runs is None:
        runs = channel_runs(L)
    if W is None:
        if weather == "overseas":
            from 이도겸.synth.weather import get_overseas
            W = get_overseas()
        else:
            W = get_hourly(weather)
    rng = np.random.default_rng(seed)
    _r26 = dict(RATES_V26.get(mode, {})) if policy in ("v2.6", "v2.7") else {}
    if policy == "v2.7":
        _r26.update(RATES_V27.get(mode, {}))
    bg_all_ = (rate_override or {}).get("bg_all", _r26.get("bg_all", False))
    bg_split_ = (rate_override or {}).get("bg_split", "train") if policy == "v2.7" else "train"
    bgs = backgrounds(L, runs, policy=policy, bg_all=bool(bg_all_), split=bg_split_)
    if not bgs:
        raise RuntimeError("배경 후보 운행이 없습니다")
    rates = dict(RATES[mode])
    if policy != "v1":
        rates.update(RATES_V2[mode])            # v2와 v2.2가 같이 쓴다
    if policy in ("v2.4", "v2.5", "v2.6", "v2.7"):
        rates.update(RATES_V24[mode])
    if policy in ("v2.5", "v2.6", "v2.7"):
        rates.update(RATES_V25[mode])
    if policy in ("v2.6", "v2.7"):
        rates.update(RATES_V26[mode])
    if policy == "v2.7":
        rates.update(RATES_V27[mode])
    trips_all_ = np.sort(L.vid.unique()); train_set_ = set(trips_all_[: int(len(trips_all_) * 0.6)])
    if policy in ("v2.6", "v2.7"):
        typ_ = np.where(runs.cls == "chronic", "상시:" + runs.chronic_type.astype(str), runs.cls.astype(str))
        rates["bg_cls"] = dict(zip(zip(runs.vid.astype(int), runs.ch.astype(int)), typ_))
    if policy == "v2.7":
        rates["cycle_ch"], rates["cycle_pool"] = real_cycles(L, runs, train_set_, own_set=set(bgs))   # 차량별 값 = 그 배경 운행 자신(시험용 세트도), 분포 = 학습 구간
        rates["_trip_base"] = {"train": TRIP_BASE, "val": 950000, "eval": 970000}.get(bg_split_, TRIP_BASE)
    # 점검(2차): v2.5는 설정 문제 4유형 비율을 학습 구간(앞 60%)에서만 잰다(전체에서 재면 평가 구간이 샌다)
    rates.update(real_targets(runs[runs.vid.isin(train_set_)] if policy in ("v2.5", "v2.6", "v2.7") else runs))
    if policy in ("v2.4", "v2.5", "v2.6", "v2.7") and rate_override:          # 배율 같은 v2.4 설정을 시험할 때 덮어쓰기가 아래 계산보다 먼저 적용되게
        rates.update({k: v for k, v in rate_override.items() if k in RATES_V24[mode] or k in RATES_V25[mode] or k in RATES_V26.get(mode, {}) or k in RATES_V27.get(mode, {})})
    if policy in ("v2.4", "v2.5", "v2.6", "v2.7"):
        for k in rates.get("kind_rates", {}):
            kr = dict(rates["kind_rates"][k]); kr["no_cooling"] = kr.get("no_cooling", 0.0) * rates.get("no_cooling_scale", 1.0)
            kr = {t: v * rates.get("setting_scale", 1.0) for t, v in kr.items()}   # 상시 이탈 유형이 모두 실제의 70~85%(설정 문제 배율)
            rates["kind_rates"][k] = kr
        if "artifacts" not in rates:      # 칸 종류별로 잰다(센서 이상값 비율이 냉장·냉동에서 다르다)
            from 이도겸.synth import artifacts as af
            trips_ = np.sort(L.vid.unique()); tr_ = set(trips_[: int(len(trips_) * 0.6)])
            rates["artifacts"] = {k: af.fit_artifacts(L[L.kind == k], tr_) for k in ("chilled", "frozen")}
        months = rates.get("season_months")
        if months and W.time.dt.month.isin(list(months)).any():     # 그 달 외기가 없으면(시험용 가짜 외기 등) 거르지 않는다
            W = W[W.time.dt.month.isin(list(months))]
    if policy in ("v2.3", "v2.4", "v2.5", "v2.6", "v2.7"):
        if "gap_pool" not in rates:
            rates["gap_pool"] = real_gap_pool(L)
        # v2.3: 3절점(공기·내벽·화물). v2.1·v2.2의 공기-화물 100~400 W/K는 문 개방 뒤 회복은 맞췄지만 냉동기 정지 때 상승이
        #  실측의 절반이었다(냉동 외기 30℃·40분 +3.7℃, 14톤 실측 +5℃/38분 — 1톤은 더 빠름). 내벽 절점(60~150 kJ/K, 공기-벽 150~400 W/K)을
        #  두면 정지 40분 +5.8℃(냉장 +3.0℃). 냉각기 근처 센서는 토출 냉기를 섞어 읽는다(physics.discharge_mix).
        rates["g_ac_w_k"] = (20.0, 60.0)       # v2.3은 내벽 절점이 빠른 열 흡수를 맡으므로 공기-화물은 v1 값으로
        if rate_override and "g_ac_w_k" in rate_override:
            rates["g_ac_w_k"] = rate_override["g_ac_w_k"]
    if rate_override:
        rates.update(rate_override)
    by_vid = dict(tuple(L[L.vid.isin(bgs)].groupby("vid")))
    # 운영대 불일치용 기증 채널 운행: 학습 구간의 안정 제어 '이탈 없음·가끔 이탈' 채널(칸 종류별, 2시간 이상)
    donors = {}
    if policy != "v1":
        trips = np.sort(L.vid.unique()); train = set(trips[: int(len(trips) * 0.6)])
        if policy == "v2.7" and bg_split_ != "train":
            # 점검(v2.7 독립): 시험용 세트의 운영대 불일치가 학습 구간 채널을 빌려 써 작은 누출이 있었다 → 같은 구간 채널에서
            n_ = len(trips)
            train = set(trips[int(n_ * 0.6): int(n_ * 0.8)]) if bg_split_ == "val" else set(trips[int(n_ * 0.8):])
        ok = (runs.cls.isin(["clean", "episodic"]) & runs.stable.astype(bool) & (runs.prep_run == "") & (runs.n_valid >= 120)
              & ~runs.label_mismatch.astype(bool) & runs.vid.isin(train))
        keys = set(map(tuple, runs.loc[ok, ["vid", "ch"]].values))
        for (v, ch), g in L[L.vid.isin({k[0] for k in keys})].groupby(["vid", "ch"]):
            if (v, ch) in keys:
                donors.setdefault(g.kind.iat[0], []).append(g["T"].to_numpy(float))
    sites = sorted(W.site.unique())
    # 배경을 실데이터 운행 구성(채널 배치: 냉장만 / 냉동만 / 냉장+냉동 / 같은 칸 2점)과 같은 비율로 뽑는다(보정 2차).
    lay = lambda g: "|".join(sorted(f"{c}:{k}" for c, k in g.groupby("ch").kind.first().items()))
    real_lay = (L[L.vid.isin(train_set_)] if policy in ("v2.5", "v2.6", "v2.7") else L).groupby("vid").apply(lay).value_counts(normalize=True)   # v2.5: 학습 구간만
    bg_lay = pd.Series({v: lay(g) for v, g in by_vid.items()})
    w = bg_lay.map(real_lay).fillna(0) / bg_lay.map(bg_lay.value_counts())
    w = (w / w.sum()).reindex(bgs).fillna(0).values if w.sum() > 0 else None
    Ls, E, T = [], [], []
    if policy == "v1":
        pick = None                                  # v1 재현: 운행마다 그때그때 뽑는다(난수 순서 유지)
    else:
        # v2: 배경 재사용 최소화. 후보가 n개 이상이면 한 번씩만, 모자라면 한 바퀴씩 돌린다(층 비율은 w로 유지)
        pick = []
        while len(pick) < n:
            k = min(n - len(pick), int(np.sum(w > 0)) if w is not None else len(bgs))
            pick += list(rng.choice(len(bgs), size=k, replace=False, p=w))
    used, C, CX = [], [], []
    rates["_seed"] = seed
    for i in range(n):
        j = rng.choice(len(bgs), p=w) if pick is None else pick[i]
        used.append(j)
        bg = by_vid[bgs[j]]
        G, ev, info = make_trip(i, bg, rng, W, sites, rates, agg, donors, policy)
        ctx = info.pop("_ctx", None)
        cxt = info.pop("_context", None)
        if cxt is not None:
            CX.append(cxt)
        if ctx is not None:                                   # v2.2 화물 층(센서 신호와 다른 난수 → 센서 데이터는 그대로)
            from 이도겸.synth import cargo
            C += cargo.simulate_trip(G, ctx, np.random.default_rng([seed, i, 9]))
        Ls.append(G); E += ev; T.append(info)
    pick = used
    S = pd.concat(Ls, ignore_index=True)
    Tlab = S["T_clean"].where(S["T_clean"].notna(), S["T"]) if "T_clean" in S else S["T"]     # v2.4: 정답은 품질 층 넣기 전 온도로
    S["out"] = out_flag(Tlab.values, S.lower.values, S.upper.values) & Tlab.notna()
    S["missing"] = S["T"].isna()
    E = outcomes(S, pd.DataFrame(E), no_record_unscored=(policy in ("v2.5", "v2.6", "v2.7")), v27=(policy == "v2.7"))
    T = pd.DataFrame(T)
    meta = dict(version=VERSION if policy != "v1" else "synth-v1.1 규칙(policy=v1)", policy=policy, n=n, seed=seed, mode=mode, agg=agg,
                n_backgrounds=len(bgs), n_backgrounds_used=int(len(set(pick))), max_reuse=int(pd.Series(pick).value_counts().max()),
                n_donors={k: len(v) for k, v in donors.items()},
                rates={k: v for k, v in rates.items() if k not in ('margin_pool', 'gap_pool', 'artifacts', 'bg_cls', 'cycle_ch', 'cycle_pool')}, n_gap_pool=int(len(rates.get('gap_pool', []))),
                door_eff_median=ph.DOOR_EFF_MED,
                weather_source=sorted(W.source.unique().tolist()), weather_period=[str(W.time.min()), str(W.time.max())],
                sites=sites, dt_s=DT)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        to_wemeet_csv(S, os.path.join(out_dir, "synthetic_trips.csv"))
        E.to_csv(os.path.join(out_dir, "events.csv"), index=False, encoding="utf-8-sig")
        if "arrival_min" in S:   # v2.3 백필 기록의 도착 시각(위밋 형식 CSV에는 없는 정보 — 평가 전용)
            bf = S[S.arrival_min > S.t_min + 1e-9][["vid", "ch", "t_min", "arrival_min"]]
            bf.rename(columns={"vid": "trip"}).to_csv(os.path.join(out_dir, "arrivals.csv"), index=False, encoding="utf-8-sig")
        if CX:   # 상황 정보(분 단위): 정차·문·냉동기 상태·외기·배송 순번 등. 위밋 형식 CSV와 같은 (운행, 분)으로 잇는다
            pd.concat(CX, ignore_index=True).to_csv(os.path.join(out_dir, "context.csv"), index=False, encoding="utf-8-sig")
        T.to_csv(os.path.join(out_dir, "trips.csv"), index=False, encoding="utf-8-sig")
        W.groupby(["site", "source"]).time.agg(["min", "max", "size"]).to_csv(os.path.join(out_dir, "weather_used.csv"), encoding="utf-8-sig")
        json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if C:
            from 이도겸.synth import cargo
            Cd = pd.DataFrame(C)
            Cd.to_csv(os.path.join(out_dir, "cargo.csv"), index=False, encoding="utf-8-sig")
            head, tabs = cargo.summarize(Cd)
            with open(os.path.join(out_dir, "cargo_summary.txt"), "w", encoding="utf-8") as f:
                f.write("[화물 층: 위치를 반영한 손실 vs 센서만 본 손실(같은 상자)]\n" + json.dumps(head, ensure_ascii=False) + "\n")
                for k, v in tabs.items():
                    f.write(f"\n[{k}]\n" + v.to_string(index=False) + "\n")
            meta["cargo"] = head
    return S, E, T, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="enriched", choices=list(RATES)); ap.add_argument("--agg", default="first", choices=["first", "mean", "max"])
    ap.add_argument("--weather", default="auto", choices=["auto", "kma", "datagokr", "openmeteo", "overseas"],
                    help="overseas = 싱가포르·호치민·하노이·타이베이 외기(열대 스트레스 시험, 배경은 한국 기록)")
    ap.add_argument("--out", default=None); ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--policy", default=POLICY, choices=["v1", "v2", "v2.2", "v2.3", "v2.4", "v2.5", "v2.6", "v2.7"], help="v1 = v1.1 재현, v2 = v2.1, v2.2, v2.3, v2.4 = 분포 보정·품질 층, v2.5 = v2.4 + 조사 인사이트(기본)")
    a = ap.parse_args(argv)
    out = a.out or f"out/synth/{a.policy}_{a.mode}_{a.agg}_s{a.seed}"
    from coldeye.paths import raw_csv
    from coldeye.real.data import channel_runs, read_raw, to_long
    L = to_long(read_raw(raw_csv())); runs = channel_runs(L)
    S, E, T, meta = run(a.n, a.seed, a.mode, a.agg, a.weather, out, L, runs, policy=a.policy)
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    print(E.groupby("type").agg(n=("event_id", "size"), caused_out=("caused_out", "mean")).round(3).to_string())
    if not a.no_validate:
        from 이도겸.synth.validate import validate
        validate(L, runs, S, E, T, out)


if __name__ == "__main__":
    main()
