"""위밋이 풀려는 문제 9개와 가상데이터 사건의 대응표 (2026-11-27 팀 결정, 이도겸/문제정의_가상데이터_2026-11-27.md).

번호 괄호 안은 통합 보고서 문제 목록 번호. 'real'은 실데이터로 답할 수 있는 정도(○ 가능 / △ 일부 / ✕ 불가).
"""

PROBLEMS = {
    "P1": dict(name="오경보(알림 과다)", src=1, real="○",
               q="상하차 문 개방·제상처럼 정상 운영에서 생기는 짧은 상승에 알림이 나가지 않게 할 수 있나",
               metric="정상 운영 사건 중 알림이 나간 비율, 운행 10시간당 알림 수",
               events=["door_open", "defrost", "idle_stop"]),
    "P2": dict(name="조기 발견", src=2, real="△",
               q="냉동기 정지·고장·성능 저하처럼 대응이 필요한 문제를 원인 시작 뒤 몇 분 안에, 이탈 전에 잡나",
               metric="원인 시작 → 첫 알림 시간, 이탈 시작 전 알림 비율, 포착률",
               events=["unit_off_stop", "failure", "degradation"]),
    "P3": dict(name="놓치는 하한 이탈(냉장 동결)", src=3, real="○",
               q="냉장 칸이 하한 아래로 내려가는 짧은 과냉을 놓치지 않나(현행은 같은 차 20분 억제에 가려짐)",
               metric="과냉 사건 포착률, 동결 손상 운행 수",
               events=["overcool"]),
    "P4": dict(name="설정 문제가 알림을 독차지", src=4, real="○",
               q="운행 내내 범위 밖인 설정 문제(운영대 불일치·냉각 안 됨·설정 높음·과냉 설정)를 운행당 한 번만 알리고 따로 분류하나",
               metric="설정 문제 채널 운행의 알림 수, 유형 분류 정확도",
               events=["setting_mode_mismatch", "setting_no_cooling", "setting_high", "setting_too_cold"]),
    "P5": dict(name="예냉 부족 출발", src=6, real="○",
               q="출발 때 상한보다 따뜻한 채널을 '식히는 중'과 '못 식히는 중'으로 가르나",
               metric="예냉 부족 운행 중 제때 범위에 못 들어온 운행의 포착률",
               events=["precool"]),
    "P6": dict(name="냉동기 예방정비", src=10, real="○",
               q="회복이 느려지는 차량(성능 저하)을 고장 전에 골라내나",
               metric="성능 저하 운행 선별 정확도(회복 속도 지표)",
               events=["degradation"]),
    "P7": dict(name="기록 조작·평탄값", src=11, real="○",
               q="물리적으로 불가능하게 변하지 않는 기록(조작 장치·센서 고착)을 잡나",
               metric="평탄 구간 탐지율, 정상 운행 오탐률",
               events=["tamper_flat", "tamper_offset", "sensor_drift", "tamper_unit_off"]),
    "P8": dict(name="운행별 판정·증빙", src=13, real="○",
               q="평균온도가 아니라 시간가중(제품온도·초과 노출)으로 운행마다 합격/주의/불합격을 내나",
               metric="운행 판정과 정답(가상 제품온도 기준 손실) 일치율",
               events=["*"]),
    "P9": dict(name="손실·회피 가능 손실", src=14, real="△",
               q="이탈이 품목별로 손실로 이어지는지, 알림 시점에 대응했다면 얼마를 피하는지",
               metric="품목별 손실 발생률·금액(하한·기본·상한), 알림 방식별 회피 가능 손실",
               events=["*"]),
}

# 사건 유형 → (원인 묶음, 관련 문제). 원인 묶음: 정상 운영 / 장비 / 운영 / 설정 / 데이터
EVENTS = {
    "door_open": ("정상 운영", ["P1", "P8", "P9"]),
    "defrost": ("정상 운영", ["P1", "P8"]),
    "unit_off_stop": ("운영", ["P2", "P8", "P9"]),
    "failure": ("장비", ["P2", "P8", "P9"]),
    "degradation": ("장비", ["P2", "P6", "P8", "P9"]),
    "precool": ("운영", ["P5", "P8", "P9"]),
    "overcool": ("장비", ["P3", "P8", "P9"]),
    "setting_mode_mismatch": ("설정", ["P4"]),
    "setting_no_cooling": ("설정", ["P4", "P9"]),
    "setting_high": ("설정", ["P4", "P9"]),
    "setting_too_cold": ("설정", ["P4", "P3", "P9"]),
    "tamper_flat": ("데이터", ["P7", "P8"]),
    "tamper_offset": ("데이터", ["P7", "P8"]),
    "data_gap": ("데이터", ["P8"]),
    "gap_backfill": ("데이터", ["P8"]),        # v2.3: 기록은 있지만 재연결 때 한꺼번에 도착(실시간 경보가 늦어짐)
    "sensor_error": ("데이터", ["P7", "P8"]),   # v2.4: 센서 이상값 구간(−4852 같은 값)
    "sensor_drift": ("데이터", ["P7", "P8"]),
    "tamper_unit_off": ("데이터", ["P7", "P2", "P8", "P9"]),   # v2.5: 냉동기를 끄고 기록은 정상처럼(똑딱이). 실제 온도는 오른다   # v2.5: 센서 치우침(느린 드리프트·계단 오프셋). 기록값만 치우치고 실제 온도는 그대로
    "idle_stop": ("정상 운영", ["P1", "P2"]),  # v2.5: 정차 공회전 중 냉동 능력 저하(엔진 직결식). 회복이 느려도 정상 운영
    # v2: 배경 실제 운행에 원래 있던 이탈. 원인을 모르므로 채점하지 않고(scored=False), 앞뒤 10분에는 사건을 주입하지 않는다
    "bg_episode": ("배경(원인 모름)", []),
}

# 알림이 나가야 하는 사건(대응 필요)과 나가지 않아야 하는 사건(정상 운영). 발표용 이름은 '추정' 표현을 쓴다(11-24 회의).
SHOULD_ALERT = {"unit_off_stop", "failure", "degradation", "precool", "overcool", "tamper_unit_off"}
SHOULD_NOT_ALERT = {"door_open", "defrost", "idle_stop"}
DISPLAY = {"door_open": "정차 중 열유입(문 개방 추정)", "defrost": "제상 추정", "unit_off_stop": "정차 중 냉동기 정지 추정",
           "failure": "냉동기 고장 추정", "degradation": "냉각 성능 저하 추정", "precool": "예냉 부족",
           "overcool": "냉장 과냉(칸막이 누설 추정)", "setting_mode_mismatch": "운영 온도대 불일치",
           "setting_no_cooling": "냉각 안 됨", "setting_high": "설정온도 높음", "setting_too_cold": "과냉 설정",
           "tamper_flat": "평탄값(조작·고착 의심)", "tamper_offset": "기록값 낮춤(오프셋 조작 의심)", "data_gap": "기록 공백", "gap_backfill": "기록 지연 도착(백필)", "sensor_error": "센서 이상값", "sensor_drift": "센서 치우침 추정", "tamper_unit_off": "냉동기 끔 + 기록 정상(똑딱이 의심)", "idle_stop": "정차 공회전(냉각 약함) 추정", "bg_episode": "실제 배경 이탈(원인 모름)"}
