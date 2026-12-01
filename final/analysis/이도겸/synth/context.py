"""상황 정보(분 단위) — GPS·배송 과정 변수를 모델 입력으로 쓰기 위한 가상데이터 부속 파일(2026-11-27).

위밋 실데이터에는 온도만 있다(위치·시간·차량 정보는 법무 검토로 제공 불가, 11-24). 그러나 콜드아이 안에는 1초 위치가,
루티에는 배차·도착 예정 시각이 있다. 그래서 알고리즘은 '온도만'(실데이터 적용)과 '온도 + 상황 정보'(위밋 내부에서 켤 수 있는
선택 입력)를 함께 설계하고, 상황 정보의 값어치(정보 가치)는 가상데이터로 잰다.

생성기 v2.4가 온도를 만들 때 쓴 일정·상태를 분 단위로 내보낸다(온도 데이터는 바뀌지 않는다: 속도만 별도 난수).
열(운행 × 분, context.csv)
  trip, t_min                운행번호, 경과(분)
  hour                       출발 시각 + 경과의 시(0~23, 현지)
  stopped, stop_kind         정차 중 여부, 정차 종류(배송지 / 센터 대기 / 휴게(법정, v2.5) / 휴게·시동 끔)
  speed_kmh                  속도(가상: 주행 중 배송 유형별 평균 ± AR(1), 정차 0)
  door                       문 열림 정도(0 닫힘, 0.5 측문, 1 후문)
  ch{1,2}_unit               칸별 냉동기 상태: 정상 / 공회전(냉각 약함, v2.5) / 하역 중 꺼짐 / 정차 중 정지 / 제상 / 고장 / 성능 저하 / 냉각 안 됨
  t_amb                      외기(℃)
  drop_no, drops_left        지금까지 끝난 배송지 수, 남은 배송지 수
  min_to_end                 운행 끝까지 남은 분(도착 예정 시각의 대리값)
  context_known              1 = 상황 정보가 온도와 맞음, 0 = 배경 실제 운행에 원래 있던 이탈 앞뒤 10분
                             (그 시간대의 실제 정차·문 개방은 모른다 → 모델은 이 구간을 상황 정보 없이 학습)
정차는 물리 계산에 실제로 넣은 정차만 쓴다(문 개방은 항상 정차 안에서 일어난다 → 온도와 상황 정보가 서로 맞는다).
"""
import numpy as np
import pandas as pd

# 상황 정보 입력 묶음(출처별). 모델 실험은 ① 온도만 → ② + GPS·배차 → ③ + 문 센서 순으로 쌓아 단계마다 늘어난 성능을 그 데이터의 값어치로 본다.
#  UNIT_CONTROLLER(냉동기 상태)는 가상데이터에서 정답 라벨과 같은 상태에서 나오므로 입력으로 쓰지 않는다(넣으면 원인을 그대로 알려 줌).
#  context_known·stop_physics는 평가용 표시(입력 금지).
GPS_DISPATCH = ["stopped", "stop_kind", "speed_kmh", "hour", "drop_no", "drops_left", "eta_to_end", "t_amb"]   # 콜드아이 위치·루티 배차
DOOR_SENSOR = ["door"]                                       # 현재 없음(장착 가정). 하한 버전(real-rate)에서는 표시만 한 정차의 문이 '모름'(NaN)
UNIT_CONTROLLER = ["ch1_unit", "ch2_unit"]                   # 현재 없음, 실험 입력 금지
EVAL_ONLY = ["context_known", "stop_physics", "min_to_end"]    # min_to_end = 정확한 남은 시간(평가용, 입력은 eta_to_end)
TIERS = {"온도만": [], "GPS·배차": GPS_DISPATCH, "GPS·배차+문 센서": GPS_DISPATCH + DOOR_SENSOR}

SPEED = {"T6 3PL 간선": (65.0, 12.0)}          # 간선은 고속도로 비중이 큼(가정)
SPEED_DEFAULT = (28.0, 10.0)                  # 도심 배송(가정, 박상원 다중센서 38±12와 비교해 정체 반영)


def build(trip_id, t_min, t_s, dt, start, route, stops, doors, gaps_plan, comp_state, ch_comp, T_amb, masks, dur_min, rng, drops_all=None,
          stops_listed=None, doors_listed=None):
    """한 운행의 상황 정보 표. t_min: 기록이 있는 분(정렬된 고유값)."""
    m = np.asarray(t_min, float)
    k = np.clip((m * 60 / dt).astype(int), 0, len(t_s) - 1)
    n = len(m)
    stopped = np.zeros(n, bool); kind = np.full(n, "", object)
    for s, e, sk in stops:
        w = (m >= s) & (m < e)
        stopped |= w; kind[w] = {"drop": "배송지", "rest": "휴게(법정)"}.get(sk, "센터 대기")
    for s, e, kg, off in gaps_plan:
        if off:
            w = (m >= s) & (m < e)
            stopped |= w; kind[w & (kind == "")] = "휴게·시동 끔"
    phys = stopped.copy()                                   # v2.7: 이 정차의 문·냉동기 물리가 온도에 들어갔나
    if stops_listed is not None:
        # v2.7 하한 시험: 물리에 안 넣은 예정 정차도 GPS처럼 정차로 표시한다(문·냉동기 상태는 모름 → 문 NaN).
        #  배경 실운행의 실제 문 열림은 시각을 모르므로, 표시된 정차와 온도 반응이 실제보다 덜 맞는다 → 상황 정보 값어치의 하한
        for s, e, sk in stops_listed:
            w = (m >= s) & (m < e) & ~stopped
            stopped |= w; kind[w] = {"drop": "배송지", "rest": "휴게(법정)"}.get(sk, "센터 대기")
    door = np.zeros(n)
    for s, e, deg in list(doors) + list(doors_listed or []):     # v2.7: 표시만 한 정차도 문 일정은 있다(온도 반응만 없음)
        door[(m >= s) & (m < e)] = np.maximum(door[(m >= s) & (m < e)], deg)
    mu, sd = SPEED.get(route, SPEED_DEFAULT)
    v = np.empty(n); x = 0.0
    for i in range(n):
        x = 0.9 * x + rng.normal(0, sd * np.sqrt(1 - 0.81))
        v[i] = 0.0 if stopped[i] else float(np.clip(mu + x, 5, 100))
    # 점검(2차): 배송 순번은 화물 층과 같은 전체 배송지 일정으로 센다(물리에 넣은 정차만 세면 화물 층과 47%만 맞았다)
    drop_ends = np.sort([e for s, e in drops_all]) if drops_all is not None else np.sort([e for s, e, sk in stops if sk == "drop"])
    drop_no = np.searchsorted(drop_ends, m, side="right")
    out = pd.DataFrame(dict(trip=trip_id, t_min=m, hour=((pd.Timestamp(start).hour + pd.Timestamp(start).minute / 60 + m / 60) % 24).round(2),
                            stopped=stopped.astype(int), stop_kind=kind, speed_kmh=np.round(v, 1), door=door,
                            t_amb=np.round(T_amb[k], 1), drop_no=drop_no, drops_left=len(drop_ends) - drop_no,
                            min_to_end=np.round(np.maximum(dur_min - m, 0), 1)))
    if stops_listed is not None:
        # v2.7 구간 표시(구간별 리스크 분석용): 시간 구간 = 실데이터에서도 만들 수 있는 기준(운행 시작·끝 30분),
        #  운영 구간 = 상황 정보 기준(정차 종류 또는 주행)
        out["seg_time"] = np.where(m < 30.0, "출발 30분", np.where(m >= dur_min - 30.0, "도착 30분", "운송 중"))
        out["seg_ops"] = np.where(stopped, np.where(kind == "", "정차", kind), "주행")
        # 점검(v2.7 3차): min_to_end는 실제 운행 끝까지의 정확한 분이라 도착 예정 시각의 대리값으로 쓰면 값어치가 부풀려진다.
        #  배차 시스템의 도착 예정 오차를 넣은 eta_to_end를 GPS·배차 묶음에 쓴다(오차 크기는 가정: 남은 시간의 15% + 3분, 위밋 질문)
        rem = np.maximum(dur_min - m, 0.0)
        bias = rng.normal(0.0, 1.0)                                     # 운행마다 일정한 치우침(교통·하역 지연)
        out["eta_to_end"] = np.round(np.maximum(rem * (1 + 0.15 * bias) + rng.normal(0, 3.0, n), 0.0), 1)
    if stops_listed is not None:
        out["stop_physics"] = (phys | ~stopped).astype(int)        # 1 = 주행 중이거나 물리를 넣은 정차, 0 = 표시만 한 정차(평가용, 입력 금지)
    for ch, comp in ch_comp.items():
        st = comp_state.get(comp)
        lab = np.full(n, "정상", object)
        if st is not None:
            on, heat, cap, uoff_door, uoff_stop, setting = (st["on"][k], st["heat"][k], st["cap"][k], st["uoff_door"][k],
                                                            st["uoff_stop"][k], st["setting"])
            if "idle" in st:                                # v2.5: 정차 공회전(냉동기는 켜짐, 능력 낮음)
                lab[(st["idle"][k] < 0.999) & (on >= 0.5)] = "공회전(냉각 약함)"
            lab[cap < 0.999] = "성능 저하"
            lab[cap < 0.5] = "고장"
            lab[(on < 0.5) & uoff_stop] = "정차 중 정지"
            lab[(on < 0.5) & uoff_door] = "하역 중 꺼짐"
            lab[heat > 0] = "제상"
            if setting == "setting_no_cooling":
                lab[:] = "냉각 안 됨"
            if st.get("tamper") is not None:                  # 똑딱이: 냉동기는 꺼졌지만 기록은 정상처럼 보임(상황 정보에는 실제 상태)
                lab[st["tamper"][k]] = "꺼짐(기록 정상, 조작 의심)"
        out[f"ch{ch}_unit"] = lab
    known = np.ones(n, int)
    for ch, eps in masks.items():
        for s, e in eps:
            known[(m >= s - 10) & (m <= e + 10)] = 0
    out["context_known"] = known
    return out
