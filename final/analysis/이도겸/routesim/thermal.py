"""경로·배차 시뮬레이터 열 모델 (2026-11-29, 설계 3절).

synth.physics의 3절점 모델(공기·내벽·화물)을 그대로 쓰되, 냉동기 제어를 비례 제어 대신 **켜짐/꺼짐 온도조절(히스테리시스)**로 바꾼다.
실제 1분 기록의 톱니(켜짐 비율 d, 꺼짐 상승 속도 r, 톱니 폭 amp)를 차량 표본(vehicles.py)에서 받아 v2.7과 같은 식으로 보정한다.
  부하      load = r/60 × (C_a + C_w)                      [kW]  (꺼짐 초기에는 공기와 내벽이 같이 데워짐)
  단열      UA = load / (18℃ − T_sp)                        (기준 외기 18℃ = 8~11월 평균 17℃ + 일사, v2.7 REF_AMB)
  능력      Q_rated = load / d / 외기 감쇠(18℃)             상한 냉장 4 kW · 냉동 2.5 kW(1톤 제조사 성능표)
  조절      공기가 T_sp + amp/2 를 넘으면 켜고 T_sp − amp/2 아래면 끈다. 켜져 있으면 가능한 능력 전부로 냉각
  적재량    공기 쪽 유효 열용량 C_a × (1 + k·L(t)),  L = 남은 적재율(설계 D②, k 기준 0.6)
  겸용 칸   능력 공유(냉동칸 우선)는 run 단계에서 cap_mult로 넣는다
센서: 1차 지연(τ 1~3분) → 0.1℃ 눈금 → 1분 기록(첫 값). 흔들림은 표본의 noise로 더한다.
"""
import numpy as np

from 이도겸.synth import physics as ph

REF_AMB = 18.0
CAP_MAX = {"chilled": 8.0, "frozen": 5.0}      # 1~5톤 트럭 냉동기 범위(1톤 상한 4·2.5 kW로는 실측 톱니의 절반이 재현 안 됨, 설계 3-1 기록)


def make_box(v, rng, k_load=0.6):
    """차량 표본 v(행: kind, d, r, amp, T_med, lo, hi, noise) → (Box, 설정 T_sp, 톱니 폭)."""
    kind = v.kind
    box = ph.sample_box(kind, rng, g_ac_w_k=(100.0, 400.0))
    box.C_w = float(rng.uniform(60, 150)); box.G_aw = float(rng.uniform(150, 400)) / 1000.0
    T_sp = float(v.T_med)
    d = float(np.clip(v.d, 0.15, 0.9)); r = float(np.clip(v.r, 0.05, 1.0))
    load = r / 60.0 * (box.C_a + box.C_w)
    box.UA = load / max(REF_AMB - T_sp, 10.0)
    box.Q_rated = min(load / d / max(0.2, 1 - box.derate * (REF_AMB - 30.0)), CAP_MAX[kind])
    if kind == "frozen":
        box.cap_temp_k = 0.8 / 15.0
    band = float(np.clip(v.amp, 0.6, 6.0))
    box.k_load = k_load
    return box, T_sp, band


def simulate(box, drv, T_sp, band, load_frac=None, T_a0=None, T_c0=None, dt=10.0, on0=False, sp_off=None, heat_cap=0.0, heat_out=None):
    """공기·내벽·화물 온도(절대값)와 냉동기 켜짐 여부를 dt초 간격으로. drv = physics.Drivers.
    load_frac: 남은 적재율 배열(0~1, 없으면 1). heat_cap(kW, v3): 난방 모드면 공기가 톱니 아래 끝 − 0.5℃(예냉 중이면 낮춘 설정 기준) 밑으로 가면 데우고 설정에 닿으면 멈춘다
    (냉동기가 돌 때만, 냉방과 동시에 켜지지 않음). on 은 냉방만(센서 토출 보정용). heat_out(list)을 주면 난방 여부 배열을 붙인다. 반환 (T_a, T_c, on, F)."""
    heating = False
    HT = np.zeros(len(drv.t), bool)
    n = len(drv.t)
    T_a = np.empty(n); T_c = np.empty(n); ON = np.zeros(n, bool); FF = np.empty(n)
    a = T_sp if T_a0 is None else T_a0
    c = T_sp if T_c0 is None else T_c0
    w = a
    f = 0.0
    on = on0
    m_ref, dt_ref = ph.M_REF[box.kind], ph.DT_REF[box.kind]
    door_k = (0.5 if box.curtain else 1.0) * box.door_eff
    hi_t, lo_t = T_sp + band / 2.0, T_sp - band / 2.0
    kL = getattr(box, "k_load", 0.0)
    for k in range(n):
        T_a[k] = a; T_c[k] = c; FF[k] = f
        if drv.defrost_reset is not None and drv.defrost_reset[k]:
            f = 0.0
        amb = drv.T_amb[k]
        sol = amb + box.solar_gain * min(drv.solar[k], 1000.0) / 800.0
        q_leak = box.UA * (sol - w)
        q_door = 0.0
        if drv.door[k] > 0:
            m = m_ref * np.sqrt(max(abs(amb - a), 0.1) / dt_ref) * drv.door[k] * door_k
            q_door = m * ph.CP_AIR * (amb - a)
            latent = max(q_door, 0) * np.clip((drv.RH[k] - 30) / 100.0, 0, 0.6)
            f += latent * dt / 3600.0
        q_part = drv.part_ua[k] * (drv.T_other[k] - a)
        avail = box.Q_rated * max(0.2, 1 - box.derate * (amb - 30.0)) * drv.cap_mult[k] * max(0.3, 1 - box.kappa * f) * drv.unit_on[k]
        if box.cap_temp_k:
            avail *= min(2.0, max(1.0, 1 + box.cap_temp_k * (a - T_sp)))
        so = 0.0 if sp_off is None else sp_off[k]           # v2: 도착 전 예냉(설정을 잠깐 낮춤)
        if a > hi_t + so:
            on = True
        elif a < lo_t + so:
            on = False
        q_unit = avail if (on and drv.unit_on[k] > 0) else 0.0
        if heat_cap > 0:                                   # 검토 v3-1: 예냉으로 낮춘 설정(so)을 따른다. 시작 = 톱니 아래 끝 − 0.5℃(냉방 정지 직후 넘침으로 켜지지 않게 하는 데드밴드)
            if a < lo_t + so - 0.5:
                heating = True
            elif a >= T_sp + so:
                heating = False
            if heating and drv.unit_on[k] > 0 and not on:
                q_unit = -heat_cap * drv.cap_mult[k] * drv.unit_on[k]    # 검토 v3-11: 공회전·성능 저하·과적 능력 배수를 난방에도
                HT[k] = True
        ON[k] = q_unit > 0
        L = 1.0 if load_frac is None else load_frac[k]
        C_air = box.C_a * (1 + kL * L) / (1 + kL)        # 가득 실었을 때 C_a, 비면 1/(1+k)배
        q_ac = box.G_ac * (c - a) * (0.2 + 0.8 * L)       # 화물이 줄면 공기-화물 결합도 준다
        q_aw = box.G_aw * (w - a)
        a = a + dt * (q_aw + q_door + q_ac + drv.heat_kw[k] + q_part - q_unit) / C_air
        w = w + dt * (q_leak - q_aw) / box.C_w
        c = c + dt * (-q_ac) / max(box.C_c * max(L, 0.05), 1.0)
    if heat_out is not None:
        heat_out.append(HT)
    return T_a, T_c, ON, FF


def sensor(T_a, dt, rng, tau_min=(1.0, 3.0), noise=0.1, step=60.0, tau=None):
    """공기 온도 → 1분 기록: 1차 지연, 흔들림, 0.1℃ 눈금, 1분마다 첫 값. tau(분)를 주면 그 값을 쓴다."""
    tau = (rng.uniform(*tau_min) if tau is None else tau) * 60.0
    al = 1 - np.exp(-dt / tau)
    y = np.empty_like(T_a); s = T_a[0]
    for k in range(len(T_a)):
        s += (T_a[k] - s) * al
        y[k] = s
    idx = np.arange(0, len(T_a), int(step / dt))
    rec = y[idx] + rng.normal(0, noise * 0.6, len(idx))
    return np.round(rec, 1), idx * dt / 60.0


def quiet_drivers(minutes, T_amb=REF_AMB, dt=10.0):
    n = int(minutes * 60 / dt)
    z = np.zeros(n)
    return ph.Drivers(t=np.arange(n) * dt, T_amb=np.full(n, T_amb), RH=np.full(n, 70.0), solar=z.copy(), door=z.copy(),
                      unit_on=np.ones(n), cap_mult=np.ones(n), heat_kw=z.copy(), part_ua=z.copy(), T_other=z.copy())


def probe_air(Ta, on, box):
    """수정 3(설계 6-1): 냉각기 쪽 센서는 냉동기가 돌 때 토출 공기를 일부 읽는다.
    토출 온도차 ΔT = 능력 / (풍량 × 비열), 섞임 비율 s(차량 속성, 0 = 귀환 쪽 센서)."""
    s = getattr(box, "s_probe", 0.0)
    if s <= 0:
        return Ta
    return Ta - s * (box.Q_rated / (box.mdot * 1.006)) * on


def _measure(box, T_sp, band, tau, noise, seed, minutes=480):
    from 이도겸.synth.generate import cycle_estimate
    from 이도겸.routesim.vehicles import tooth_amp
    Ta, _, on, _ = simulate(box, quiet_drivers(minutes), T_sp, band, T_a0=T_sp, T_c0=T_sp)
    rec, _ = sensor(probe_air(Ta, on, box), 10.0, np.random.default_rng(seed), noise=noise, tau=tau)
    est = cycle_estimate(rec[20:])
    med = float(np.median(rec[20:]))
    return (None, None, tooth_amp(rec[20:]), med) if est is None else (est[0], est[1], tooth_amp(rec[20:]), med)


def calibrate(v, seed, k_load=0.6, iters=12, damp=0.6, tau_rng=(1.0, 3.0), p_probe_evap=0.6):
    """차량 표본 v를 센서 기록 기준으로 맞춘다(설계 3-1). 반환 (box, T_sp, band, tau, info)."""
    rng = np.random.default_rng(seed)
    kind = v.kind
    box = ph.sample_box(kind, rng, g_ac_w_k=(20.0, 100.0))   # 화물 결합: 100~400이면 꺼짐 상승이 실측보다 느려 톱니 재현 실패(설계 3-1)
    C_a, C_w = float(rng.uniform(30, 80)), float(rng.uniform(60, 150))
    d_t = float(np.clip(v.d, 0.15, 0.9)); r_t = float(np.clip(v.r, 0.05, 1.0)); amp_t = float(np.clip(v.amp, 0.4, 8.0))
    T_sp = float(v.T_med)
    der = max(0.2, 1 - box.derate * (REF_AMB - 30.0))
    # 능력 상한을 넘지 않는 열용량 상한: Q = r/60·C/d/der ≤ CAP
    c_max = CAP_MAX[kind] * d_t * der * 60.0 / r_t
    C = min(C_a + C_w, c_max)
    if C < 20:                                     # 물리적으로 너무 작은 열용량(1톤 공기+빠른 내벽 미만)이 필요하면 맞출 수 없다
        return None, T_sp, None, None, dict(ok=False, why="열용량 부족(능력 상한)")
    f = C / (C_a + C_w); box.C_a, box.C_w = C_a * f, C_w * f
    C_floor = max(20.0, 0.5 * C)
    box.G_aw = float(rng.uniform(400, 1000)) / 1000.0     # 수정 1(나): 팬 강제 대류(설계 6-1)
    load = r_t / 60.0 * C
    box.UA = load / max(REF_AMB - T_sp, 10.0)
    box.Q_rated = min(load / d_t / der, CAP_MAX[kind])
    if kind == "frozen":
        box.cap_temp_k = 0.8 / 15.0
    box.k_load = k_load
    pr = np.random.default_rng(seed + 13)                 # 수정 3: 센서 위치는 차량 속성(다른 난수 흐름이라 나머지 뽑기는 그대로)
    box.s_probe = float(pr.uniform(0.2, 0.6)) if (kind == "chilled" and pr.random() < p_probe_evap) else 0.0
    box.mdot = float(pr.uniform(0.6, 1.2))                # 냉각기 풍량 kg/s(1~5톤 트럭 냉동기 0.5~1 m³/s, 가정 A)
    tau = float(rng.uniform(*tau_rng)); band = amp_t * 2.0     # 수정 2: 센서 지연 범위는 calib_events 급상승 모양으로 고른다(설계 6-1)
    info = dict(ok=False)
    for it in range(iters):
        d, r, a, med = _measure(box, T_sp, band, tau, float(v.noise), seed + 7)
        off = float(v.T_med) - med                        # 보완 1: 센서 기록 중앙을 실측 조용한 구간 중앙에 맞춘다(냉각기 쪽 센서는 기록이 설정보다 낮다)
        if d is None or not np.isfinite(a):
            band = float(np.clip(band * 0.8, 0.3, 12.0)); continue      # 톱니가 안 잡힐 때 폭이 끝없이 커지던 버그 막음
        info = dict(d=d, r=r, amp=a, it=it, med_off=off, ok=abs(d - d_t) <= 0.06 and 0.85 <= r / r_t <= 1.15 and 0.8 <= a / amp_t <= 1.25)
        if (info["ok"] and abs(off) <= 0.3) or it == iters - 1:        # 검토 7: 마지막 반복 뒤에는 고치지 않는다(돌려주는 값 = 잰 값)
            break
        T_sp += off
        # 감쇠(damp 제곱)로 조금씩: 세 값을 한꺼번에 크게 고치면 서로 흔들려 수렴하지 않았다(첫 시도 통과 49~59%)
        band = float(np.clip(band * (amp_t / max(a, 0.05)) ** damp, 0.3, 12.0))
        box.Q_rated = float(min(box.Q_rated * np.clip(d / d_t, 0.5, 2.0) ** damp, CAP_MAX[kind]))
        scale = float(np.clip(r / r_t, 0.5, 2.0)) ** damp      # 상승이 빠르면 열용량을 키운다(부하는 그대로)
        if (box.C_a + box.C_w) * scale >= C_floor:
            box.C_a *= scale; box.C_w *= scale
        elif r / r_t < 0.85:                             # 열용량을 더 줄일 수 없으면 화물 결합을 줄인다(꺼짐 때 화물로 빠지는 열)
            box.G_ac = max(box.G_ac * 0.7, 0.005)
    info.update(d_t=d_t, r_t=r_t, amp_t=amp_t)
    return box, T_sp, band, tau, info
