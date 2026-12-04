"""구간별 도로 위험 배수 (2026-11-30, 사전 등록 변경 13-2) — 공공데이터 사고 기록·결빙 다발 지점으로 '어느 길이 더 위험한가'.

자료(hazard_fetch): data_public/safemap_accidents_2024.csv(생활안전지도 IF_0093, 2024 사고 건별 위치), koroad_freezing.csv(결빙 교통사고 다발지역, 2021~2023),
  safemap_icy_sections.csv(생활안전지도 IF_0103 상습결빙구간, 있으면 결빙 지점에 합침).
구간 i→j(출발지·배송지 좌표 사이 직선, 250 m 간격 점):
  사고 수 n_ij = 그 선 150 m 안의 사고 건수(중복 없이), 길이 L_ij(km)
  사고 배수 h_ij = (n_ij + ρ·k0) / (ρ·(L_ij + k0))  — ρ = 보정 표본 구간의 km당 사고 수(calib_road), k0 = 2 km 만큼 평균 쪽으로 당김(짧은 구간 잡음 줄이기),
                  0.3~5로 자름. 평균 구간이면 1.
  결빙 지점 수 c_ij = 그 선 300 m 안의 결빙 다발 지점 수(연도 중복 지점은 하나로)
한계: 실제 도로가 아니라 직선 위의 점으로 센다. 그래서 15 km 넘는 구간은 쓰지 않는다(배수 1·결빙 0, ρ 계산에서도 뺀다 — 직선이 실제 고속도로와 달라 틀린 정보가 되므로).
자료가 없으면 모든 배수 1(= v3 첫 판과 같음).
"""
import os

import numpy as np
import pandas as pd

from 이도겸.routesim.vehicles import ROOT

D_PUB = os.path.join(ROOT, "data_public")
R_ACC, R_ICY, STEP, K0 = 0.15, 0.30, 0.25, 2.0          # km
L_MAX = 15.0       # 직선 근사를 믿는 구간 길이(km). 이보다 긴 구간(대개 고속·국도)은 직선이 실제 길과 달라 '정보 없음'(배수 1, 결빙 0)으로 둔다
LAT0 = 36.5
KX, KY = 111.32 * np.cos(np.radians(LAT0)), 110.57        # 경위도 → km(지역 평면 근사)
_S = {}


def _load():
    if "acc" not in _S:
        from scipy.spatial import cKDTree
        pa, pf = os.path.join(D_PUB, "safemap_accidents_2024.csv"), os.path.join(D_PUB, "koroad_freezing.csv")
        if os.path.exists(pa):
            A = pd.read_csv(pa, usecols=["lon", "lat"])
            _S["acc"] = cKDTree(np.c_[A.lon.to_numpy() * KX, A.lat.to_numpy() * KY])
        else:
            _S["acc"] = None
        pi = os.path.join(D_PUB, "safemap_icy_sections.csv")
        parts = [pd.read_csv(f)[["lon", "lat"]] for f in (pf, pi) if os.path.exists(f)]      # 결빙 다발지(도로교통공단) + 상습결빙구간(행정안전부)
        F = pd.concat(parts).round(4).drop_duplicates() if parts else pd.DataFrame(columns=["lon", "lat"])
        F = F[F.lon.between(124, 132) & F.lat.between(33, 39)]
        _S["icy"] = cKDTree(np.c_[F.lon.to_numpy() * KX, F.lat.to_numpy() * KY]) if len(F) else None
    return _S["acc"], _S["icy"]


def available():
    return _load()[0] is not None


def arc_counts(coords):
    """coords: [(lat, lon), ...] → (사고 수 n, 길이 L km, 결빙 지점 수 c) 행렬."""
    acc, icy = _load()
    P = np.array([(lon * KX, lat * KY) for lat, lon in coords])
    m = len(P)
    N = np.zeros((m, m)); Lk = np.zeros((m, m)); C = np.zeros((m, m))
    if acc is None:
        return N, Lk, C
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            a, b = P[i], P[j]
            L = float(np.hypot(*(b - a))); Lk[i, j] = L
            if L > L_MAX:                                # 긴 구간: 정보 없음(N 은 NaN 표시 → 배수 1)
                N[i, j] = np.nan; continue
            k = max(int(np.ceil(L / STEP)), 1)
            pts = a + (b - a) * (np.arange(k + 1) / k)[:, None]
            hit = set()
            for lst in acc.query_ball_point(pts, R_ACC):
                hit.update(lst)
            N[i, j] = len(hit)
            if icy is not None:
                hi = set()
                for lst in icy.query_ball_point(pts, R_ICY):
                    hi.update(lst)
                C[i, j] = len(hi)
    return N, Lk, C


def arc_matrices(coords, rho):
    """→ (사고 배수 h, 결빙 지점 수 c). rho = km당 사고 수 기준(calib_road). 자료가 없으면 (1, 0)."""
    N, Lk, C = arc_counts(coords)
    if not available() or not rho:
        return np.ones_like(N), np.zeros_like(N)
    return haz_from(N, Lk, rho), C


def haz_leg(n, L, rho):
    """구간 하나의 배수(n 이 NaN = 긴 구간 → 1)."""
    if n is None or not np.isfinite(n):
        return 1.0
    return float(np.clip((n + rho * K0) / (rho * (L + K0)), 0.3, 5.0))


def haz_from(N, Lk, rho):
    """사고 수·길이 행렬 → 배수 행렬(긴 구간 NaN 은 1, 대각 1)."""
    H = (np.nan_to_num(N) + rho * K0) / (rho * (Lk + K0))
    H = np.where(np.isnan(N), 1.0, np.clip(H, 0.3, 5.0))
    np.fill_diagonal(H, 1.0)
    return H
