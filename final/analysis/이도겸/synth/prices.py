"""품목별 상자 단가 가정과 손실 금액 (2026-11-28, v2.7). 손실 금액 시나리오(과제 최종 결과물 ②)용.

화물 층(cargo.csv)의 손실 비율(loss_zone: 0·할인 0.2·전손 1)에 상자 단가를 곱한다. 단가는 공개 도매가 기준의 '가정'이고
낮음·중간·높음 세 값으로 말한다(조사노트 O_품목단가_2026-11-28.md). 도매시장 경락가 기반 품목(엽채·과채)은 실제 납품가보다 낮다
(손질·운송 마진 20~40%, 추정). 축산은 부위에 따라 상자 값이 10배까지 다르다. 조리·냉동식품 공급가와 축산·가공품 상자 무게는 추정.
"""
import numpy as np
import pandas as pd

# 품목: (상자 기준, 낮음, 중간, 높음) 원/상자
PRICE = {
    "엽채류": ("4kg 상자(가락시장 표준)", 10_000, 17_000, 35_000),
    "국산 과채·근채": ("경락 상자(무 20kg·오이 50개·대파 10kg 등)", 12_000, 25_000, 45_000),
    "우유": ("200mL×24 / 1L×10", 11_500, 20_000, 27_000),
    "가금육": ("10kg 박스(추정)", 50_000, 65_000, 80_000),
    "진공 적색육": ("15kg 박스(추정)", 105_000, 255_000, 420_000),
    "조리식품": ("도시락 10~12개(추정)", 25_000, 35_000, 54_000),
    "냉동식품": ("10kg 박스(추정)", 45_000, 70_000, 100_000),
    "냉동식품(혼적)": ("10kg 박스(추정)", 45_000, 70_000, 100_000),
}
LEVELS = {"낮음": 1, "중간": 2, "높음": 3}


def add_amounts(C, loss_col="loss_zone"):
    """cargo.csv 표에 상자 단가와 손실 금액(낮음·중간·높음) 열을 붙인다. 손실 비율이 빈 값(판단 불가)이면 금액도 빈 값."""
    C = C.copy()
    for name, k in LEVELS.items():
        price = C["item"].map({it: v[k] for it, v in PRICE.items()})
        C[f"단가_{name}"] = price
        C[f"손실금액_{name}"] = C[loss_col] * price
    return C


def summarize(C, by=("route",), exclude_chronic=True):
    """손실 금액 요약: 운행당·상자당 손실 금액(중간)과 범위. exclude_chronic=True면 배경이 상시 이탈인 채널(원데이터 이상 운행 포함)을 뺀 값도 낸다."""
    C = add_amounts(C)
    out = {}
    sets = {"전체": C}
    if exclude_chronic and "bg_class" in C:
        sets["상시 이탈 배경 제외"] = C[~C.bg_class.fillna("").astype(str).str.startswith("상시")]
    for nm, D in sets.items():
        g = D.groupby(list(by)).agg(상자=("item", "size"), 운행=("trip", "nunique"),
                                    손실금액_낮음=("손실금액_낮음", "sum"), 손실금액_중간=("손실금액_중간", "sum"), 손실금액_높음=("손실금액_높음", "sum"))
        for k in ("낮음", "중간", "높음"):
            g[f"운행당_{k}"] = (g[f"손실금액_{k}"] / g["운행"]).round(0)
        out[nm] = g
    return out
