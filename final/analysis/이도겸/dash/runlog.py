"""학습 기록을 대시보드가 읽는 형식으로 남긴다.

학습 코드에서 이렇게 쓴다.

    from 이도겸.dash.runlog import RunLogger
    log = RunLogger("gru_h30", config=dict(model="GRU", data="이도겸/data/v2.7/enriched", horizon_min=30, lr=1e-3))
    for ep in range(E):
        ...
        log.epoch(ep, train_loss=tl, val_loss=vl, val_pr_auc=ap)      # 에포크마다 한 줄
    log.finish(dict(val_pr_auc=ap, alerts_per_10h=4.8, catch_rate=0.91),
               confusion=dict(labels=["문 개방", "제상", ...], matrix=[[...], ...]))
    # 에러가 나면 log.fail("메시지") (with 문으로 쓰면 자동)

폴더 out/runs/<날짜시각>_<이름>/ 에 아래 파일이 생긴다(out/은 git 제외).
  config.json   학습 설정(아무 키나)
  history.jsonl 에포크마다 {"epoch":0, "train_loss":..., "val_loss":..., 그 밖의 지표}
  metrics.json  최종 지표(숫자). 이름 규칙: *_loss는 낮을수록 좋음, 나머지는 표에 그대로
  confusion.json(선택) {"labels":[...], "matrix":[[행=정답, 열=예측]]}
  compare.json  (선택) {"현행 규칙": {지표: 값}, "이 모델": {...}} — 비교 표
  status.json   {"state": "running"|"done"|"failed", "started":..., "updated":..., "message":...}
"""
import datetime as _dt
import json
import math
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS_DIR = os.path.join(ROOT, "out", "runs")


def _now():
    return _dt.datetime.now().isoformat(timespec="seconds")


def _clean(v):
    """numpy·torch 숫자와 NaN을 JSON에 쓸 수 있게 바꾼다."""
    if hasattr(v, "item"):
        try:
            v = v.item()
        except (ValueError, RuntimeError):
            v = v.tolist()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if hasattr(v, "tolist"):
        return _clean(v.tolist())
    return v


class RunLogger:
    def __init__(self, name, config=None, runs_dir=None):
        slug = re.sub(r"[^\w.-]+", "_", name).strip("_") or "run"
        self.dir = os.path.join(runs_dir or RUNS_DIR, _dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + slug)
        os.makedirs(self.dir, exist_ok=True)
        self.started = _now()
        self._write("config.json", dict(name=name, **(config or {})))
        open(os.path.join(self.dir, "history.jsonl"), "w", encoding="utf-8").close()
        self._status("running")

    def _write(self, fname, obj):
        tmp = os.path.join(self.dir, fname + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_clean(obj), f, ensure_ascii=False, indent=1)
        os.replace(tmp, os.path.join(self.dir, fname))   # 대시보드가 반쯤 쓴 파일을 읽지 않게

    def _status(self, state, message=""):
        self._write("status.json", dict(state=state, started=self.started, updated=_now(), message=message))

    def epoch(self, epoch, **metrics):
        with open(os.path.join(self.dir, "history.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(_clean(dict(epoch=epoch, **metrics)), ensure_ascii=False) + "\n")
        self._status("running")

    def finish(self, metrics=None, confusion=None, compare=None, message=""):
        if metrics is not None:
            self._write("metrics.json", metrics)
        if confusion is not None:
            self._write("confusion.json", confusion)
        if compare is not None:
            self._write("compare.json", compare)
        self._status("done", message)

    def save_preds(self, dataset, trips, threshold=None, horizon_min=None, label="모델"):
        """운행별 예측 → 대시보드 운행 그래프에 '모델 알림'으로 겹쳐 보인다.

        dataset: 데이터셋 id(저장소 기준 경로, 예 '이도겸/data/v2.7/enriched')
        trips: {운행번호: {"t": [분...], "score": [0~1...], "alerts": [알림 시각(분)...],
                          "cause": [[시각, "원인 이름"], ...](선택)}}
        score는 운행당 수백 점이면 충분하다(1분 간격 정도). 파일이 크면 화면이 느려진다.
        """
        meta = dict(dataset=dataset, threshold=threshold, horizon_min=horizon_min, label=label, n_trips=len(trips))
        self._write("preds.json", dict(meta, trips={str(k): v for k, v in trips.items()}))
        self._write("preds_meta.json", meta)

    def fail(self, message):
        self._status("failed", str(message)[:500])

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is not None:
            self.fail(f"{et.__name__}: {ev}")
        elif self._read_state() == "running":
            self._status("done")
        return False

    def _read_state(self):
        try:
            return json.load(open(os.path.join(self.dir, "status.json"), encoding="utf-8"))["state"]
        except (OSError, ValueError, KeyError):
            return None
