# 가상데이터 v2.7 확정본 (2026-11-28)

위밋 실운행 기록(학습 구간 = 운행번호 순 앞 60%)을 배경으로 깔고, 물리로 계산한 사건 차이를 얹어 만든 가상 운행이다. 원인 정답이 붙어 있다.
생성 코드와 설계 기록은 PR #1 브랜치 `data/lee-dogyeom-synth`의 `이도겸/synth/`, `이도겸/문제정의_가상데이터_2026-11-27.md`(17장)에 있다.

배경은 위밋 실운행 기록(학습 구간)이다. 최종 제출물로 공개한다(2026-12-04).

## 파일
| 파일 | 내용 |
|---|---|
| `{세트}_{모드}.zip` | 세트: train(1,500운행) · val(750) · eval(750). 모드: real-rate(실제 빈도) · enriched(사건 많이, 원인·오류 학습용) · context(상황 정보 추가) |
| `가상데이터_v2.7_요약.xlsx` | 세트 요약, 열 설명, 사건 종류별 개수 |
| `파일해시.txt` | 압축 안 파일의 SHA-256(`sha256sum -c`로 확인) |

zip 하나에 `synthetic_trips.csv`(위밋 원본과 같은 열), `events.csv`(사건 정답), `minute_labels.csv`(분 단위 정답),
`trips.csv`, `cargo.csv`, `context.csv`, `arrivals.csv`, `weather_used.csv`, `meta.json`이 들어 있다.

## 쓰는 법
```
cd data/synth/v2.7
python -c "import zipfile,glob; [zipfile.ZipFile(z).extractall('.') for z in glob.glob('*.zip')]"
# → train/real-rate/synthetic_trips.csv … (압축 푼 csv는 git에 안 올라간다)
sha256sum -c 파일해시.txt
```

## 꼭 알 것
- 실데이터 평가 구간(운행번호 순 마지막 20%)은 생성에도 조정에도 쓰지 않았다. 성능 주장은 거기서 한다.
- 판별 AUC(가상 대 실데이터 평가 구간): real-rate 0.501, context 0.595, enriched 0.671(사건을 일부러 많이 넣어 덜 닮음).
- 조기 경보 정답은 `minute_labels.csv`의 `will_out_30` 등(기록값 기준, 실데이터에도 같은 정의 `이도겸.synth.labels.from_real`).
  `events.csv`의 `caused_out`은 기기 오류를 넣기 전 온도 기준이라 1~3%가 기록과 다르다. 두 기준을 섞지 않는다.
- 기기·기록 오류 정답: `minute_labels.csv`의 `quality_state`(조작/이상값/공백·백필/치우침), 기록만 보고 아는 상태는 `rec_state`.
- 대응 필요 사건(범위 기준)은 real-rate 학습 세트에 56개뿐이다(실제 빈도). 원인 학습은 enriched로 한다.
