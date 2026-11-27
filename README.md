# 스트리밍 알고리즘 비교 실험

빅데이터분석 과제 4. 대용량 스트림을 전부 저장하지 않고 근사 계산을 수행하는 알고리즘 4종을 직접 구현하고, MovieLens 1M(1,000,209건) 스트림에서 정확한 계산과 비교해 정확도·메모리·처리시간을 측정한다.

| 알고리즘 | 추정 대상 | 기본 설정 | 결과 |
|---|---|---|---|
| Bloom Filter | (사용자, 영화) 쌍 포함 여부 | m/n=9.58비트, k=7 | 오탐률 1.012% (이론 1.005%), 거짓 음성 0건, 1.14 MiB |
| Count-Min Sketch | 영화별 평점 횟수 | 2048 × 5 | 상위 10% 오차 2.7%, 하위 10% 오차 1,687%, 40 KiB |
| HyperLogLog | 고유 (사용자, 영화) 쌍 수 | p=14 | 995,301 / 실제 1,000,209 (−0.49%), 16 KiB |
| Reservoir Sampling | 균등 표본 | k=10,000 (Algorithm R) | 평점 분포 TVD 0.0063, 156 KiB |

비교 기준이 되는 정확한 자료구조는 (사용자, 영화) 쌍 집합 136 MiB, 영화별 카운터 278 KiB다.

## 구조

```
streamalgo/
  hashing.py           BLAKE2b 128비트 해시 + Kirsch-Mitzenmacher 유도 해시
  bloom_filter.py      Bloom Filter
  count_min_sketch.py  Count-Min Sketch (보수적 갱신 옵션)
  hyperloglog.py       HyperLogLog, Flajolet-Martin PCSA
  reservoir.py         Reservoir Sampling (Algorithm R / L)
  stream.py            한 줄씩 읽는 스트림 리더
  groundtruth.py       정확한 비교 기준
  measure.py           시간·메모리 측정
experiments/
  run_accuracy.py      본 실험 (MovieLens 1M)
  run_params.py        파라미터 비교 실험
  run_retail.py        보조 데이터셋(Online Retail) 재검증
  prepare_retail.py    xlsx → CSV 변환
  make_figures.py      그림 생성
results/               측정 결과 JSON
figures/               보고서 그림
report/                결과 보고서 PDF
```

알고리즘 구현은 표준 라이브러리(`hashlib`, `array`, `random`, `math`)만 사용한다. matplotlib은 그림 생성에만, pandas/openpyxl은 보조 데이터셋 변환에만 쓴다.

## 데이터 준비

```bash
# MovieLens 1M
curl -O https://files.grouplens.org/datasets/movielens/ml-1m.zip
unzip ml-1m.zip -d data/          # data/ml-1m/ratings.dat

# (선택) Online Retail — https://archive.ics.uci.edu/dataset/352/online+retail
python experiments/prepare_retail.py "data/Online Retail.xlsx" data/retail/online_retail.csv
```

## 실행

```bash
pip install -r requirements.txt

python experiments/run_accuracy.py --ratings data/ml-1m/ratings.dat
python experiments/run_params.py   --ratings data/ml-1m/ratings.dat
python experiments/run_retail.py   --csv data/retail/online_retail.csv
python experiments/make_figures.py
```

`run_accuracy.py`는 약 1분, `run_params.py`는 80여 개 파라미터 조합을 돌려 약 5분 걸린다(Xeon 2.30GHz 단일 코어 기준). 결과는 `results/*.json`, 그림은 `figures/*.png`에 저장된다. 난수 시드가 고정되어 있어 같은 환경에서 동일한 수치가 재현된다.

## 구현 메모

- 해시는 BLAKE2b로 128비트를 한 번 계산한 뒤 $g_i = h_1 + i h_2 + i^2$로 $i$번째 해시를 유도한다. 해시 계산을 레코드당 1회로 줄이면서 독립 해시 $k$개와 점근적으로 같은 오탐률을 준다.
- 파라미터 스윕은 모든 설정에 같은 $(h_1, h_2)$를 넘기는 `add_hashed`로 한 번의 통과에서 처리한다. 해시값이 m이나 width에 의존하지 않으므로 결과는 단독 실행과 같다. 처리시간만 설정별 단독 통과로 따로 측정한다.
- Count-Min Sketch의 추정값 검증을 위해 과소추정 건수를 항상 기록한다. 이론상 0이어야 하며, 0이 아니면 키 인코딩 불일치 같은 버그 신호다.
- 시간 측정 패스에서는 `tracemalloc`을 끈다(켜면 1.5~2배 느려진다). 자료구조 크기는 추적기 대신 실제 버퍼 바이트 수로 계산하고, 비교 대상인 집합/딕셔너리는 내부 원소까지 합산하는 `deep_sizeof()`로 잰다.

## 데이터셋 출처

- F. M. Harper, J. A. Konstan, "The MovieLens Datasets: History and Context", ACM TiiS 5(4), 2015.
- D. Chen et al., Online Retail Data Set, UCI Machine Learning Repository.
