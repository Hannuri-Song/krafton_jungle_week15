# REPORT — mini GPT LLM 구현

2026-12-07 기준 Day 2~7 구현과 Smoke 실습을 완료했다. Day 8 감성 분류 구현과 Light·Basic 학습은 남아 있다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302호 | 9팀 | 이성현, 김현관, 송한누리 | 팀원이 각자 구현한 뒤 단계별 테스트를 실행했다. |

---

## 1. 전체 흐름

```mermaid
flowchart TD
    Text["리뷰 텍스트"] --> BPE["Day 2 · UTF-8 바이트와 BPE 토큰 ID"]
    BPE --> Data["Day 3 · Dataset에서 입력과 다음 토큰 정답 구성"]
    Data -->|"입력 ID (B, T)"| Emb["토큰 임베딩 + 위치 임베딩"]
    Emb --> Blocks["Day 4~6 · Transformer 블록<br/>Causal Attention → FeedForward"]
    Blocks --> Norm["최종 LayerNorm · (B, T, C)"]
    Norm --> Head["어휘 출력층 · logits (B, T, V)"]
    Head -->|"모든 위치"| Loss["Day 7 · 다음 토큰 loss"]
    Data -->|"정답 ID (B, T)"| Loss
    Head -->|"마지막 위치"| Gen["Day 7 · 점수가 가장 높은 토큰을 추가"]
    Norm -.-> Clf["Day 8 예정 · 분류 출력층<br/>마지막 유효 위치에서 긍정·부정 점수 선택"]
```

텍스트를 UTF-8 바이트로 바꾼 뒤 BPE 병합 규칙을 적용해 토큰 ID를 얻는다. Dataset은 입력과 그보다 한 칸 뒤에서 시작하는 정답을 묶는다. 예를 들어 입력이 `[10, 11, 12]`이면 정답은 `[11, 12, 13]`이다.

GPT는 토큰 임베딩과 위치 임베딩을 더해 Transformer 블록에 전달한다. 각 블록의 causal attention은 자기 위치와 왼쪽 토큰의 정보를 섞고, FeedForward는 그 결과를 토큰별로 변환한다. 출력층은 각 위치에서 어휘 전체의 다음 토큰 점수인 logits를 만든다. 학습에서는 모든 위치의 logits를 정답과 비교한다. 생성에서는 마지막 위치에서 점수가 가장 높은 토큰을 골라 전체 입력 뒤에 붙인다.

문장 분류에서는 GPT의 출력층을 긍정과 부정 점수를 내는 층으로 바꾸고, 각 리뷰의 마지막 유효 토큰 위치를 사용한다. 분류 구현과 실행은 Day 8에 진행한다.

---

## 2. 핵심 구현

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

`get_pair_counts`는 `zip(ids, ids[1:])`로 이웃한 쌍을 세고, `merge_pair`는 왼쪽부터 겹치지 않게 치환한다. `[5, 5, 5]`에서 `(5, 5)`가 집계되는 횟수는 두 번이다. 실제 병합은 앞의 두 토큰을 사용하고 두 칸 이동하므로 `[99, 5]`가 된다.

`train`은 빈도가 가장 높은 쌍을 고른다. 동률이면 첫 ID, 둘째 ID 순으로 작은 쌍을 골라 같은 입력에서 병합 순서가 재현되게 한다. 두 토큰의 바이트를 이어 붙여 새 ID로 등록한 뒤 병합 순서를 저장하고, 바뀐 이웃 쌍의 빈도를 다시 센다. 목표 어휘 크기에 도달하거나 두 번 이상 등장하는 쌍이 없으면 멈춘다. [BPE 구현](src/bpe.py)

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

Dataset은 시작 위치를 `stride`만큼 이동하며 길이가 `max_length`인 입력과 정답을 `torch.long` 텐서로 저장한다. 정답에 필요한 다음 토큰까지 존재하는 구간만 사용한다. GPT는 토큰 ID로 토큰 벡터를 꺼내고, 입력과 같은 장치에서 만든 `0`부터 `T-1`까지의 위치 번호로 위치 벡터를 꺼낸다. 두 임베딩을 더한 결과의 모양은 `(B, T, C)`다. [Dataset 구현](src/dataset.py) · [GPT 구현](src/model.py)

### 2.3 Attention (single-head, causal multi-head)

Day 4는 Q와 K를 내적해 점수표를 만들고, 마스크의 `True`인 칸을 `-∞`로 채운다. 점수를 `√D`로 나눈 뒤 마지막 축에 softmax를 적용하면 각 Query의 참고 비율 합이 1이 된다. 이 비율로 V를 가중합한다. Dropout을 쓰면 가중합에 사용할 가중치에 적용하고, 반환할 가중치는 softmax 직후 값으로 보존한다.

Day 5는 Q, K, V를 `(B, T, d_out)`에서 `(B, T, H, D)`로 나눈 뒤 축을 바꿔 `(B, H, T, D)`로 만든다. Day 4 함수를 모든 head에 한 번에 적용한다. 그다음 토큰 축을 앞으로 옮기고 같은 토큰의 head 결과를 합쳐 출력층에 전달한다. [Day 4 구현](src/attention_practice.py) · [Day 5 구현](src/attention.py)

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

LayerNorm은 토큰 벡터의 마지막 축에서 평균과 분산을 구하고, 정규화 뒤 학습 가능한 `scale`과 `shift`를 적용한다. FeedForward는 토큰 벡터를 4배로 확장하고 GELU를 적용한 뒤 원래 길이로 줄인다. Transformer 블록은 Attention과 FeedForward 각각의 앞에서 정규화하고, 변환 결과에 dropout을 적용한 뒤 그 단계의 입력에 더한다.

`GPTModel.forward`는 임베딩, Transformer 블록, 최종 LayerNorm, 출력층을 연결한다. `calc_loss_batch`는 logits를 `(B*T, V)`로, 정답을 `(B*T,)`로 펼쳐 같은 위치끼리 `cross_entropy`로 비교한다. `generate_text_simple`은 최근 `context_size`개 토큰을 모델에 넣고, 마지막 위치의 최대 점수에 해당하는 토큰을 전체 입력 뒤에 붙인다. [모델과 생성 구현](src/model.py) · [손실 계산](src/train.py)

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

Day 8에는 사전 학습한 GPT의 출력층을 긍정·부정 두 클래스의 출력층으로 교체할 계획이다. Causal attention에서 마지막 유효 토큰은 리뷰의 실제 토큰들을 모두 볼 수 있다. 오른쪽에 패딩을 붙인 경우에도 이 위치의 logits를 골라 리뷰당 두 개의 점수를 얻는다. [분류 TODO](src/finetune.py)

---

## 3. 검증 결과

- 전체 점검 `./.venv/bin/python tools/selfcheck.py --all`은 **77개 통과, 7개 실패**였다. 실패 7개는 모두 Day 8 분류 테스트에서 미구현 함수 `prepare_for_classification`을 호출할 때 발생한 `NotImplementedError`다. `last_token_logits` 구현도 남아 있다.
- Day 7 자체 점검 `./.venv/bin/python tools/selfcheck.py --day 7 --trace`에서 28개가 통과했다. Smoke 설정의 입력 `(2, 8)`은 두 Transformer 블록을 거쳐 `(2, 8, 300)`의 logits가 됐다.
- Day 7 노트북의 검증 셀을 로컬 CPU에서 실행했을 때 학습 전 loss는 **5.846**이었다. 어휘 300개에 균등한 확률을 준 경우의 기준값은 `ln(300) ≈ 5.704`다.
- 같은 CPU 실행에서 작은 배치 하나를 200 step 반복 학습한 결과 loss가 **5.7183 → 0.0030**으로 감소했다.

### Causal mask 확인

길이 3의 입력 `[[1, 0], [0, 1], [1, 1]]`을 Q, K, V로 사용했다. 마스크 적용 전후의 가중치를 소수점 셋째 자리까지 비교했다. 행은 기준 토큰, 열은 참고할 후보 토큰이다.

```text
적용 전                     적용 후
0.401  0.198  0.401          1.000  0.000  0.000
0.198  0.401  0.401          0.330  0.670  0.000
0.248  0.248  0.503          0.248  0.248  0.503
```

마스크를 적용하면 대각선 위의 미래 토큰 가중치가 0이 된다. 세 번째 토큰을 `[9, -7]`로 바꿔도 첫째와 둘째 토큰의 문맥 벡터는 같았다.

### 실습 노트북 검증

[gpt-lab.ipynb](gpt-lab.ipynb)의 출력에 기록된 환경은 Apple Silicon의 MPS, Python 3.12.16, PyTorch 2.15.0이다.

| 단계 | 노트북에서 확인한 결과 |
|---|---|
| Day 2 · BPE | 테스트 17개가 통과했다. 어휘 300개와 병합 규칙 40개를 학습했고, 인코딩 후 디코딩한 문장이 원문과 일치했다. |
| Day 3 · Dataset과 임베딩 | 테스트 6개가 통과했다. 첫 배치에서 정답 ID가 입력보다 한 칸 뒤에 있는 것을 확인했다. 같은 토큰 ID도 위치 벡터를 더한 뒤에는 위치에 따라 다른 벡터가 됐다. |
| Day 4 · 싱글헤드 어텐션 | 테스트 10개가 통과했다. `√D` 스케일링을 적용했을 때와 생략했을 때의 가중치를 비교했다. 마스크를 적용하면 미래 토큰의 가중치는 0이었다. |
| Day 5 · 멀티헤드 어텐션 | 테스트 12개가 통과했다. 가중치 모양은 `(1, 2, 5, 5)`였고, 미래 토큰을 바꿔도 과거 위치의 출력은 같았다. |
| Day 6 · Transformer 블록 | 테스트 13개가 통과했다. LayerNorm 뒤 토큰별 평균은 0에 가까웠다. FeedForward에서 한 토큰을 바꿔도 다른 위치의 출력은 그대로였고, Attention과 FeedForward 양쪽에서 기울기가 확인됐다. |
| Day 7 · GPT, loss, 생성 | 테스트 28개가 통과했다. 입력 `(2, 8)`에서 logits `(2, 8, 300)`을 얻었다. 학습 전 loss는 **5.939**였고, 작은 배치 반복 학습 200 step에서 **5.8503 → 0.0030**으로 내려갔다. |

---

## 4. 규모별 실행

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | NSMC 학습 270개, 검증 55개 샘플. 1 epoch와 greedy 생성 완료 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1,000 | 64 | 660,224 | 0 | 설정으로 모델을 생성해 파라미터 수를 확인했다. 학습 미실행 | — | — |
| Basic | 3,000 | 128 | 2,954,112 | 0 | 설정으로 모델을 생성해 파라미터 수를 확인했다. 학습 미실행 | — | — |

- Smoke는 NSMC 학습 텍스트 5,000자와 검증 텍스트 1,000자로 실행했다. 로컬 CPU와 노트북 MPS에서 표에 기록한 loss가 소수점 셋째 자리까지 일치했다. 표시한 값은 첫 평가인 step 0과 마지막 기록인 step 60의 loss다.
- 입력 문구 `이 영화는`을 토큰 4개로 인코딩했다. greedy 생성으로 새 토큰 40개를 붙여 전체 길이가 44개가 됐다. 디코딩한 결과는 `이 영화는� …`으로 시작했고, 뒤에 대체 문자 `�`가 반복됐다.
- 노트북의 감성 분류 셀은 학습 리뷰 2,000개, 검증 리뷰 500개, 2 epoch로 실행을 시도했다. 분류 모델 준비에서 중단돼 loss, 정확도, 예측 예시는 얻지 못했다.

### Smoke loss 변화

![Smoke 학습과 검증 loss 곡선](data/loss_smoke.png)

| 평가 step | 학습 loss | 검증 loss |
|---:|---:|---:|
| 0 | 5.750 | 5.802 |
| 20 | 4.825 | 4.879 |
| 40 | 4.483 | 4.498 |
| 60 | 4.556 | 4.434 |

검증 loss는 네 평가에서 계속 내려갔고, 학습 loss는 step 40에서 60으로 갈 때 소폭 올랐다. 그래프는 Day 7의 `검증 3` 셀 출력에서도 볼 수 있다. 로컬 그래프와 체크포인트는 `.gitignore` 대상이다. [실습 노트북](gpt-lab.ipynb)

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `No module named pytest` | 전역 Python으로 Day 2 자기 점검 실행 | 테스트 시작 전 모듈 로드 오류 | `pytest`는 프로젝트의 `.venv`에 설치돼 있었다. | `./.venv/bin/python tools/selfcheck.py --day 2`에서 17개 통과 |
| `No module named 'torch'` | `pytest`가 `tests/test_dataset.py`를 불러오는 단계 | Day 3 테스트 수집 중단 | 당시 `.venv`에 PyTorch가 없었다. | PyTorch 설치 후 Day 3 테스트를 포함한 Day 2~5 검사 45개 통과 |
| NSMC 다운로드 중 `URLError` | `./.venv/bin/python download_data.py` | `raw.githubusercontent.com` 주소 확인 실패 | 제한된 실행 환경에서 DNS 조회가 실패했다. | 네트워크 권한이 있는 실행에서 데이터 생성 완료 후 Smoke 학습과 생성 통과 |
| 분류 셀의 `NotImplementedError` | Smoke 체크포인트를 불러온 뒤 `prepare_for_classification` 호출 | 분류 출력층을 만들기 전에 중단 | Day 8 TODO가 남아 있다. | 분류 구현 후 같은 셀과 Day 8 테스트로 확인 예정 |

---

## 6. 참고와 AI 사용

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 2.1~2.8, 3.1~3.6, 4.1~4.7, 5.1~5.2 | BPE, Dataset, Attention, Transformer 블록, GPT 학습과 생성 | 작은 토큰 배열과 문장 예시로 단계별 입출력을 따라갔다. | 과제 테스트에서 병합, 정답 위치, 마스크, 모델 출력과 생성 결과를 확인했다. |
| 제공 실습 노트북 | 초기 loss, 작은 배치 반복 학습, Smoke 학습과 생성 | Day 7 모델과 손실 계산을 연결한 뒤 단위 테스트를 실행했다. | 초기 loss, 200 step loss, Smoke 학습과 40토큰 생성 결과를 기록했다. |
| AI | `zip`과 비중첩 병합, Q·K·V, causal mask, 잔차 연결, 토큰 생성 설명. 요청에 따라 Day 2~7 핵심 TODO 코드 또는 예시와 한국어 주석 작성에 사용했다. | `[5, 5, 5]`의 병합과 가중합 예제를 살펴보고, Day 7에서는 모델 흐름과 손실의 역할을 먼저 확인했다. | 단계별 테스트, 미래 토큰 변경 실험, Smoke 실습으로 동작을 확인했다. |

---

## 7. 회고

- 토큰마다 하나씩 만든 후보 점수표에서 학습은 모든 위치를 사용하고, 생성은 마지막 위치를 사용한다.
- Day 8에서 각 리뷰의 마지막 유효 토큰 선택이 오른쪽 패딩의 길이에 따라 어떻게 달라지는지 확인한다.
- 다음 구현에서도 작은 입력의 정답 위치와 텐서 축을 먼저 확인하고, 실제 데이터로 실행 범위를 넓힌다.
