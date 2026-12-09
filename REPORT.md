# REPORT — mini GPT LLM 구현


## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302 | 9조 | 김현광, 송한누리, 이성현 | 각자 구현 후 PR |

---

## 1. 전체 흐름

Smoke 모델의 shape trace 실험을 기준으로 작성

- B = 2: 배치의 문장 수
- T = 8: 문장당 입력 토큰 수
- C = 64: 토큰 벡터의 차원 수
- H = 4: attention head 수
- V = 300: 어휘 수

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

![GPT 전체 흐름과 텐서 크기](docs/gpt_pipeline_shapes.png)

![Causal Multi-Head Attention 구조와 내부 연산](docs/causal_multihead_attention_v2.png)
---

## 2. 핵심 구현

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
- merge_pair : 매칭 되면 두 칸을 건너 뛰어야 하기 때문에 +=2 해야 하는 것
- train : 사전의 양방향 갱신이 중요하다.
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
- for문의 마지막 시작 위치가 전체 길이에서 max_length만큼이라는 것을 생각해야 함.
### 2.3 Attention (single-head, causal multi-head)
- Q·K·V를 head별로 분리할 때 reshape 후 transpose하여 축 순서를 맞춰야 함.
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
- loss 계산 시 logits를 전부 flatten하면 어휘 차원까지 사라지므로, 앞의 두 차원만 합쳐 (B*T, V)로 만들고 target은 (B*T,)로 펼쳐야 함.
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)
- 출력층을 2개 클래스용으로 교체하고 마지막 블록·final_norm·출력층만 학습하게 함. 앞쪽 층의 가중치는 유지하고, 마지막 블록·final_norm·출력층만 조정해 학습시킬 파라미터를 줄여 계산 비용을 줄임.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): 84 tests passed
- 초기 loss와 `ln(vocab_size)` 비교: 5.902 vs ln(300) 약 5.704
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):

  ![Causal mask 적용 전후 및 미래 토큰 변경 실험](docs/masking_test.png)

- tiny-batch overfit: 초기 loss 5.7183 → 최종 loss 0.0030 (200 step)

---

## 4. 규모별 실행

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160| 67 | 1 epoch | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 | 5 epochs | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 3000 | 128 | | | | 미실행 | |

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 CPU, Python 3.13.7, PyTorch 2.15.0+cpu
- loss curve:

  **Smoke**
  
  ![Smoke 학습 및 검증 loss](docs/smoke_output.png)

  **Light**
  
  ![Light 학습 및 검증 loss](docs/light_output.png)

- 완료한 가장 큰 규모의 생성 예시:
  - 규모: Light
  - prompt: `이 영화는`
  - 생성 방식: greedy, `temperature=0.0`, 최대 40토큰 추가
  - 결과:

    ```text
    이 영화는건가 있는 이영화는건는 이야기 영화. 계 그리고에 이야기
    정말이는건
    정말이 있는건가 있었다면 계이가
    ```
<br>

- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):

  | backbone | 학습 데이터 수 | 검증 데이터 수 | max_length | epoch |
  |---|---:|---:|---:|---:|
  | Smoke | 2,000 | 500 | 32 | 2 |
  | Light | 4,000 | 800 | 64 | 3 |

- 감성 분류 loss, 관찰 정확도:

  | backbone | train loss 변화 | validation loss 변화 | 마지막 train 정확도 | 마지막 validation 정확도 |
  |---|---|---|---:|---:|
  | Smoke | 0.700 → 0.691 | 0.732 → 0.699 | 55.00% | 49.69% |
  | Light | 0.797 → 0.480 | 0.848 → 0.712 | 67.50% | 56.25% |

  ※ `eval_iter=5`이므로 정확도는 전체 데이터가 아닌 학습 80개, 검증 320개 샘플 기준이다. loss도 일부 배치에서 측정했다.

- 예측 예시 - Smoke·Light 비교:

  | 리뷰 | 정답 | Smoke 예측 | Light 예측 |
  |---|---|---|---|
  | 개재미없다. 감독의 연출력의 한계 | 부정 | 부정 | 긍정 |
  | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! | 긍정 | 부정 | 긍정 |
  | 소주미라클을 만들어라 | 부정 | 긍정 | 부정 |
  | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. | 긍정 | 긍정 | 긍정 |
  | 블랙 코미디가 싫어요. | 부정 | 긍정 | 부정 |

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| mean(): ... Got: Long | 정수형 토큰 ID를 넣은 GPT 순전파 | LayerNorm에 실수 임베딩 대신 정수형 ID가 전달됨 | 임베딩을 계산한 뒤에도 후속 레이어에 in_idx를 전달함 | 후속 레이어에 x를 전달하도록 변경 |

---

## 6. 참고와 AI 사용

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 | 1장 ~ 6장 | 교재의 코드 읽고 이해 | 노트북을 활용한 검증 |
| HINTS.md | Day4, 5 - 3단계 | 교재의 코드와 TODO 기반으로 구현 | 힌트를 참고한 뒤 노트북 테스트 검증 |
| AI | 개념과 코드 리뷰 | 직접 고치지 못한 에러 코드에 대한 디버깅 | 교재의 코드와 어떤 차이가 있는지 비교 |
| 유튜브 영상 | 개념 학습 | 교재 회독 후 이해 안 가는 개념 학습 | 교재와 소스코드와 유튜브의 내용 교차 검증 |

---

## 7. 회고

- 이해한 개념:
    1) 임베딩 학습: nn.Embedding으로 정의한 토큰·위치 임베딩 벡터도 loss.backward()로 기울기를 계산하고 optimizer.step()으로 갱신하며 학습됨을 이해하였다. 같은 토큰 ID는 같은 벡터로 변환되지만, 이후 위치 정보와 self-attention을 통해 위치와 문맥에 따른 표현이 만들어진다.
    2) Attention 출력 차원: H개 head를 이어 붙인 차원은 H×D이지만, 출력 projection인 W_O를 통해 최종 출력 차원은 다르게 설정할 수 있다. 다만 현재 구현에서는 head 결합 차원과 최종 출력 차원을 모두 d_out으로 설정하여 d_out = H×D가 성립한다.
- 남은 질문: loss가 감소해도 생성 문장이 부자연스럽고 분류 정확도의 개선이 제한적인 이유.
- 다시 구현할 때 확인할 것: loss 감소만으로 구현의 정확성을 판단하지 않고, self-attention과 잔차 연결이 의도한 구조대로 작동하는지도 확인하기.

---

## 8. Day별 개념 질문

`tools/selfcheck.py`의 Day별 개념 점검 질문입니다.

### Day 1 — LLM과 GPT 기본 개념

1. 사전 학습과 미세 튜닝은 각각 어떤 데이터로 무엇을 학습하는가?
    - 사전 학습은 레이블이 없는 데이터로 일반적인 언어 패턴과 지식을 학습하고, 미세 튜닝은 레이블이 있는 데이터로 구체적인 작업이나 도메인을 위한 수행 능력을 학습한다.

2. 레이블 없는 텍스트만으로 사전 학습할 수 있는 이유는 무엇인가?
    - 다음 단어 예측 작업은 셀프 레이블링의 하나인 자기 지도 학습의 한 형태로, 즉석에서 레이블을 만들 수 있기 때문에 레이블이 없는 대용량의 데이터셋을 사용할 수 있게 된다.

3. 인코더 기반 모델(BERT)과 디코더 기반 모델(GPT)은 무엇이 다른가?
    - BERT는 마스킹된 단어 예측에 초점을 맞추고, 주로 텍스트 분류 작업 등에 사용된다. GPT는 일관된 텍스트 시퀀스를 생성하는 작업을 위해 고안되었다.

4. GPT는 다음 token 예측만 학습하는데 어떻게 긴 문장을 생성하는가?
    - 자기회귀 모델이기 때문에 이전 출력 토큰을 입력으로 사용해 미래를 예측할 수 있다.

### Day 2 — byte-level BPE

1. byte token과 BPE merge token의 차이는 무엇인가?
    - byte token은 문자열을 UTF-8로 변환했을 때 바이트 하나에 대응하는 기본 토큰이다.
    BPE merge token은 학습 과정에서 자주 인접하는 두 토큰을 합쳐 사전에 추가한 토큰이다.

2. 한글 한 글자가 3 byte인데 decode 후 원문이 복원되는 이유는 무엇인가?
    - 각 토큰이 나타내는 바이트들을 순서대로 모두 이어 붙인 뒤, 마지막에 한 번만 UTF-8로 디코딩하기 때문이다.

3. BPE 학습은 한 번 반복할 때 무엇을 고르고 어디에 기록하며, 언제 멈추는가?
    - 매 반복마다 현재 토큰 목록에서 가장 자주 등장하는 인접 pair를 고른다. 두 토큰을 합친 새 토큰을 id_to_token과 token_to_id에 등록하고, 선택한 pair를 merges에 순서대로 기록한다. 이후 현재 토큰 목록에도 병합을 적용한다. 사전 크기가 vocab_size에 도달하거나, 인접 pair가 없거나, 가장 많이 나온 pair의 빈도가 2 미만이면 멈춘다.

### Day 3 — Next-token Dataset과 Embedding

1. input과 target이 한 칸 차이인 이유는 무엇인가?
    - 지금까지의 입력을 바탕으로 다음 토큰을 예측하도록 학습하기 때문에 target은 input보다
    한칸 뒤로 이동한다.

2. stride를 max_length보다 작게 하면 샘플 수와 겹침이 어떻게 달라지는가?
    - 같은 데이터에서 샘플 수가 늘어나며, 인접한 두 input 샘플은 max_length - stride개의 토큰이 겹친다.

3. token embedding과 position embedding은 각각 무엇을 표현하는가?
    - token embedding은 각 토큰의 정체와 특성을 나타내는 벡터다. 같은 토큰 ID라면 어느 위치에 등장해도 처음 조회하는 token embedding은 같다. 문맥에 따른 표현은 이후 transformer 층을 통과하면서 만들어진다. 반면 position embedding은 토큰이 놓인 위치를 나타내는 벡터다. self-attention만으로는 토컨의 순서를 구분할 수 없어서 위치 정보를 따로 제공해야 한다. 학습 가능한 절대 위치 임베딩을 사용하는 모델에서는 두 벡터를 더해 토큰 정보와 위치 정보를 함께 제공한다.

### Day 4 — Single-head scaled dot-product attention

1. attention score의 (i, j)는 무엇을 뜻하는가?
    - i번째 토큰의 query와 j번째 토큰의 keys의 내적.
    i번째 토큰이 j번째 토큰의 정보를 얼마나 참고할지 결정하는 점수다.

2. score를 sqrt(head_dim)으로 나누는 이유는 무엇인가?
    - gradient가 작아지는 것을 피하여 훈련 성능을 높이기 위해서.
    차원이 커지면 내적값의 크기도 커지기 쉬워서, softmax가 한쪽으로 몰릴 수 있다.

3. causal mask의 대각선을 가리면 안 되는 이유는 무엇인가?
    - causal mask는 미래 토큰은 가리고 현재 토큰만을 참고할 수 있게 하는 기법인데,
    대각선을 가리면 첫 번째 토큰은 참고할 위치가 하나도 없어지고, masking에 의해 모든 점수가 -inf가 되어 NaN이 발생할 수 있다.

### Day 5 — Causal Multi-Head Attention

1. Day 4의 attention 함수를 head마다 반복 호출하지 않고 한 번에 쓸 수 있는 이유는 무엇인가?
    - 마지막 두 차원을 기준으로 attention을 계산하도록 구현되어 있기 때문이다.

2. multi-head attention은 Q, K, V를 여러 head로 나누고 다시 합쳐 무엇을 얻으려 하는가?
    - 각 head가 서로 다른 관점에서 토큰 간 관계를 학습하고, 그 결과를 합쳐 다양한 문맥 정보를 반영한 컨텍스트 벡터를 얻기 위해서.

3. 미래 token을 바꿔도 과거 출력이 변하지 않는다는 검증은 무엇을 보장하는가?
    - causal mask가 잘 작동한다는 뜻으로 미래 토큰의 정보가 과거 위치의 출력에 누출되지 않음을 검증한다.

4. transpose 후 view 전에 contiguous()가 필요한 이유는 무엇인가?
    - 메모리가 연속적이지 않을 수 있기 때문에.

### Day 6 — LayerNorm, FeedForward, TransformerBlock

1. LayerNorm은 어떤 값들을 묶어 평균과 분산을 계산하며, 그 이유는 무엇인가?
    - 각 토큰의 특징 차원에 있는 값들을 묶어 평균과 분산을 계산한다. 토큰별 표현의 스케일을 정규화하여 학습을 안정시키기 위해서이다.

2. attention과 FeedForward 중 token 사이 정보를 섞는 모듈은 무엇인가?
    - attention은 다른 토큰의 V를 가중합하므로 토큰 사이의 정보를 섞는다. 반면 feedforward는 각 토큰에 독립적으로 적용되어 토큰 내부의 특징들을 섞는다.

3. shortcut(residual) 연결에서 입력과 변환 결과가 같은 표현 크기를 가져야 하는 이유는 무엇인가?
    - Residual 연결은 x + F(x)처럼 입력과 변환 결과를 원소별로 더하므로, 두 텐서의 shape이 같아야 한다.

### Day 7 — GPTModel, language modeling loss, greedy generation

1. final_norm 출력과 out_head의 logits는 각각 무엇을 표현하는가?
    - final_norm의 출력은 문맥 정보가 반영된 토큰 벡터를 최종 정규화한 것으로 학습을 안정화하는 역할을 하고, out_head의 logits는 정규화된 토큰 벡터를 받아, 각 위치마다 어휘 수만큼의 실수로 변환하여 특정 토큰을 선택한 결과가 아니라 모든 후보의 점수다.

2. position index가 input과 같은 device에 있어야 하는 이유는 무엇인가?
    - 위치 인덱스로 위치 임베딩을 구하고, 그 결과를 입력의 토큰 임베딩과 더해야 하기 때문이다. torch.arange()는 기본적으로 CPU에 텐서를 만들기 때문에, 입력과 모델이 GPU에 있다면 장치가 달라져 오류가 발생할 수 있다.

3. 학습 전 loss가 ln(vocab_size) 근처인 이유는 무엇인가?
    - 학습 전 모델은 각 토큰 후보에 대략 균등한 확률을 부여하므로, 정답 토큰의 확률은 어휘 수의 역수에 가깝다. 따라서 정답 확률에 음의 로그를 취하는 교차 엔트로피 손실은 ln(vocab_size)에 가까운 값을 갖는다.

4. tiny-batch overfit이 확인하는 것과 확인하지 못하는 것은 무엇인가?
    - 작은 배치의 데이터를 반복 학습해 그 배치의 loss를 충분히 낮출 수 있는지 확인할 수 있지만, 모든 레이어의 gradient가 올바르거나 구현 전체가 정확하다고 보장하지는 못한다.

### Day 8 — 감성 분류 head와 작은 통합 실행

1. 문장 분류에서 마지막 non-pad token을 사용하는 이유는 무엇인가?
    - causal attention mask 설정 때문에 시퀀스에 있는 마지막 토큰이 이전에 있는 모든 토큰의 데이터에 접근할 수 있기 때문에. 단 시퀀스 맨 끝이 padding일 수 있으므로 마지막 non-pad의 위치를 선택한다.

2. out_head를 분류용 Linear로 바꾼 뒤 일부 층만 학습하는 이유는 무엇인가?
    - 신경망 기반 언어 모델에서는 앞쪽 층이 일반적으로 다양한 작업과 데이터셋에 적용할 수 있는 기본적인 언어 구조와 의미를 감지한다. 따라서 마지막에 있는 층만 미세 튜닝하는 것만으로도 새로운 작업에 모델을 적응시키는 데 충분한 경우가 있고, 계산 면에서 더 효율적이다.

3. 사전 학습 loss와 감성 분류 loss의 목적은 어떻게 다른가?
    - 사전 학습은 각 위치의 다음 token을 예측하려는 목적이지만, 감성 분류는 문장별 긍정 및 부정 예측 오류를 줄이기 위함이다.
