# Stride-k Subsampling: Train-Free Audio Token Reduction for Whisper

논문 **"Stride-k Subsampling: Train-Free Audio Token Reduction for Whisper"** (EMNLP 2026)의 코드입니다.

Chanhee Cho, Junhyuk Choi, Bugeun Kim (중앙대학교 [ELU Lab](https://www.elulab.kr))

- 논문 (ACL Anthology): https://aclanthology.org/2026.emnlp-main.1608/
- 논문 (arXiv): https://arxiv.org/abs/2608.30927

[English](README.md)

추가 학습 없이 Whisper 인코더의 오디오 토큰 수를 줄이는 패키지입니다. k개마다 토큰 하나만 남기는 연산
`H[::k, :]`를 convolution stem 뒤(`k_in`), 인코더 transformer 뒤(`k_out`), 또는 두 곳 모두에 적용합니다.
가중치를 추가하거나 바꾸지 않습니다.

```bash
git clone https://github.com/elu-lab/EMNLP2026-Stride-k-Subsampling.git
cd EMNLP2026-Stride-k-Subsampling
pip install -e .        # torch와 transformers >= 4.43 필요
```

## Whisper

```python
from transformers import AutoProcessor, WhisperForConditionalGeneration
from stride_k import apply_stride_k

processor = AutoProcessor.from_pretrained("openai/whisper-large-v3")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3").eval()
features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features

with apply_stride_k(model, k_in=2, k_out=2):      # 토큰 1,500개 -> 인코더 안에서 750개 -> 디코더 입력 375개
    ids = model.generate(features, language="en", task="transcribe")
text = processor.batch_decode(ids, skip_special_tokens=True)[0]
```

`with` 없이 호출하면 반환된 핸들에서 `handle.remove()`를 부를 때까지 stride가 계속 적용됩니다.

## 음성 언어 모델

Audio Flamingo 3, Qwen2-Audio, LLaMA-Omni 2를 지원합니다. 한 번에 프롬프트 하나와 오디오 하나를 처리합니다.

```python
from stride_k import slm_generate

# Qwen2-Audio 예시. `prompt`는 오디오 자리표시자가 들어 있는 chat template 텍스트입니다.
inputs = processor(text=prompt, audio=[audio], sampling_rate=16000, return_tensors="pt").to(model.device)
ids = slm_generate(model, inputs, k_in=2, k_out=2, max_new_tokens=64, do_sample=False)   # 새로 생성된 토큰만 반환
```

LLaMA-Omni 2에는 `{"input_features": log_mel, "input_ids": text_ids}`를 넘깁니다. `log_mel`은 30초로 패딩한
오디오의 128-bin log-mel입니다. 모델은 `config.speech_generator = None`으로 불러와야 하며, 텍스트만 출력합니다.

## k 고르기

입력측 stride를 얼마나 키울 수 있는지는 이웃한 토큰이 시간상 얼마나 겹치는지에 달려 있습니다. 이 값은
프론트엔드 설정만으로 계산할 수 있습니다.

```python
from stride_k import Frontend, WHISPER

WHISPER.max_stride()      # 2, 모든 스펙트로그램 프레임이 남은 토큰 중 하나에는 들어가는 가장 큰 k
WHISPER.overlap_ms(2)     # 25, 남은 이웃 토큰끼리 여전히 겹치는 구간(ms)
WHISPER.gap_ms(4)         # 15, 남은 토큰 어디에도 들어가지 않는 구간(ms)

Frontend(window_ms=25, hop_ms=10, convs=((3, 2), (3, 2), (3, 2))).max_stride()   # 1, Phi-4-MM
```

Whisper에서 `k_out=2`는 모든 모델 크기에서 baseline에 가까운 성능을 냅니다. `k_in=2`는 깨끗한 음성을 큰 모델로
처리할 때 적합하고, 작은 모델이나 잡음이 있는 음성에서는 성능이 더 많이 떨어집니다.

## 구성 함수

| 함수 | 역할 |
|---|---|
| `stride_k(h, k)` | `(..., T, D)` 모양의 텐서에 stride-k 연산 적용 |
| `strided_length(n, k1, k2, ...)` | 적용 후 남는 토큰 수. 정수와 길이 텐서 모두 가능 |
| `encode(encoder, features, k_in=, k_out=)` | 인코더를 한 번 실행하고 `[B, T, D]` 반환 |
| `slm_inputs(model, inputs, k_in=, k_out=)` | LLM에 넣을 `inputs_embeds`와 `attention_mask` 생성 |

## 제한 사항

- 추론 전용입니다. 오디오는 Whisper processor가 하는 것처럼 30초로 패딩되어 있어야 합니다.
- 논문 실험과 같이 인코더 안에서 패딩을 마스킹하지 않습니다. Audio Flamingo 3와 Qwen2-Audio의 기본 `generate`는
  패딩을 마스킹하므로, 여기서 `k_in = k_out = 1`로 얻은 결과는 `model.generate`의 결과와 조금 다를 수 있습니다.
- Whisper의 타임스탬프 출력과 긴 오디오 전사(long-form)는 stride를 적용한 상태로 평가하지 않았습니다.

## 테스트

```bash
python -m unittest discover tests      # CPU에서 작은 랜덤 모델로 실행, 다운로드 없음
```

## 인용

```bibtex
@inproceedings{cho-etal-2026-stride,
    title = "Stride-k Subsampling: Train-Free Audio Token Reduction for Whisper",
    author = "Cho, Chanhee  and
      Choi, Junhyuk  and
      Kim, Bugeun",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.1608/",
    doi = "10.18653/2026.emnlp-main.1608",
    pages = "36572--36599"
}
```
