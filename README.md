# Stride-k Subsampling: Train-Free Audio Token Reduction for Whisper

[한국어](README.ko.md)

Code for the paper **"Stride-k Subsampling: Train-Free Audio Token Reduction for Whisper"** (EMNLP 2026).

Chanhee Cho, Junhyuk Choi, Bugeun Kim (Chung-Ang University, [ELU Lab](https://www.elulab.kr))

- Paper (ACL Anthology): https://aclanthology.org/2026.emnlp-main.1608/
- Paper (arXiv): https://arxiv.org/abs/2608.30927

## Overview

Train-free audio token reduction for Whisper encoders. Keep every k-th token, `H[::k, :]`, after the
convolutional stem (`k_in`), after the encoder transformer (`k_out`), or at both points. No weights are
added or changed.

```bash
git clone https://github.com/elu-lab/EMNLP2026-Stride-k-Subsampling.git
cd EMNLP2026-Stride-k-Subsampling
pip install -e .        # needs torch and transformers >= 4.43
```

## Whisper

```python
from transformers import AutoProcessor, WhisperForConditionalGeneration
from stride_k import apply_stride_k

processor = AutoProcessor.from_pretrained("openai/whisper-large-v3")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3").eval()
features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features

with apply_stride_k(model, k_in=2, k_out=2):      # 1,500 tokens -> 750 in the encoder -> 375 for the decoder
    ids = model.generate(features, language="en", task="transcribe")
text = processor.batch_decode(ids, skip_special_tokens=True)[0]
```

Without `with`, the stride stays on until `handle.remove()` is called on the returned handle.

## Speech language models

Audio Flamingo 3, Qwen2-Audio and LLaMA-Omni 2. One prompt with one audio per call.

```python
from stride_k import slm_generate

# Qwen2-Audio. `prompt` is the chat-template text that contains the audio placeholder.
inputs = processor(text=prompt, audio=[audio], sampling_rate=16000, return_tensors="pt").to(model.device)
ids = slm_generate(model, inputs, k_in=2, k_out=2, max_new_tokens=64, do_sample=False)   # new tokens only
```

For LLaMA-Omni 2, pass `{"input_features": log_mel, "input_ids": text_ids}`, with a 128-bin log-mel of the
padded 30 s audio, and load the model with `config.speech_generator = None` (text output only).

## Choosing k

The input-side stride is limited by how much neighboring tokens overlap in time, which follows from the
frontend configuration alone.

```python
from stride_k import Frontend, WHISPER

WHISPER.max_stride()      # 2, the largest k that leaves every spectrogram frame in some kept token
WHISPER.overlap_ms(2)     # 25 ms still shared by neighboring kept tokens
WHISPER.gap_ms(4)         # 15 ms heard by no kept token

Frontend(window_ms=25, hop_ms=10, convs=((3, 2), (3, 2), (3, 2))).max_stride()   # 1, Phi-4-MM
```

For Whisper, `k_out=2` is close to baseline at every scale. `k_in=2` suits the larger scales on clean speech
and costs more on small models and noisy audio.

## Building blocks

| Function | Purpose |
|---|---|
| `stride_k(h, k)` | the operation on any `(..., T, D)` tensor |
| `strided_length(n, k1, k2, ...)` | number of tokens left, for ints or length tensors |
| `encode(encoder, features, k_in=, k_out=)` | one encoder pass, returns `[B, T, D]` |
| `slm_inputs(model, inputs, k_in=, k_out=)` | `inputs_embeds` and `attention_mask` for the LLM |

## Limits

- Inference only. Audio must be padded to 30 s, as the Whisper processor does.
- Padding is not masked inside the encoder, as in the experiments. Audio Flamingo 3 and Qwen2-Audio mask it
  in their own `generate`, so `k_in = k_out = 1` here can differ slightly from calling `model.generate`.
- Whisper timestamps and long-form transcription have not been evaluated with a stride.

## Tests

```bash
python -m unittest discover tests      # CPU, small random models, no downloads
```

## Citation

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
