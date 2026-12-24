"""Stride-k inside Whisper-based speech language models (thesis Section 3.6).

Supports Audio Flamingo 3, Qwen2-Audio and LLaMA-Omni 2. The encoder is strided, its output goes
through the model's own projector, and the LLM generates from the resulting input embeddings.
"""
import torch

from .encoder import encode
from .ops import strided_length


def num_audio_tokens(mel_frames, *, k_in=1, k_out=1):
    """LLM audio tokens for `mel_frames` non-padding mel frames in Audio Flamingo 3 and Qwen2-Audio."""
    conv2_tokens = strided_length(mel_frames, 2)
    return strided_length(conv2_tokens, k_in, k_out) // 2  # average pooling over two tokens


@torch.no_grad()
def slm_inputs(model, inputs, *, k_in=1, k_out=1):
    """Build `inputs_embeds` and `attention_mask` for the LLM from one prompt with one audio.

    Audio Flamingo 3, Qwen2-Audio : `inputs` is the output of the model's processor. Its run of audio
        placeholders is replaced by the strided audio embeddings, which are fewer.
    LLaMA-Omni 2 : `inputs` holds `input_features`, the 128-bin log-mel of the padded 30 s audio, and
        `input_ids`, the text prompt. The audio embeddings are placed before the text.
    """
    input_ids = inputs["input_ids"]
    if input_ids.shape[0] != 1:
        raise ValueError(f"expected a single prompt, got a batch of {input_ids.shape[0]}")
    features = inputs["input_features"]
    text = model.get_input_embeddings()(input_ids)[0]

    if hasattr(model, "audio_tower"):
        audio = model.multi_modal_projector(encode(model.audio_tower, features, k_in=k_in, k_out=k_out))
        mask = inputs["input_features_mask"] if "input_features_mask" in inputs else inputs["feature_attention_mask"]
        # Audio Flamingo 3 splits audio longer than 30 s into windows, one per row.
        kept = num_audio_tokens(mask.sum(-1), k_in=k_in, k_out=k_out).tolist()
        audio = torch.cat([row[:n] for row, n in zip(audio, kept)])
        start, end = _placeholder_span(input_ids[0], _audio_token_id(model.config))
    else:
        audio = encode(model.model.speech_encoder, features, k_in=k_in, k_out=k_out)
        audio = _project_concat(model.model.speech_projector, audio)[0]
        start = end = 0

    embeds = torch.cat([text[:start], audio.to(text), text[end:]]).unsqueeze(0)
    return {
        "inputs_embeds": embeds,
        "attention_mask": torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device),
    }


def slm_generate(model, inputs, *, k_in=1, k_out=1, **generate_kwargs):
    """Generate with stride-k applied inside the speech encoder. Returns only the new token ids.

    `inputs` is described in `slm_inputs`; other keyword arguments go to `generate`.
    """
    llm_inputs = slm_inputs(model, inputs, k_in=k_in, k_out=k_out)
    if hasattr(model, "audio_tower"):
        return model.language_model.generate(**llm_inputs, **generate_kwargs)
    return _generate_llama_omni2(model, llm_inputs, generate_kwargs)


def _audio_token_id(config):
    token_id = getattr(config, "audio_token_id", None)
    return config.audio_token_index if token_id is None else token_id


def _placeholder_span(input_ids, token_id):
    positions = (input_ids == token_id).nonzero().flatten().tolist()
    if not positions:
        raise ValueError("the prompt has no audio placeholder tokens")
    start, end = positions[0], positions[-1] + 1
    if end - start != len(positions):
        raise ValueError("the prompt has more than one audio, only one is supported")
    return start, end


def _project_concat(projector, h):
    """LLaMA-Omni 2 projector: concatenate every `projector.k` tokens, then two linear layers."""
    batch, length, dim = h.shape
    groups = length // projector.k
    h = h[:, : groups * projector.k].reshape(batch, groups, projector.k * dim)
    return projector.linear2(projector.relu(projector.linear1(h)))


def _generate_llama_omni2(model, llm_inputs, generate_kwargs):
    # Its own generate() rejects inputs_embeds and its _sample() expects a speech output streamer.
    # Text-only decoding therefore uses the plain Hugging Face versions of both.
    from transformers import GenerationMixin

    previous = model.__dict__.get("_sample")
    model._sample = GenerationMixin._sample.__get__(model)
    try:
        return GenerationMixin.generate(model, **llm_inputs, **generate_kwargs)
    finally:
        if previous is None:
            del model._sample
        else:
            model._sample = previous
