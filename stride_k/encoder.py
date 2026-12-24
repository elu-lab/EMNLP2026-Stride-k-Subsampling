"""Stride-k inside a Whisper-style encoder (thesis Sections 3.3 to 3.5)."""
import inspect

import torch.nn.functional as F

from .ops import stride_k


def encode(encoder, input_features, *, k_in=1, k_out=1):
    """Run `encoder` on log-mel features, keeping every k-th token at two positions.

    k_in  : after the convolutional stem, before the positional embedding (Algorithm 1)
    k_out : after the encoder transformer (Algorithm 2)

    k_in = k_out = 2 is compound stride-2, which turns 1,500 tokens into 375.

    encoder        : the encoder of a Hugging Face Whisper, Qwen2-Audio or Audio Flamingo 3 model, or an
                     openai-whisper AudioEncoder (used by LLaMA-Omni 2)
    input_features : [B, n_mels, 3000], padded to 30 s

    Returns [B, T, D]. Qwen2-Audio and Audio Flamingo 3 end their encoder with average pooling over
    two tokens, which is applied after k_out and halves T once more.

    This is an inference path. Padding is not masked, and dropout and LayerDrop are not applied.
    """
    is_hf = hasattr(encoder, "embed_positions")
    positions = encoder.embed_positions.weight if is_hf else encoder.positional_embedding

    h = input_features.to(encoder.conv1.weight)
    h = F.gelu(encoder.conv1(h))
    h = F.gelu(encoder.conv2(h))
    h = h.permute(0, 2, 1)
    if h.shape[1] != len(positions):
        raise ValueError(
            f"expected input padded to {len(positions)} tokens, got {h.shape[1]} "
            f"from features of shape {tuple(input_features.shape)}"
        )

    h = stride_k(h, k_in)
    # The shortened sequence takes the first rows of the table, without interpolation.
    h = h + positions[: h.shape[1]].to(h)

    if not is_hf:
        for block in encoder.blocks:
            h = block(h)
        return stride_k(encoder.ln_post(h), k_out)

    for layer in encoder.layers:
        h = _run_hf_layer(layer, h)
    pooler = getattr(encoder, "avg_pooler", None)
    if pooler is None:
        return stride_k(encoder.layer_norm(h), k_out)
    h = stride_k(h, k_out)
    return encoder.layer_norm(pooler(h.permute(0, 2, 1)).permute(0, 2, 1))


def _run_hf_layer(layer, h):
    # Older transformers releases require layer_head_mask, newer ones no longer accept it.
    takes_head_mask = "layer_head_mask" in inspect.signature(layer.forward).parameters
    extra = {"layer_head_mask": None} if takes_head_mask else {}
    out = layer(h, attention_mask=None, **extra)
    return out[0] if isinstance(out, tuple) else out


def apply_stride_k(model, *, k_in=1, k_out=1):
    """Make a Hugging Face Whisper model use stride-k, so that `model.generate` works as usual.

    No weight is changed. Undo with `.remove()` on the returned handle, or use it as a context manager:

        with apply_stride_k(model, k_in=2, k_out=2):
            ids = model.generate(input_features, language="en", task="transcribe")

    For speech language models use `stride_k.slm_generate`, which also fixes the audio token count.
    """
    if getattr(getattr(model, "config", None), "model_type", None) != "whisper":
        raise TypeError(f"{type(model).__name__} is not a Hugging Face Whisper model")
    return _StrideHandle(model.get_encoder(), k_in, k_out)


class _StrideHandle:
    def __init__(self, encoder, k_in, k_out):
        from transformers.modeling_outputs import BaseModelOutput

        stride_k(encoder.embed_positions.weight, k_in)  # reject a bad stride here, not at the first call
        stride_k(encoder.embed_positions.weight, k_out)
        if getattr(encoder, "_stride_k_applied", False):
            raise RuntimeError("stride-k is already applied to this model, call .remove() first")

        def forward(input_features, output_attentions=None, output_hidden_states=None, return_dict=None, **kwargs):
            if output_attentions or output_hidden_states:
                raise NotImplementedError("the stride-k encoder returns only the last hidden state")
            h = encode(encoder, input_features, k_in=k_in, k_out=k_out)
            return (h,) if return_dict is False else BaseModelOutput(last_hidden_state=h)

        self._encoder = encoder
        # Set only when something else (such as accelerate) has already wrapped forward.
        self._previous = encoder.__dict__.get("forward")
        encoder.forward = forward
        encoder._stride_k_applied = True

    def remove(self):
        if self._encoder is None:
            return
        if self._previous is None:
            del self._encoder.forward
        else:
            self._encoder.forward = self._previous
        self._encoder._stride_k_applied = False
        self._encoder = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
