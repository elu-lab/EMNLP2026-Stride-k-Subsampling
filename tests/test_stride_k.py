"""Checks on small randomly initialized models. No download or GPU needed.

    python -m unittest discover tests
"""
import unittest
from types import SimpleNamespace

import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

import stride_k as sk

TINY = dict(d_model=16, encoder_layers=2, encoder_attention_heads=2, encoder_ffn_dim=32, num_mel_bins=8)
AUDIO_TOKEN = 9


def tiny_whisper():
    torch.manual_seed(0)
    config = WhisperConfig(
        **TINY, decoder_layers=1, decoder_attention_heads=2, decoder_ffn_dim=32, vocab_size=20,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=3,
        suppress_tokens=None, begin_suppress_tokens=None,
    )
    return WhisperForConditionalGeneration(config).eval()


def tiny_qwen2_audio():
    torch.manual_seed(0)
    try:
        from transformers import Qwen2AudioConfig, Qwen2AudioForConditionalGeneration

        config = Qwen2AudioConfig(
            audio_config=dict(model_type="qwen2_audio_encoder", **TINY),
            text_config=dict(
                model_type="qwen2", hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=2, vocab_size=20,
            ),
            audio_token_index=AUDIO_TOKEN,
        )
        return Qwen2AudioForConditionalGeneration(config).eval()
    except (ImportError, RuntimeError) as error:  # missing in old transformers, or a broken optional dependency
        raise unittest.SkipTest(f"Qwen2-Audio is not available here: {error}")


def tiny_openai_encoder():
    try:
        from whisper.model import AudioEncoder
    except ImportError as error:
        raise unittest.SkipTest(f"openai-whisper is not available here: {error}")
    torch.manual_seed(0)
    return AudioEncoder(n_mels=8, n_ctx=1500, n_state=16, n_head=2, n_layer=2).eval()


def openai_forward_with_hooks(encoder, features, k_in, k_out):
    table = encoder.positional_embedding
    hooks = [encoder.conv2.register_forward_hook(lambda m, i, out: out[:, :, ::k_in]),
             encoder.ln_post.register_forward_hook(lambda m, i, out: out[:, ::k_out])]
    encoder.positional_embedding = table[: sk.strided_length(1500, k_in)]
    try:
        return encoder(features)
    finally:
        encoder.positional_embedding = table
        for hook in hooks:
            hook.remove()


def forward_with_hooks(encoder, features, k_in, k_out):
    """Stride-k through the library's own forward, as an independent reference for `encode`."""
    if hasattr(encoder, "positional_embedding"):
        return openai_forward_with_hooks(encoder, features, k_in, k_out)
    table = encoder.embed_positions
    short = torch.nn.Embedding.from_pretrained(table.weight[: sk.strided_length(1500, k_in)])
    pooler = getattr(encoder, "avg_pooler", None)
    hooks = [encoder.conv2.register_forward_hook(lambda m, i, out: out[:, :, ::k_in])]
    if pooler is None:
        hooks.append(encoder.layer_norm.register_forward_hook(lambda m, i, out: out[:, ::k_out]))
    else:
        hooks.append(pooler.register_forward_pre_hook(lambda m, i: (i[0][:, :, ::k_out],)))
    encoder.embed_positions = short
    try:
        return encoder(features).last_hidden_state
    finally:
        encoder.embed_positions = table
        for hook in hooks:
            hook.remove()


class Operation(unittest.TestCase):
    def test_keeps_every_kth_token(self):
        h = torch.arange(7).reshape(7, 1)
        self.assertEqual(sk.stride_k(h, 3).flatten().tolist(), [0, 3, 6])
        self.assertEqual(sk.stride_k(h.expand(2, 7, 4), 3).shape, (2, 3, 4))

    def test_length_matches_indexing(self):
        for n in (1, 749, 1500):
            for k_in in range(1, 9):
                for k_out in range(1, 5):
                    kept = torch.zeros(n, 1)[::k_in][::k_out]
                    self.assertEqual(sk.strided_length(n, k_in, k_out), len(kept))

    def test_rejects_bad_stride(self):
        for k in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                sk.stride_k(torch.zeros(4, 1), k)


class FrontendCondition(unittest.TestCase):
    def test_table_1(self):
        expected = {1: (100.0, 0), 2: (62.4, 0), 3: (8.3, 0), 4: (0, 18.7),
                    5: (0, 34.9), 6: (0, 45.7), 7: (0, 53.5), 8: (0, 59.2)}
        for k, ratios in expected.items():
            for got, printed in zip(sk.WHISPER.coverage(k), ratios):
                self.assertAlmostEqual(100 * got, printed, delta=0.0501)  # the table has one decimal

    def test_table_21_and_25(self):
        # R, S, largest k with every frame used, largest k without a gap
        for frontend, expected in [
            (sk.WHISPER, (65, 20, 2, 3)),
            (sk.PHI4_MM, (165, 80, 1, 2)),
            (sk.RAW_WAVEFORM, (25, 20, 1, 1)),
        ]:
            got = (frontend.receptive_field_ms, frontend.spacing_ms,
                   frontend.max_stride(), frontend.max_stride(every_frame_used=False))
            self.assertEqual(got, expected)
        self.assertEqual([f.overlap_ms(2) for f in (sk.WHISPER, sk.PHI4_MM, sk.RAW_WAVEFORM)], [25, 5, 0])
        self.assertEqual(sk.RAW_WAVEFORM.gap_ms(2), 15)


class Encoder(unittest.TestCase):
    @torch.no_grad()
    def check(self, encoder):
        features = torch.randn(2, 8, 3000)
        for k_in, k_out in [(1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (4, 5)]:
            with self.subTest(k_in=k_in, k_out=k_out):
                reference = forward_with_hooks(encoder, features, k_in, k_out)
                torch.testing.assert_close(sk.encode(encoder, features, k_in=k_in, k_out=k_out), reference)

    def test_whisper_matches_library_forward(self):
        self.check(tiny_whisper().get_encoder())

    def test_qwen2_audio_matches_library_forward(self):
        self.check(tiny_qwen2_audio().audio_tower)

    def test_openai_whisper_matches_library_forward(self):
        self.check(tiny_openai_encoder())

    def test_rejects_unpadded_input(self):
        with self.assertRaises(ValueError):
            sk.encode(tiny_whisper().get_encoder(), torch.randn(1, 8, 1000), k_in=2)


class ApplyToWhisper(unittest.TestCase):
    def setUp(self):
        self.model = tiny_whisper()
        self.features = torch.randn(1, 8, 3000)

    def encoder_length(self):
        return self.model.get_encoder()(self.features).last_hidden_state.shape[1]

    def test_generate_and_restore(self):
        options = dict(max_new_tokens=5, do_sample=False)
        before = self.model.generate(self.features, **options)
        with sk.apply_stride_k(self.model, k_in=2, k_out=2):
            self.assertEqual(self.encoder_length(), 375)
            self.model.generate(self.features, **options)
        self.assertEqual(self.encoder_length(), 1500)
        self.assertNotIn("forward", self.model.get_encoder().__dict__)
        self.assertTrue(torch.equal(self.model.generate(self.features, **options), before))

    def test_keeps_a_previous_wrapper(self):
        encoder = self.model.get_encoder()
        encoder.forward = wrapper = encoder.forward
        sk.apply_stride_k(self.model, k_out=2).remove()
        self.assertIs(encoder.forward, wrapper)

    def test_misuse_raises(self):
        with self.assertRaises(ValueError):
            sk.apply_stride_k(self.model, k_in=0)
        with sk.apply_stride_k(self.model, k_in=2):
            with self.assertRaises(RuntimeError):
                sk.apply_stride_k(self.model, k_in=2)
            with self.assertRaises(NotImplementedError):
                self.model.get_encoder()(self.features, output_hidden_states=True)

    def test_rejects_speech_language_model(self):
        with self.assertRaises(TypeError):
            sk.apply_stride_k(tiny_qwen2_audio(), k_in=2)


class SpeechLanguageModel(unittest.TestCase):
    def test_token_count(self):
        # 30 s of audio, Section 3.6: 375 encoder tokens become 187 LLM tokens
        self.assertEqual(sk.num_audio_tokens(3000), 750)
        self.assertEqual(sk.num_audio_tokens(3000, k_in=2, k_out=2), 187)
        self.assertEqual(sk.num_audio_tokens(torch.tensor([3000, 1]), k_in=2).tolist(), [375, 0])

    @torch.no_grad()
    def test_replaces_placeholders(self):
        model = tiny_qwen2_audio()
        mel_frames = 1001
        mask = (torch.arange(3000) < mel_frames).long().unsqueeze(0)
        ids = torch.tensor([[5, 6] + [AUDIO_TOKEN] * sk.num_audio_tokens(mel_frames) + [7]])
        inputs = dict(input_ids=ids, input_features=torch.randn(1, 8, 3000), feature_attention_mask=mask)
        for k_in, k_out, n_audio in [(1, 1, 250), (2, 1, 125), (2, 2, 63)]:
            embeds = sk.slm_inputs(model, inputs, k_in=k_in, k_out=k_out)["inputs_embeds"][0]
            text = model.get_input_embeddings()(torch.tensor([5, 6, 7]))
            audio = model.multi_modal_projector(
                sk.encode(model.audio_tower, inputs["input_features"], k_in=k_in, k_out=k_out))[0, :n_audio]
            self.assertTrue(torch.equal(embeds, torch.cat([text[:2], audio, text[2:]])))
        new = sk.slm_generate(model, inputs, k_in=2, k_out=2, max_new_tokens=4, min_new_tokens=4, do_sample=False)
        self.assertEqual(new.shape, (1, 4))

        with self.assertRaises(ValueError):
            sk.slm_inputs(model, {**inputs, "input_ids": torch.tensor([[5, 6]])})
        with self.assertRaises(ValueError):
            sk.slm_inputs(model, {**inputs, "input_ids": torch.tensor([[AUDIO_TOKEN, 5, AUDIO_TOKEN]])})

    @torch.no_grad()
    def test_llama_omni2_puts_audio_before_text(self):
        encoder = tiny_openai_encoder()
        projector = SimpleNamespace(
            k=5, linear1=torch.nn.Linear(80, 32), relu=torch.nn.ReLU(), linear2=torch.nn.Linear(32, 12))
        embed = torch.nn.Embedding(20, 12)
        model = SimpleNamespace(
            get_input_embeddings=lambda: embed,
            model=SimpleNamespace(speech_encoder=encoder, speech_projector=projector))
        features, ids = torch.randn(1, 8, 3000), torch.tensor([[5, 6, 7]])
        got = sk.slm_inputs(model, dict(input_features=features, input_ids=ids), k_in=2, k_out=2)
        embeds = got["inputs_embeds"][0]
        self.assertEqual(embeds.shape, (75 + 3, 12))  # Section 3.6: 375 encoder tokens become 75
        self.assertEqual(got["attention_mask"].shape, (1, 78))
        self.assertTrue(torch.equal(embeds[75:], embed(ids[0])))
        # the second audio embedding comes from encoder tokens 5 to 9, concatenated
        five = sk.encode(encoder, features, k_in=2, k_out=2)[0, 5:10].flatten()
        torch.testing.assert_close(embeds[1], projector.linear2(projector.linear1(five).relu()))


if __name__ == "__main__":
    unittest.main()
