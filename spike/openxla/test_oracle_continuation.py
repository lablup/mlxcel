"""Tests for oracle_continuation.py that need no checkpoint (issue #4248).

Run with the oracle environment (numpy and tokenizers):
    $MLXCEL_ORACLE_PYTHON -m unittest spike/openxla/test_oracle_continuation.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

try:
    import numpy as np
except ModuleNotFoundError as error:
    raise unittest.SkipTest("numpy is not installed") from error

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import oracle_continuation as oc  # noqa: E402

BOS_ID = 2
RESULT = {
    "prompt_text": "p",
    "prompt_ids": [BOS_ID, 5],
    "ref_token_ids": [7, 8],
    "top5_ids": [[7, 3, 1, 0, 4], [8, 7, 1, 0, 4]],
    "top5_logits": [[9.0, 8.5, 1.0, 0.0, -1.0], [4.0, 1.0, 0.5, 0.0, -1.0]],
    "final_logit_softcap": 30.0,
    "decoded": "x",
}


class Gemma4LayoutTests(unittest.TestCase):
    def test_text_names_move_and_towers_are_dropped(self) -> None:
        cases = {
            "language_model.model.layers.3.self_attn.q_proj.weight": (
                "model.language_model.layers.3.self_attn.q_proj.weight"
            ),
            "language_model.model.embed_tokens_per_layer.weight": (
                "model.language_model.embed_tokens_per_layer.weight"
            ),
            "language_model.lm_head.weight": "lm_head.weight",
            "model.language_model.norm.weight": "model.language_model.norm.weight",
            "audio_tower.layers.0.norm_out.weight": None,
            "vision_tower.encoder.layers.0.mlp.up_proj.weight": None,
            "vision_embedder.patch_dense.weight": None,
            "embed_vision.embedding_projection.weight": None,
            "model.embed_audio.embedding_projection.weight": None,
        }
        for name, want in cases.items():
            self.assertEqual(oc._wrapped_tensor_name(name), want, name)

    def test_the_expert_bank_fuses_gate_then_up(self) -> None:
        e, i, h = 2, 3, 4
        gate = np.arange(e * i * h, dtype=np.float32).reshape(e, i, h)
        stem = "model.language_model.layers.0.experts"
        tensors = {
            f"{stem}.switch_glu.gate_proj.weight": gate,
            f"{stem}.switch_glu.up_proj.weight": -gate,
            f"{stem}.switch_glu.down_proj.weight": np.ones((e, h, i), dtype=np.float32),
        }
        oc._fuse_gemma4_experts(tensors)
        self.assertEqual(set(tensors), {f"{stem}.gate_up_proj", f"{stem}.down_proj"})
        # HF: linear(x, gate_up_proj[e]).chunk(2, dim=-1).
        x = np.ones(h, dtype=np.float32)
        got_gate, got_up = np.split(tensors[f"{stem}.gate_up_proj"][1] @ x, 2)
        np.testing.assert_array_equal(got_gate, gate[1] @ x)
        np.testing.assert_array_equal(got_up, -gate[1] @ x)
        self.assertEqual(tensors[f"{stem}.down_proj"].shape, (e, h, i))


class LoadCheckTests(unittest.TestCase):
    def test_a_missing_text_weight_is_refused(self) -> None:
        missing = ["model.language_model.norm.weight", "model.vision_tower.std_bias"]
        with self.assertRaisesRegex(RuntimeError, r"1 missing_keys.*language_model\.norm"):
            oc.check_loaded({"missing_keys": missing, "unexpected_keys": ["x.weight"]})

    def test_a_mismatched_shape_is_refused(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "mismatched_keys"):
            oc.check_loaded({"mismatched_keys": [("model.norm.weight", (4,), (8,))]})

    def test_dropped_towers_are_fine(self) -> None:
        oc.check_loaded({"missing_keys": {"model.audio_tower.output_proj.weight"}})


class PromptTests(unittest.TestCase):
    """The rule of `ensure_bos_post_processor` and `encode_prompt`."""

    def ids(self, prompt: str, config: dict, inserts_bos: bool = False) -> list[int]:
        try:
            from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
            from tokenizers.processors import TemplateProcessing
        except ModuleNotFoundError:
            self.skipTest("tokenizers is not installed")
        vocab = {"[UNK]": 0, "a": 1, "<bos>": BOS_ID, "b": 3}
        tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.add_special_tokens([AddedToken("<bos>", special=True)])
        # Serialized padding must not reach the prompt.
        tok.enable_padding(length=16)
        if inserts_bos:
            tok.post_processor = TemplateProcessing(
                single="<bos> $A", special_tokens=[("<bos>", BOS_ID)]
            )
        with tempfile.TemporaryDirectory() as model:
            tok.save(os.path.join(model, "tokenizer.json"))
            with open(os.path.join(model, "tokenizer_config.json"), "w") as f:
                json.dump({"bos_token": "<bos>", **config}, f)
            return oc.serving_prompt_ids(model, prompt)

    def test_a_gemma_export_without_a_post_processor_gets_the_bos(self) -> None:
        gemma = {"tokenizer_class": "GemmaTokenizer"}
        self.assertEqual(self.ids("a b", gemma), [BOS_ID, 1, 3])
        self.assertEqual(self.ids("a b", {"add_bos_token": True}), [BOS_ID, 1, 3])

    def test_no_bos_unless_the_checkpoint_asks(self) -> None:
        self.assertEqual(self.ids("a", {}), [1])
        opted_out = {"tokenizer_class": "GemmaTokenizer", "add_bos_token": False}
        self.assertEqual(self.ids("a", opted_out), [1])

    def test_the_bos_is_never_doubled(self) -> None:
        gemma = {"tokenizer_class": "GemmaTokenizer"}
        self.assertEqual(self.ids("a", gemma, inserts_bos=True), [BOS_ID, 1])
        self.assertEqual(self.ids("<bos>a", gemma), [BOS_ID, 1])


class ChatPromptTests(unittest.TestCase):
    def test_a_template_renders_one_user_turn_for_a_reply(self) -> None:
        tok = mock.Mock(chat_template="{{ messages }}")
        tok.apply_chat_template.return_value = "<bos>rendered"
        self.assertEqual(oc.chat_prompt_text(tok, "hi"), "<bos>rendered")
        tok.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True
        )

    def test_a_base_checkpoint_keeps_the_raw_prompt(self) -> None:
        self.assertIsNone(oc.chat_prompt_text(mock.Mock(chat_template=None), "hi"))


class LogitTests(unittest.TestCase):
    def test_the_argmax_leads_when_more_than_five_logits_tie(self) -> None:
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("torch is not installed")
        for logits in (torch.full((5000,), 30.0), torch.tensor([1.0, 3.0, 3.0, 2.0, 0.0, -1.0])):
            ids, values = oc.top_logits(logits)
            self.assertEqual(ids[0], int(torch.argmax(logits)))
            self.assertEqual(len(set(ids)), 5)
            self.assertEqual(values, sorted(values, reverse=True))
            self.assertEqual(values, [float(logits[i]) for i in ids])

    def test_the_cap_is_read_from_the_text_config(self) -> None:
        for fields, cap in (
            ({"final_logit_softcapping": 30.0}, 30.0),
            ({"logits_soft_cap": 20}, 20.0),
            ({"final_logit_softcapping": None}, None),
            ({}, None),
        ):
            config = mock.Mock(spec=["get_text_config"])
            config.get_text_config.return_value = type("Text", (), fields)()
            self.assertEqual(oc.final_logit_softcap(config), cap)


class MainTests(unittest.TestCase):
    def run_main(self, root: str, oracle, *extra: str) -> tuple[pathlib.Path, list[str]]:
        """Run ``main`` on a fake quantized checkpoint with ``oracle`` in place
        of the HF run; returns the output path and what is left in the temp dir."""
        model, temp = pathlib.Path(root, "model"), pathlib.Path(root, "tmp")
        model.mkdir()
        temp.mkdir()
        config = {"model_type": "gemma4", "quantization": {"bits": 4, "group_size": 64}}
        (model / "config.json").write_text(json.dumps(config))
        out = pathlib.Path(root, "oracle.json")
        argv = ["oracle", "--model", str(model), "--out", str(out), *extra]

        def fake_dequant(_model: str, target: str, _quant: dict) -> None:
            pathlib.Path(target, "model.safetensors").write_bytes(b"f32")

        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(tempfile, "tempdir", str(temp)),
            mock.patch.object(oc, "dequant_checkpoint", fake_dequant),
            mock.patch.object(oc, "hf_greedy_oracle", oracle),
            mock.patch.object(oc.signal, "signal"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            try:
                oc.main()
            except RuntimeError as error:
                self.assertEqual(str(error), "load failed")
        return out, os.listdir(temp)

    def test_the_margins_are_written_without_a_flag(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            out, left = self.run_main(root, lambda *_: RESULT)
            written = json.loads(out.read_text())
        self.assertEqual(left, [])
        self.assertEqual(written["oracle_kind"], "hf")
        self.assertEqual(written["ref_top2_ids"], [3, 7])
        self.assertEqual(written["ref_top2_gaps"], [0.5, 3.0])
        self.assertEqual(written["ref_top5_ids"], RESULT["top5_ids"])
        self.assertEqual(written["ref_top5_logits"], RESULT["top5_logits"])
        self.assertEqual(written["final_logit_softcap"], 30.0)
        self.assertEqual((written["model_name"], written["token_count"]), ("model", 2))

    def test_the_model_directory_is_never_the_dequant_target(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            os.symlink(os.path.join(root, "model"), os.path.join(root, "alias"))
            with (
                self.assertRaises(SystemExit) as stopped,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.run_main(
                    root, lambda *_: RESULT, "--dequant-dir", os.path.join(root, "alias")
                )
            self.assertEqual(stopped.exception.code, 2)
            self.assertEqual(os.listdir(os.path.join(root, "model")), ["config.json"])

    def test_a_failed_load_leaves_no_dequantized_copy(self) -> None:
        def fail(source: str, *_: object) -> dict:
            self.assertTrue(os.path.exists(os.path.join(source, "model.safetensors")))
            raise RuntimeError("load failed")

        with tempfile.TemporaryDirectory() as root:
            out, left = self.run_main(root, fail)
            self.assertFalse(out.exists())
        self.assertEqual(left, [])


if __name__ == "__main__":
    unittest.main()
