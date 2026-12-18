"""Grab layer (serve/grab_api.py): /tokenize, /detokenize and /completion.  python -m unittest serve.test_grab_api

Runs on a MockEngine with the byte tokenizer, no GPU and no model.
"""
from __future__ import annotations

import json
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from serve import grab_api
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, LPLines, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ChatTemplate(ROOT / "serve" / "chat_template.jinja")


class Tokenizer(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    ALWAYS = ("<think>", "</think>")                 # matched even without parse_special, like the real <think>

    @property
    def tokens(self):
        return [None] * (256 + len(self.SPECIALS))

    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class LpEngine(MockEngine):
    """Writes the LP line the Flash-Next engine writes: the chosen token's logprob, then K alternatives that leave
    the chosen one out, and says logit_bias=1 as that engine does."""
    info = {"logit_bias": 1}

    def __init__(self, tok, script):
        super().__init__(tok, script, max_context=4096)
        self.sampling = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.sampling, self.lp_lines = dict(sampling or {}), LPLines(cancel)
        for t in super().generate(ids, max_new, sampling, cancel, embeddings):
            self.lp_lines.append((t, "LP -0.100000 65:-0.500000 66:-2.000000 67:-3.000000\n"))
            yield t


class PolyLike(LpEngine):
    """An engine that reports as strata-poly does (co_read in its INFO): it writes no LP lines."""
    info = {"co_read": 1, "sessions": 1, "logit_bias": 1}


class Base(unittest.TestCase):
    engine_cls = LpEngine
    script = "Hello"

    def setUp(self):
        self.tok = Tokenizer()
        self.engine = self.engine_cls(self.tok, self.script)
        self.svc = Service(self.engine, self.tok, TEMPLATE)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())


class Tokenize(Base):
    def test_text_is_plain_even_where_it_spells_a_special(self):
        code, out = self.post("/tokenize", {"content": "a<think>b<|im_end|>"})
        self.assertEqual(code, 200)
        self.assertEqual(out["tokens"], list(b"a<think>b<|im_end|>"))     # bytes, no special id

    def test_pieces(self):
        code, out = self.post("/tokenize", {"content": "é", "with_pieces": True})
        self.assertEqual(code, 200)
        self.assertEqual(out["tokens"], [{"id": 0xC3, "piece": [0xC3]}, {"id": 0xA9, "piece": [0xA9]}])

    def test_detokenize(self):
        code, out = self.post("/detokenize", {"tokens": list("Café".encode())})
        self.assertEqual((code, out), (200, {"content": "Café"}))

    def test_detokenize_refuses_ids_outside_the_vocabulary(self):
        code, out = self.post("/detokenize", {"tokens": [1, 99999]})
        self.assertEqual(code, 400)
        self.assertIn("tokens", out["error"]["message"])


class Completion(Base):
    def test_raw_prompt_has_no_template(self):
        code, out = self.post("/completion", {"prompt": "Say: ", "n_predict": 10, "temperature": 0})
        self.assertEqual(code, 200, out)
        self.assertEqual(out["content"], "Hello")
        self.assertEqual(self.engine.last_prompt, list(b"Say: "))        # no <|im_start|>, no roles
        self.assertEqual(out["tokens_evaluated"], 5)
        self.assertEqual(out["stop_type"], "eos")
        self.assertNotIn("completion_probabilities", out)

    def test_specials_in_a_text_prompt_stay_text(self):
        code, _ = self.post("/completion", {"prompt": "<|im_start|>x<think>", "n_predict": 1})
        self.assertEqual(code, 200)
        self.assertTrue(all(t < 256 for t in self.engine.last_prompt))

    def test_mixed_prompt_keeps_ids(self):
        code, _ = self.post("/completion", {"prompt": [256, "hi", 257], "n_predict": 1})
        self.assertEqual(code, 200)
        self.assertEqual(self.engine.last_prompt, [256, ord("h"), ord("i"), 257])

    def test_n_probs_gives_ids_and_the_real_top_k(self):
        code, out = self.post("/completion", {"prompt": [1, 2, 3], "n_predict": 1, "n_probs": 2,
                                              "temperature": 0})
        self.assertEqual(code, 200, out)
        self.assertEqual(out["stop_type"], "limit")
        self.assertEqual(out["tokens"], [ord("H")])
        (p,) = out["completion_probabilities"]
        self.assertEqual((p["id"], p["token"], p["logprob"]), (ord("H"), "H", -0.1))
        self.assertEqual([x["id"] for x in p["top_logprobs"]], [ord("H"), 65])   # the chosen token is among them
        self.assertEqual(self.engine.sampling.get("top_logprobs"), 2)

    def test_n_probs_is_capped(self):
        """An engine that does not report logprobs_max (Flash-Next) keeps the cap of 20."""
        code, out = self.post("/completion", {"prompt": "x", "n_predict": 1, "n_probs": 4096})
        self.assertEqual(code, 200, out)
        self.assertEqual(out["n_probs_limit"], grab_api.MAX_PROBS)
        self.assertEqual(self.engine.sampling.get("top_logprobs"), grab_api.MAX_PROBS)
        self.assertNotIn(grab_api.WIDE_KEY, self.engine.sampling)

    def test_llama_bias_is_clamped_and_sent(self):
        code, out = self.post("/completion", {"prompt": "x", "n_predict": 1, "logit_bias": [[97, 1000]]})
        self.assertEqual(code, 200, out)
        self.assertEqual(self.engine.sampling.get("logit_bias"), [[97, 100.0]])

    def test_stop_word(self):
        code, out = self.post("/completion", {"prompt": "x", "n_predict": 10, "stop": ["ll"]})
        self.assertEqual(code, 200, out)
        self.assertEqual((out["content"], out["stop_type"], out["stopping_word"]), ("He", "word", "ll"))

    def test_bad_requests(self):
        for body in ({"prompt": ""}, {"prompt": [-1]}, {"prompt": 5}, {"prompt": "x", "n_probs": -1},
                     {"prompt": "x", "stream": True}, {"prompt": "x", "n_predict": 10 ** 6}):
            code, out = self.post("/completion", body)
            self.assertEqual(code, 400, body)
            self.assertIn("message", out["error"])

    def test_chat_still_works(self):
        req = urllib.request.Request(self.base + "/v1/chat/completions", json.dumps(
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20,
             "chat_template_kwargs": {"enable_thinking": False}}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            self.assertEqual(json.loads(r.read())["choices"][0]["message"]["content"], "Hello")


class Poly(Base):
    engine_cls = PolyLike

    def test_no_probabilities_is_a_400_not_an_empty_list(self):
        code, out = self.post("/completion", {"prompt": "x", "n_predict": 1, "n_probs": 5})
        self.assertEqual(code, 400)
        self.assertIn("strata-poly", out["error"]["message"])

    def test_text_still_works(self):
        code, out = self.post("/completion", {"prompt": "x", "n_predict": 3})
        self.assertEqual((code, out["content"]), (200, "Hel"))

    def test_an_engine_that_says_logprobs_1_is_trusted(self):
        self.engine.info = {"co_read": 1, "logprobs": 1}
        code, out = self.post("/completion", {"prompt": "x", "n_predict": 1, "n_probs": 1})
        self.assertEqual(code, 200, out)


class PolyWithLp(LpEngine):
    """strata-poly with the Grab layer's LP lines (engine/src/poly/grab_lp.hpp): logprobs=1 in its INFO, and the
    top K may hold the chosen token itself, as the engine itself writes them."""
    info = {"co_read": 1, "sessions": 1, "logit_bias": 1, "logprobs": 1}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.sampling, self.lp_lines = dict(sampling or {}), LPLines(cancel)
        for t in MockEngine.generate(self, ids, max_new, sampling, cancel, embeddings):
            self.lp_lines.append((t, f"LP -0.100000 {t}:-0.100000 33:-3.000000\n"))
            yield t


class PolyLp(Base):
    engine_cls = PolyWithLp

    def test_wide_n_probs_only_with_logprobs_max(self):
        """The engine says logprobs_max=4096: /completion asks for K above 20 through WIDE_KEY, and the GEN line
        carries it; the OpenAI fields stay within 20."""
        self.engine.info = {**PolyWithLp.info, "logprobs_max": 4096}
        code, out = self.post("/completion", {"prompt": "x", "n_predict": 1, "n_probs": 4096})
        self.assertEqual(code, 200, out)
        self.assertEqual(out["n_probs_limit"], 4096)
        self.assertEqual(self.engine.sampling.get("top_logprobs"), grab_api.MAX_PROBS)
        self.assertEqual(self.engine.sampling.get(grab_api.WIDE_KEY), (4096,))
        from serve.server import StrataEngine
        self.assertIn(" logprobs=4096", StrataEngine.sampling_keys(self.engine.sampling))
        code, out = self.post("/completion", {"prompt": "x", "n_predict": 1, "n_probs": 100000})
        self.assertEqual(out["n_probs_limit"], grab_api.WIDE_MAX_PROBS)

    def test_actual_width_for_short_lp_lines(self):
        for k in (2, 4, 16):
            code, out = self.post("/completion", {"prompt": "x", "n_predict": 1, "n_probs": k})
            self.assertEqual(code, 200)
            self.assertEqual((out["n_probs_limit"], out["n_probs"]), (k, 2))
            self.assertEqual(len({x["id"] for x in out["completion_probabilities"][0]["top_logprobs"]}), 2)

    def test_engine_cap_below_the_request(self):
        self.engine.info = {**PolyWithLp.info, "logprobs_max": 50}
        code, out = self.post("/completion", {"prompt": "x", "n_predict": 1, "n_probs": 4096})
        self.assertEqual((code, out["n_probs_limit"]), (200, 50))

    def test_a_client_cannot_widen_chat_logprobs(self):
        """WIDE_KEY's value is a tuple: the same key in a JSON request (a list) does not reach the GEN line."""
        self.engine.info = {**PolyWithLp.info, "logprobs_max": 4096}
        code, out = self.post("/v1/chat/completions", {
            "model": "strata", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
            "logprobs": True, "top_logprobs": 20, grab_api.WIDE_KEY: [4096],
            "chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(code, 200, out)
        from serve.server import StrataEngine
        keys = StrataEngine.sampling_keys(self.engine.sampling)
        self.assertIn(" logprobs=20", keys)
        self.assertNotIn("logprobs=4096", keys)
        self.assertIsNone(grab_api.wide_k({grab_api.WIDE_KEY: [4096]}))

    def test_n_probs_on_poly(self):
        code, out = self.post("/completion", {"prompt": "x", "n_predict": 2, "n_probs": 2})
        self.assertEqual(code, 200, out)
        self.assertEqual(self.engine.sampling.get("top_logprobs"), 2)
        first = out["completion_probabilities"][0]
        self.assertEqual(first["id"], ord("H"))
        ids = [e["id"] for e in first["top_logprobs"]]
        self.assertEqual(ids, [ord("H"), 33])        # the chosen token once, not twice

    def test_chat_logprobs_on_poly(self):
        code, out = self.post("/v1/chat/completions", {
            "model": "strata", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2,
            "logprobs": True, "top_logprobs": 2,
            "chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(code, 200, out)
        content = out["choices"][0]["logprobs"]["content"]
        self.assertEqual(len(content), 2)
        self.assertAlmostEqual(content[0]["logprob"], -0.1)


def dist(prefix):
    """A stand-in model: the log-probabilities of a few ids after `prefix` (sorted, the most likely first)."""
    h = sum((i + 1) * t for i, t in enumerate(prefix)) % 7
    return [(65 + (h + j) % 5, round(-0.25 * (j + 1) - 0.01 * h, 6)) for j in range(4)]


def entries(head, prefix, token):
    """The line grab_lp.hpp writes: the token's own logprob (or -50 when it is not among them), then the top ones."""
    d = dict(dist(prefix))
    return f"{head} {d.get(token, -50.0):.6f} " + " ".join(f"{i}:{v:.6f}" for i, v in dist(prefix)) + "\n"


class PolyPromptEngine(PolyWithLp):
    """strata-poly started with --grab-prompt-probs: prompt_logprobs=1 in its INFO, PLP lines for plogprobs=K
    pfrom=F (one for each prompt position from F, as the engine's line reader keeps them), and the LP line of a
    one-token reply from the same stand-in model, so both ways of asking can be compared."""
    info = {"co_read": 1, "sessions": 1, "logit_bias": 1, "logprobs": 1, "logprobs_max": 4096, "prompt_logprobs": 1}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.sampling, self.lp_lines = dict(sampling or {}), LPLines(cancel)
        self.calls = getattr(self, "calls", 0) + 1
        keys = __import__("serve.server", fromlist=["StrataEngine"]).StrataEngine.sampling_keys(self.sampling)
        self.keys = keys
        p = self.sampling.get(grab_api.PROMPT_KEY)
        if p:
            for pos in range(p[1], len(ids)):
                grab_api.prompt_line(cancel, entries(f"PLP {pos}", ids[:pos], ids[pos]))
            grab_api.prompt_line(cancel, entries(f"PLP {p[1]}", ids[:p[1]], ids[p[1]]))   # read twice: counted once
        t = dist(ids)[0][0]
        self.lp_lines.append((t, entries("LP", ids, t)))
        yield t


class PromptRows(unittest.TestCase):
    """Exercise the native row reader without loading a tokenizer or starting a model."""

    def row(self, line, k=2):
        svc = SimpleNamespace(tok=Tokenizer(), stop_ids=set())
        return grab_api.IdEntries(svc, k).prompt({1: line}, [2, 9], 1)[0]

    def test_incomplete_or_duplicate_candidates_fail_the_row(self):
        for line in ("PLP 1 -17.5", "PLP 1 -17.5 3:-0.2", "PLP 1 -17.5 3:-0.2 3:-0.4"):
            with self.subTest(line=line), self.assertRaisesRegex(RuntimeError, "position 1"):
                self.row(line)

    def test_target_score_is_independent_of_k(self):
        for k in (1, 2):
            row = self.row("PLP 1 -17.5 3:-0.2 4:-0.4", k)
            self.assertEqual((row["pos"], row["id"], row["logprob"]), (1, 9, -17.5))
            self.assertEqual([v["id"] for v in row["top_logprobs"]], [3, 4][:k])


class PromptProbs(Base):
    engine_cls = PolyPromptEngine

    def test_one_pass_gives_what_one_request_a_token_gives(self):
        """The lab's question: the top K before each answer token.  One request with n_prompt_probs gives the same
        ids and numbers as a request for each token with n_probs."""
        a, b = [104, 105, 32], [65, 66, 67, 68, 69]
        code, one = self.post("/completion", {"prompt": a + b, "n_predict": 1, "n_prompt_probs": 4,
                                              "prompt_probs_from": len(a)})
        self.assertEqual(code, 200, one)
        self.assertEqual(self.engine.calls, 1)
        self.assertIn(f" plogprobs=4 pfrom={len(a)}", self.engine.keys)
        self.assertEqual([e["pos"] for e in one["prompt_probabilities"]], list(range(len(a), len(a) + len(b))))
        for k in range(len(b)):
            code, each = self.post("/completion", {"prompt": a + b[:k], "n_predict": 1, "n_probs": 4})
            self.assertEqual(code, 200, each)
            want = [(e["id"], e["logprob"]) for e in each["completion_probabilities"][0]["top_logprobs"]]
            got = one["prompt_probabilities"][k]
            self.assertEqual([(e["id"], e["logprob"]) for e in got["top_logprobs"]], want)
            self.assertEqual(got["id"], b[k])
            self.assertEqual(got["logprob"], dict(dist(a + b[:k])).get(b[k], -50.0))

    def test_the_prompt_token_is_not_added_to_the_top(self):
        code, out = self.post("/completion", {"prompt": [104, 1, 2], "n_predict": 1, "n_prompt_probs": 2})
        self.assertEqual(code, 200, out)
        first = out["prompt_probabilities"][0]
        self.assertEqual((first["pos"], first["id"], first["logprob"]), (1, 1, -50.0))
        self.assertEqual(len(first["top_logprobs"]), 2)
        self.assertNotIn(1, [e["id"] for e in first["top_logprobs"]])
        self.assertEqual(out["n_prompt_probs"], 2)

    def test_refusals(self):
        for body, word in (({"prompt": "ab", "n_prompt_probs": -1}, "n_prompt_probs"),
                           ({"prompt": "ab", "n_prompt_probs": True}, "n_prompt_probs"),
                           ({"prompt": "ab", "n_prompt_probs": 2, "prompt_probs_from": 0}, "prompt_probs_from"),
                           ({"prompt": "ab", "n_prompt_probs": 2, "prompt_probs_from": 2}, "prompt_probs_from"),
                           ({"prompt": "a", "n_prompt_probs": 2}, "prompt_probs_from")):
            code, out = self.post("/completion", {"n_predict": 1, **body})
            self.assertEqual(code, 400, body)
            self.assertIn(word, out["error"]["message"])

    def test_an_engine_without_the_flag_is_a_400(self):
        self.engine.info = {**PolyWithLp.info}
        code, out = self.post("/completion", {"prompt": "abc", "n_predict": 1, "n_prompt_probs": 2})
        self.assertEqual(code, 400)
        self.assertIn("--grab-prompt-probs", out["error"]["message"])

    def test_a_missing_line_is_an_error_not_a_short_list(self):
        eng = self.engine
        real = PolyPromptEngine.generate
        def short(ids, max_new, sampling, cancel, embeddings=None):
            sampling = dict(sampling)
            k, f = sampling[grab_api.PROMPT_KEY]
            sampling[grab_api.PROMPT_KEY] = (k, f + 1)   # the engine skips the first line
            yield from real(eng, ids, max_new, sampling, cancel, embeddings)
        eng.generate = short
        code, out = self.post("/completion", {"prompt": "abcd", "n_predict": 1, "n_prompt_probs": 2})
        self.assertGreaterEqual(code, 500, out)

    def test_a_client_cannot_set_the_key(self):
        """PROMPT_KEY's value is a tuple: the same key in a JSON request does not reach the GEN line."""
        code, out = self.post("/v1/chat/completions", {
            "model": "strata", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
            grab_api.PROMPT_KEY: [4, 1], "chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(code, 200, out)
        self.assertNotIn("plogprobs", self.engine.keys)
        self.assertEqual(grab_api.prompt_key({grab_api.PROMPT_KEY: [4, 1]}), "")
        self.assertEqual(grab_api.prompt_key({grab_api.PROMPT_KEY: (4, 0)}), "")
        self.assertEqual(grab_api.prompt_key({grab_api.PROMPT_KEY: (4, 2)}), " plogprobs=4 pfrom=2")

    def test_k_is_capped_by_the_engine(self):
        self.engine.info = {**PolyPromptEngine.info, "logprobs_max": 3}
        code, out = self.post("/completion", {"prompt": "abc", "n_predict": 1, "n_prompt_probs": 4096})
        self.assertEqual((code, out["n_prompt_probs"]), (200, 3))
        self.assertIn(" plogprobs=3 pfrom=1", self.engine.keys)

    def test_k_cannot_exceed_the_known_vocabulary(self):
        size = len(self.tok.tokens)
        original = self.engine.generate

        def full_vocab(ids, max_new, sampling, cancel, embeddings=None):
            yield from original(ids, max_new, sampling, cancel, embeddings)
            # A retry replaces the row at this position, just as in the native reader.
            candidates = " ".join(f"{i}:-6.0" for i in range(size))
            grab_api.prompt_line(cancel, f"PLP 1 -6.0 {candidates}")

        self.engine.generate = full_vocab
        code, out = self.post("/completion", {"prompt": "ab", "n_predict": 1, "n_prompt_probs": 4096})
        self.assertEqual(code, 200, out)
        self.assertIn(f" plogprobs={size} pfrom=1", self.engine.keys)
        self.assertEqual(out["n_prompt_probs"], size)
        self.assertEqual(len(out["prompt_probabilities"][0]["top_logprobs"]), size)


if __name__ == "__main__":
    unittest.main()
