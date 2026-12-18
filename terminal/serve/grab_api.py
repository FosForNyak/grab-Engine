"""Grab layer: llama.cpp-style raw endpoints on top of PolyStrata's server, for Grab (github.com/FosForNyak/grab).

This file is the fork's own layer (docs/GRAB.md).  It adds three routes that llama.cpp's `llama-server` has and
PolyStrata does not, so Grab's lab can talk to the model that is already loaded instead of starting a second
`llama-server` with another copy of it:

- POST /tokenize    {"content": str, "with_pieces": bool}  ->  {"tokens": [id, ...]} or [{"id", "piece"}, ...]
- POST /detokenize  {"tokens": [id, ...]}                  ->  {"content": str}
- POST /completion  a raw prompt (no chat template) continued by the model, llama-server's request and reply shape
                    (non-streaming).  `n_probs` K gives `completion_probabilities` with token ids, and
                    `n_prompt_probs` K with `prompt_probs_from` F gives `prompt_probabilities`: the top K before each
                    prompt token from position F on, all read in one pass over the prompt.

Safety: a prompt given as text is always plain text.  `<|im_start|>`, `<think>`, `<tool_call>` and every other
control or special token written in it is encoded as the characters it is, never as the control token
(`plain=` covers the whole string).  A caller that wants control tokens sends their ids in a token-id prompt.

Limits (read from the code, not measured):
- `n_probs` is capped at what the engine says in its INFO line (`logprobs_max`): 4096 for strata-poly with the Grab
  layer, 20 for an engine that does not say (Flash-Next `strata`).  The reply gives the available width in `n_probs` and the negotiated ceiling in `n_probs_limit`.  The
  server's OpenAI routes keep their cap of 20: the wider K travels only in WIDE_KEY, which a JSON request cannot set.
- `logit_bias` is clamped to +-100 (PolyStrata's own range).  The probabilities are read from the raw logits, before
  any bias, so a bias never changes them; with `n_predict` 1 it only changes which token the reply text holds.
- Grab builds of `strata-poly` advertise LP lines with `logprobs=1`. Older builds without that flag reject
  `n_probs` > 0 with a 400. The Flash-Next `strata` engine also writes LP lines.
- with batch slots (`--parallel`) the engine writes LP lines only for one-token replies (`n_predict` 1).
- `cache_prompt` and `id_slot` are accepted and ignored: the server's own prefix cache reuses a shared prefix.
- `n_prompt_probs` needs strata-poly started with `--grab-prompt-probs` (its INFO says `prompt_logprobs=1`) and no
  batch slots; it is a 400 otherwise.  The engine reads the rows from F-1 on again, so the prefix cache is reused
  only up to F-1.

The changes to upstream files are the routing in serve/server.py's _post and two lines of the engine's GEN line and
its reader (all marked `Grab layer`).
"""
from __future__ import annotations

import math

from serve.server_parts.openai_api import LogprobEntries

#: routes that run the model: they take an inference place, a monitor record and the model's hold in _post
INFERENCE_PATHS = ("/completion",)
#: every route of this layer
PATHS = ("/tokenize", "/detokenize") + INFERENCE_PATHS

#: the cap on logprobs=K of an engine that does not report its own (generate.cpp: "logprobs=K (0..20)")
MAX_PROBS = 20
#: strata-poly's cap with the Grab layer (engine/src/poly/grab_lp.hpp kMaxK), reported as logprobs_max in its INFO
WIDE_MAX_PROBS = 4096
#: sampling key for a K above 20: the value is a tuple (K,), which no JSON request can produce, so only this layer
#: sets it (the server's GEN line reads it, marked Grab layer); like HOLD_KEY, it is the server's, never a client's
WIDE_KEY = "_grab_logprobs"
#: OpenAI's (and PolyStrata's logit_bias.py) range for a bias; llama-server takes any number
MAX_BIAS = 100.0
#: sampling key for the prompt's probabilities: a tuple (K, F), which no JSON request can produce, so only this layer
#: sets it (the server's GEN line sends it as plogprobs=K pfrom=F, marked Grab layer)
PROMPT_KEY = "_grab_prompt_logprobs"
#: the attribute of a request's cancel Event where the engine's PLP lines go ({position: line}), set by completion()
PROMPT_LINES = "_grab_prompt_lines"


def vocab_size(svc) -> int | None:
    return len(getattr(svc.tok, "tokens", ()) or ()) or None


def plain_ids(svc, text: str) -> list[int]:
    """`text` as plain text: no special or control token is matched anywhere in it."""
    if not text:
        return []
    return list(svc.tok.encode(text, parse_special=False, plain=((0, len(text)),)))


def prompt_ids(svc, prompt) -> list[int]:
    """llama-server's prompt forms: a string, a list of token ids, or a list that mixes ids and strings.
    Strings are plain text (see plain_ids).  ValueError = a 400."""
    if isinstance(prompt, str):
        return plain_ids(svc, prompt)
    if not isinstance(prompt, list):
        raise ValueError("prompt: a string, or a list of token ids and strings")
    n_vocab = vocab_size(svc)
    out = []
    for x in prompt:
        if isinstance(x, str):
            out += plain_ids(svc, x)
        elif isinstance(x, int) and not isinstance(x, bool) and x >= 0 and (n_vocab is None or x < n_vocab):
            out.append(x)
        else:
            raise ValueError(f"prompt: {x!r} is not a token id of this model"
                             + (f" (0..{n_vocab - 1})" if n_vocab else "") + " or a string")
    return out


def token_ids(svc, value, name="tokens") -> list[int]:
    n_vocab = vocab_size(svc)
    if not isinstance(value, list) or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0
                                              and (n_vocab is None or x < n_vocab) for x in value):
        raise ValueError(f"{name}: a list of token ids of this model" + (f" (0..{n_vocab - 1})" if n_vocab else ""))
    return value


def token_bytes(tok, t: int) -> bytes:
    if hasattr(tok, "token_bytes"):
        return tok.token_bytes(t)
    return tok.decode([t]).encode("utf-8")


def piece(tok, t: int):
    """llama-server's piece: the token's text, or its bytes when they are not whole UTF-8."""
    b = token_bytes(tok, t)
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return list(b)


def llama_bias(value):
    """llama-server's logit_bias ([[id, bias], ...], [[id, false], ...] or {"id": bias}) in PolyStrata's form, with
    the bias clamped to +-100 (a +100 bias already makes a token all but certain; Grab's lab sends 1000)."""
    if value is None:
        return None
    def clamp(b):
        if isinstance(b, (int, float)) and not isinstance(b, bool) and math.isfinite(b):
            return max(-MAX_BIAS, min(MAX_BIAS, float(b)))
        return b                                   # false and bad values: logit_bias.py says what is wrong
    if isinstance(value, dict):
        return {k: clamp(b) for k, b in value.items()}
    if isinstance(value, list):
        return [[e[0], clamp(e[1])] if isinstance(e, (list, tuple)) and len(e) == 2 else e for e in value]
    return value


def max_probs(svc) -> int:
    """The engine's own cap on logprobs=K (its INFO's logprobs_max), at most WIDE_MAX_PROBS; MAX_PROBS when it does not
    say."""
    info = getattr(svc.engine, "info", None) or {}
    m = info.get("logprobs_max")
    if isinstance(m, int) and not isinstance(m, bool) and m > 0:
        return min(m, WIDE_MAX_PROBS)
    return MAX_PROBS


def wide_k(sampling) -> int | None:
    """The K this layer put in WIDE_KEY, or None (the server's GEN line, Grab layer)."""
    v = (sampling or {}).get(WIDE_KEY)
    if isinstance(v, tuple) and len(v) == 1 and isinstance(v[0], int) and not isinstance(v[0], bool) \
            and 0 < v[0] <= WIDE_MAX_PROBS:
        return v[0]
    return None


def prompt_key(sampling) -> str:
    """The GEN line's keys for PROMPT_KEY (the server's sampling_keys, Grab layer): " plogprobs=K pfrom=F", or ""."""
    v = (sampling or {}).get(PROMPT_KEY)
    if isinstance(v, tuple) and len(v) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in v) \
            and 0 <= v[0] <= WIDE_MAX_PROBS and v[1] >= 1:
        return f" plogprobs={v[0]} pfrom={v[1]}"
    return ""


def prompt_line(cancel, line: str) -> None:
    """One "PLP <pos> <lp> id:lp ..." line of the engine (the server's line reader, Grab layer): kept on the request's
    cancel Event when completion() asked for it, by position (a line read twice, after a retry, counts once)."""
    got = getattr(cancel, PROMPT_LINES, None)
    if not isinstance(got, dict):
        return
    f = line.split(maxsplit=2)
    if len(f) >= 2 and f[1].isdigit():
        got[int(f[1])] = line


def prompt_probs_supported(svc) -> bool:
    """Was the engine started with --grab-prompt-probs?  It says prompt_logprobs=1 in its INFO line."""
    info = getattr(svc.engine, "info", None) or {}
    return info.get("prompt_logprobs") == 1


def logprobs_supported(svc) -> bool:
    """Check INFO first, then recognize older backends that write LP lines without advertising them."""
    eng = svc.engine
    info = getattr(eng, "info", None) or {}
    if info.get("logprobs") == 1:
        return True
    if getattr(eng, "hy4_engine", False):
        return False
    is_poly = getattr(svc, "_is_poly_engine", None)
    return not (callable(is_poly) and is_poly())


class IdEntries(LogprobEntries):
    """The engine's LP lines as llama-server's completion_probabilities: the same lines LogprobEntries reads, with
    the token ids kept, and the chosen token put among its alternatives so `top_logprobs` is the real top K."""

    def __init__(self, svc, k, owner=None):
        super().__init__(svc, (), owner)
        self.k = k

    def take(self, eng) -> list:
        own = getattr(self.owner, "_strata_lp_lines", None)
        cur, old = (own if own is not None else getattr(eng, "lp_lines", None)), None
        if cur is not self.lines and getattr(cur, "owner", None) is self.owner:
            old, self.lines = self.lines, cur
        out = []
        for lines in (old, self.lines):
            while lines:
                t, line = lines.popleft()
                f = line.split()
                if len(f) < 2:
                    continue
                try:
                    lp = float(f[1])
                    alts = [(int(i), float(v)) for i, _, v in (x.partition(":") for x in f[2:])]
                except ValueError:
                    continue
                if not math.isfinite(lp) or not all(math.isfinite(v) for _, v in alts):
                    continue
                # Repeated ids are not distinct candidate tokens. Keep the best reported score.
                distinct = {}
                for i, v in alts:
                    distinct[i] = max(v, distinct.get(i, v))
                alts = list(distinct.items())
                if t not in distinct:
                    alts.append((t, lp))
                alts.sort(key=lambda x: (-x[1], x[0]))
                out.append({**self.one(t, lp), "top_logprobs": [self.one(i, v) for i, v in alts[:self.k]]})
        return out

    def one(self, t, lp):
        b = self.raw(t)
        return {"id": t, "token": b.decode("utf-8", "replace"), "bytes": list(b), "logprob": lp}

    def prompt(self, lines: dict, ids: list, start: int) -> list:
        """The PLP lines as prompt_probabilities: one entry for each prompt position from `start` on, with the
        prompt's own token and the engine's top K before it (the K most likely, as they are: the prompt's token is
        not added to them). Raise RuntimeError on missing or incomplete engine output."""
        out = []
        for pos in range(start, len(ids)):
            line = lines.get(pos)
            f = line.split() if line else []
            try:
                lp = float(f[2])
                alts = [(int(i), float(v)) for i, _, v in (x.partition(":") for x in f[3:])]
            except (IndexError, ValueError):
                raise RuntimeError(f"prompt_probabilities: the engine gave no line for position {pos}") from None
            if not math.isfinite(lp) or not all(math.isfinite(v) for _, v in alts):
                raise RuntimeError(f"prompt_probabilities: the engine's line for position {pos} is not finite")
            # A partial row would silently advertise more candidates than it actually contains.
            if len(alts) < self.k or len({i for i, _ in alts}) != len(alts):
                raise RuntimeError(f"prompt_probabilities: expected {self.k} distinct candidates at position {pos}")
            alts.sort(key=lambda x: (-x[1], x[0]))
            out.append({"pos": pos, **self.one(ids[pos], lp), "top_logprobs": [self.one(i, v) for i, v in alts[:self.k]]})
        return out


def handle(h, svc, path: str, req: dict) -> None:
    """One request of this layer; `h` is the server's request handler (its _json and, for /completion, its cancel)."""
    if path == "/tokenize":
        content = req.get("content")
        if not isinstance(content, str):
            raise ValueError("content: a string")
        ids = plain_ids(svc, content)
        if req.get("with_pieces") is True:
            h._json(200, {"tokens": [{"id": t, "piece": piece(svc.tok, t)} for t in ids]})
        else:
            h._json(200, {"tokens": ids})
    elif path == "/detokenize":
        ids = token_ids(svc, req.get("tokens"))
        h._json(200, {"content": svc.tok.decode(ids)})
    elif path == "/completion":
        h._json(200, completion(svc, req, h.cancel))
    else:
        h._json(404, {"error": {"message": "not found"}})


def completion(svc, req: dict, cancel) -> dict:
    """POST /completion: llama-server's request, run through Service.run (its queue, sampling defaults, stop
    strings and prefix cache), without a chat template, thinking or tools."""
    from serve import server as S                  # late: serve.server imports this module
    if req.get("stream"):
        raise ValueError("stream: this server's /completion answers whole replies only (send \"stream\": false)")
    n_probs = req.get("n_probs", 0)
    if isinstance(n_probs, bool) or not isinstance(n_probs, int) or n_probs < 0:
        raise ValueError("n_probs: a whole number, 0 or more")
    k = min(n_probs, WIDE_MAX_PROBS)                 # the engine's own cap is known once it is loaded (below)
    pk = req.get("n_prompt_probs", 0)
    if isinstance(pk, bool) or not isinstance(pk, int) or pk < 0:
        raise ValueError("n_prompt_probs: a whole number, 0 or more")
    n_predict = S.token_limit(req.get("n_predict", req.get("max_tokens")), "n_predict") or 0
    ids = prompt_ids(svc, req.get("prompt", ""))
    if not ids:
        raise ValueError("prompt: empty")
    p_from = req.get("prompt_probs_from", 1)
    if pk and (isinstance(p_from, bool) or not isinstance(p_from, int) or not 1 <= p_from < len(ids)):
        raise ValueError(f"prompt_probs_from: a position from 1 to {len(ids) - 1} (the prompt's first token has no "
                         "probability before it)")
    sampling = {key: req[key] for key in ("temperature", "top_k", "top_p", "min_p", "seed", "presence_penalty",
                                          "frequency_penalty", "repeat_penalty", "repetition_penalty",
                                          "repeat_last_n", "penalty_last_n", "stop")
                if req.get(key) is not None}
    sampling["script_filter"] = req.get("script_filter") or "off"   # raw text: no script is banned unless asked
    bias = llama_bias(req.get("logit_bias"))
    if bias:
        sampling["logit_bias"] = bias
    S.check_request_sampling(sampling)
    S.stop_strings(sampling)
    S.validate_script_filter(sampling["script_filter"])
    svc.load()
    if k and not logprobs_supported(svc):
        raise ValueError("n_probs: this engine (strata-poly) does not report token probabilities yet; "
                         "send n_probs 0, or see docs/GRAB.md")
    if pk and not prompt_probs_supported(svc):
        raise ValueError("n_prompt_probs: this engine does not report the prompt's probabilities; start strata-poly "
                         "with --grab-prompt-probs (docs/GRAB.md), or send n_prompt_probs 0")
    k = min(k, max_probs(svc))
    if pk:
        # The native writer can emit at most one candidate per vocabulary entry.
        pk = min(pk, max_probs(svc), vocab_size(svc) or pk)
        sampling[PROMPT_KEY] = (pk, p_from)
    if k:
        sampling["logprobs"], sampling["top_logprobs"] = True, min(k, MAX_PROBS)
        if k > MAX_PROBS:
            sampling[WIDE_KEY] = (k,)
    S.refuse_for_split(svc.engine, sampling)
    S.bias_api.validate_request(sampling, svc.engine, vocab_size(svc))
    ctx = svc.engine.max_context or getattr(svc.engine, "known_ctx", 0)
    if ctx <= 0:
        raise S.EngineStarting("the engine is starting (a minute or two); try again shortly")
    room = ctx - S.CTX_SLACK - len(ids)
    if room < 1 or n_predict > room:
        raise S.ContextOverflow("request exceeds the context window: "
                                f"prompt ({len(ids)} tokens) + n_predict ({n_predict}) does not fit in the "
                                f"context ({ctx}); requests are never truncated", prompt=len(ids), context=ctx)
    max_new = n_predict if n_predict > 0 else room
    if k and S.batch_slots_on(svc.engine) and max_new != 1:
        raise ValueError("n_probs: with \"parallel\" (batch slots) the engine reports probabilities only for "
                         "n_predict 1")
    if pk and S.batch_slots_on(svc.engine):
        raise ValueError("n_prompt_probs: not with \"parallel\" (batch slots)")
    lp = IdEntries(svc, k, cancel) if k else None
    plines = {}
    if pk:
        setattr(cancel, PROMPT_LINES, plines)
    text, probs, done = [], [], {}
    for kind, x in svc.run(ids, False, None, max_new, sampling, cancel, declared_only=True, suppress_tools=True):
        if kind == "event" and x.kind in ("content", "reasoning") and x.text:
            text.append(x.text)
        elif kind == "done":
            done = x or {}
        if lp is not None:
            probs += lp.take(svc.engine)
    if lp is not None:
        probs += lp.take(svc.engine)
    finish = done.get("finish") or "length"
    stop_word = done.get("stop_sequence") or ""
    stop_type = "word" if stop_word else {"stop": "eos", "length": "limit"}.get(finish, "none")
    out = {"content": "".join(text), "model": svc.model, "prompt": None, "stop": True, "stop_type": stop_type,
           "stopping_word": stop_word, "tokens_predicted": done.get("completion_tokens", len(probs)),
           "tokens_evaluated": len(ids), "truncated": False, "id_slot": 0, "n_probs": k}
    if lp is not None:
        # The configured ceiling is not evidence the engine wrote that many distinct entries.
        # Report the width available at every returned position, even for older backends.
        out["n_probs_limit"] = k
        out["n_probs"] = min((len(e["top_logprobs"]) for e in probs), default=0)
        out["completion_probabilities"] = probs
        out["tokens"] = [e["id"] for e in probs]
    if pk:
        out["n_prompt_probs"] = pk
        out["prompt_probabilities"] = IdEntries(svc, pk).prompt(plines, ids, p_from)
    if done.get("timings"):
        out["timings"] = done["timings"]
    out.pop("prompt")
    return out
