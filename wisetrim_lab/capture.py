"""Scoring contract (HARNESS_PLAN.md section 3), in plain transformers.

- checkpoint pinned by path + revision; a multimodal snapshot is loaded whole and its language model used
- an optional weight edit (a "file.py:function" or "package.module:function" that changes the loaded model in place)
  runs on CPU before scoring, and its size is measured (tensors and parameters changed, relative norm of the change)
- an optional gated hook ("file.py:function") registers forward hooks on the loaded model; each hook reads
  model.rows (the rows in the current forward) and returns None for rows it does not act on, so it is off for them
- batch_size > 1 left-pads a batch (attention mask and shifted positions). Once per model, 32 rows of mixed length
  are scored both ways; batching is dropped for that model (with a warning) unless every answer matches, every option
  logit is within 0.05 and every captured state within 2% (relative norm)
- prompt: the qev-labels-v2 layout (system line, <state> block, question, lettered options, answer line), rendered with
  the Qwen3.5 chat template shipped in this package (enable_thinking=False), or with chat_template="own" the
  checkpoint's own template (for other model families)
- readout: the last prompt token
- features: residual stream after the named decoder blocks (layers="auto": 1/3, 1/2, 2/3 and 5/6 of the depth) + the
  final-norm input, in that order, float16
- option logit: the LM-head logit of each option's letter token (single-token letters A..Z)
"""
import fcntl
import hashlib
import importlib
import importlib.util
import os
import re
import time

import torch

_MPS_LOCK_FH = None


def _acquire_mps_lock():
    """Serialize heavy MPS models on unified-RAM Macs so concurrent runs queue instead of thrashing swap."""
    global _MPS_LOCK_FH
    if _MPS_LOCK_FH is not None or os.environ.get("WISETRIM_NO_MPS_LOCK") == "1":
        return
    p = os.path.expanduser("~/.cache/wisetrim_mps.lock")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fh = open(p, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[wisetrim] waiting for another MPS model job to finish (WISETRIM_NO_MPS_LOCK=1 to bypass)...", flush=True)
        fcntl.flock(fh, fcntl.LOCK_EX)
    fh.write(f"{os.getpid()}\n")
    fh.flush()
    _MPS_LOCK_FH = fh

SYSTEM = ("Apply the question to the state. Choose exactly one of the listed options. "
          "Respond with only its uppercase letter, with no explanation or reasoning.")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TEMPLATE = os.path.join(os.path.dirname(__file__), "qwen3_5_chat_template.jinja")


def user_text(state, instruction, options, descriptions=None):
    descriptions = descriptions or {}
    # a description equal to its label adds tokens, not information (H42: 19% fewer tokens, accuracy not worse)
    lines = [f"{L}. {o}: {descriptions[o]}" if descriptions.get(o, o) != o else f"{L}. {o}" for L, o in zip(LETTERS, options)]
    return (f"<state>\n{state}\n</state>\n\nQuestion: {instruction}\n\nOptions:\n" + "\n".join(lines)
            + "\n\nAnswer with one letter: " + ", ".join(LETTERS[:len(options)]) + ".")


def stamp(p):
    """Changes when tensor p is replaced or written in place. None when that cannot be told (an inference tensor keeps
    no version): a cache keyed on it then rebuilds every time. shortcut: a write through `p.data` is not seen, no edit
    here makes one; stamp the content if one ever does."""
    try:
        return (p.data_ptr(), p._version, tuple(p.shape))
    except RuntimeError:
        return None


def pinned(rev):
    """A revision that cannot move: a full commit hash, not a branch or tag."""
    return isinstance(rev, str) and re.fullmatch(r"[0-9a-f]{40}", rev) is not None


def auto_layers(n):
    return sorted({min(n - 1, round(n * f)) for f in (1 / 3, 1 / 2, 2 / 3, 5 / 6)})


def load_edit(spec):
    """'path/to/file.py:fn' or 'package.module:fn' -> the function. It is called as fn(model, **args) with
    model.backbone/.head/.tok/.dtype."""
    path, fn = spec.rsplit(":", 1)
    if not path.endswith(".py"):
        return getattr(importlib.import_module(path), fn)
    m = importlib.util.module_from_spec(sp := importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path))
    sp.loader.exec_module(m)
    return getattr(m, fn)


def tensors(modules):
    """{name: tensor} over the modules' state dicts, each storage once (a tied LM head is the embedding)."""
    out, seen = {}, set()
    for i, mod in enumerate(modules):
        for k, v in mod.state_dict().items():
            if v.data_ptr() not in seen:
                seen.add(v.data_ptr()); out[f"{i}.{k}"] = v
    return out


def rows(t, n=4096):
    """Row chunks (views) of a tensor, so edits and diffs stay in place and in small float32 pieces."""
    return t.split(n) if t.dim() else (t,)


def edit_stats(before, modules):
    """Size of a weight edit: tensors and parameters changed, and ||W' - W|| / ||W|| over all parameters."""
    after = tensors(modules)
    assert after.keys() == before.keys(), "the edit added or removed parameters; only value edits and wider layers are measured"
    changed, npar, dn, wn = [], 0, 0.0, 0.0
    for k, w in before.items():
        ch, new = 0, after[k]
        if new.shape != w.shape:  # a wider layer (edits.widen): the old part is compared in place, every added weight counts as changed
            part = new[tuple(slice(0, n) for n in w.shape)]
            ch, new, dn = new.numel() - w.numel(), part, dn + float(new.float().pow(2).sum() - part.float().pow(2).sum())
        for a, b in zip(rows(new), rows(w)):  # row chunks: no float32 copy of a whole embedding
            d = a.float() - b.float()
            ch += int((d != 0).sum()); dn += float(d.pow(2).sum()); wn += float(b.float().pow(2).sum())
        if ch:
            changed.append(k)
        npar += ch
    total = sum(v.numel() for v in before.values())
    return {"tensors_changed": len(changed), "tensors": len(before), "params_changed": npar, "params": total,
            "rel_change": (dn / max(wn, 1e-30)) ** 0.5, "changed": changed}


def load_lm(path, revision=None, dtype="bfloat16"):
    """(decoder stack, LM head, tokenizer) on CPU. A multimodal snapshot is loaded whole and only its text part kept."""
    import transformers
    from . import mps_gdn
    mps_gdn.maybe_install()
    kw = {"revision": revision} if revision else {}
    cfg = transformers.AutoConfig.from_pretrained(path, **kw)
    tok = transformers.AutoTokenizer.from_pretrained(path, **kw)
    dt = getattr(torch, dtype)
    if hasattr(cfg, "text_config"):
        full = transformers.AutoModelForImageTextToText.from_pretrained(path, dtype=dt, **kw)
        return full.model.language_model, full.lm_head, tok
    full = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=dt, **kw)
    return full.model, full.lm_head, tok


class Model:
    def __init__(self, path, revision=None, layers="auto", device=None, dtype="bfloat16", edit=None, edit_args=None,
                 chat_template="qwen3_5", batch_size=1, hook=None, hook_args=None, hook_task=None):
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        if self.device.type == "mps":
            _acquire_mps_lock()
        self.path, self.revision, self.dtype = path, revision, dtype
        self.backbone, self.head, self.tok = load_lm(path, revision, dtype)
        self.edit = None
        if edit:  # shortcut: keeps a CPU copy of every weight to measure the edit; fine below ~3B params on a laptop
            before = {k: v.detach().clone() for k, v in tensors((self.backbone, self.head)).items()}
            with torch.no_grad():
                load_edit(edit)(self, **(edit_args or {}))
            self.edit = edit_stats(before, (self.backbone, self.head))
            del before
        self.backbone.to(self.device).eval(); self.head.to(self.device).eval()
        self.batch_size, self.rows, self.hook_task = batch_size, [], hook_task
        if hook:  # registered before the capture hooks, so the captured states include its change
            load_edit(hook)(self, **(hook_args or {}))
        self.layers = auto_layers(len(self.backbone.layers)) if layers == "auto" else list(layers)
        self.template = open(TEMPLATE).read() if chat_template == "qwen3_5" else None  # None: the tokenizer's own
        self.slot_ids = []
        for L in LETTERS:
            ids = self.tok.encode(L, add_special_tokens=False)
            assert len(ids) == 1 and self.tok.decode(ids) == L, f"letter {L} is not one round-trip token"
            self.slot_ids.append(ids[0])
        self._w_slot = None
        self._w_slot_ptr = None
        self._id_cache = {}
        self._no_mask = (
            {"full_attention": None, "linear_attention": None}
            if getattr(getattr(self.backbone, "config", None), "model_type", "") in ("qwen3_5", "qwen3_5_text", "qwen3_next")
            else None
        )
        if batch_size == "auto":
            self.batch_size = 16 if (self.device.type == "cuda" and self._no_mask is not None) else 8 if (self.device.type == "mps" and self._no_mask is not None) else 1
        self._cap = {}
        self._ends = None
        for li in self.layers:
            self.backbone.layers[li].register_forward_hook(
                lambda m, i, o, li=li: self._record_cap(li, o[0] if isinstance(o, tuple) else o))
        self.backbone.norm.register_forward_pre_hook(lambda m, i: self._record_cap("xf", i[0]))

    def _record_cap(self, key, h):
        if self._ends is not None and len(self._ends) == h.shape[0]:
            self._cap[key] = h[torch.arange(h.shape[0], device=h.device), self._ends]
        else:
            self._cap[key] = h[:, -1]

    def slot_logits(self, h, k=None):
        """Project hidden state(s) [..., H] to option-letter logits only (26 rows instead of full 248K vocab)."""
        w = getattr(self.head, "weight", None)
        b = getattr(self.head, "bias", None)
        if w is not None and b is None:
            # Refresh the cached slot projection when the head moved or was written in place (data_ptr alone misses
            # an in-place edit; a tied head is the embedding matrix, which ablate_direction and merges write).
            # Always construct outside inference_mode so later autograd passes (e.g. graft.polish) can save it for backward.
            key = stamp(w)
            if self._w_slot is None or key is None or self._w_slot.device != h.device or self._w_slot_ptr != key:
                with torch.inference_mode(False), torch.no_grad():
                    self._w_slot = w[self.slot_ids].detach().float().T.contiguous().to(h.device).clone()
                self._w_slot_ptr = key
            proj = self._w_slot[:, :k] if k is not None else self._w_slot
            return h.float() @ proj
        out = self.head(h).float()
        idx = self.slot_ids[:k] if k is not None else self.slot_ids
        return out[..., idx]

    def ids(self, state, instruction, options, descriptions=None):
        dkey = tuple(sorted(descriptions.items())) if descriptions else None
        ckey = (state, instruction, tuple(options), dkey)
        hit = self._id_cache.get(ckey)
        if hit is not None:
            return hit
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text(state, instruction, options, descriptions)}]
        text = self.tok.apply_chat_template(msgs, chat_template=self.template, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        out = self.tok.encode(text, add_special_tokens=False)
        if len(self._id_cache) > 50_000:
            self._id_cache.clear()
        self._id_cache[ckey] = out
        return out

    @torch.inference_mode()
    def many(self, batch, n_options):
        """[(h, option logits)] for a batch of token-id lists, right-padded and read at each row's last real token.
        Right-padding is exact on causal models (full causal attention + causal conv1d/GDN recurrences): pad tokens
        after a prompt never affect its last real token."""
        self._cap.clear()
        B = len(batch)
        n = max(map(len, batch))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        x = torch.full((B, n), pad, dtype=torch.long, device=self.device)
        ends = torch.empty(B, dtype=torch.long, device=self.device)
        for i, b in enumerate(batch):
            L = len(b)
            x[i, :L] = torch.tensor(b, dtype=torch.long, device=self.device)
            ends[i] = L - 1
        self._ends = ends
        try:
            if B == 1:
                kw = {"attention_mask": self._no_mask} if self._no_mask is not None else {}
            elif self._no_mask is not None:
                kw = {"attention_mask": self._no_mask}
            else:
                m = torch.zeros((B, n), dtype=torch.long, device=self.device)
                for i, b in enumerate(batch):
                    m[i, :len(b)] = 1
                kw = {"attention_mask": m}
            out = self.backbone(input_ids=x, use_cache=False, **kw)
            last = out.last_hidden_state[torch.arange(B, device=self.device), ends]
            lg = self.slot_logits(last)
            h = torch.stack([self._cap[li] for li in self.layers] + [self._cap["xf"]], 1).half().cpu()
        finally:
            self._ends = None
        return [(h[i], lg[i, :k].cpu()) for i, k in enumerate(n_options)]

    def one(self, ids, n_options):
        return self.many([ids], [n_options])[0]


def _run(model, rows, state_fmt):
    from .data import state
    model.rows = rows
    return model.many([model.ids(state(r, state_fmt), r["instruction"], r["options"], r.get("descriptions")) for r in rows],
                      [len(r["options"]) for r in rows])


def batch_ok(model, rows, state_fmt, n=32, tol=0.05, htol=0.02):
    """Batched scoring must match one-row scoring: the n/2 shortest and n/2 longest of the first 400 rows, batched
    short with long. Same answers, option logits within tol, captured states within htol (relative norm)."""
    from .data import state
    pool = rows[:400]
    ln = [len(model.ids(state(r, state_fmt), r["instruction"], r["options"], r.get("descriptions"))) for r in pool]
    order = sorted(range(len(pool)), key=ln.__getitem__)
    pick = order[:n // 2] + order[-(n // 2):] if len(order) > n else order
    mix = [pick[j // 2] if j % 2 == 0 else pick[-1 - j // 2] for j in range(len(pick))]  # shortest, longest, next shortest, ...
    rs = [pool[i] for i in mix]
    try:
        one = [x for r in rs for x in _run(model, [r], state_fmt)]
        bat = [x for i in range(0, len(rs), model.batch_size) for x in _run(model, rs[i:i + model.batch_size], state_fmt)]
        dl = max(float((a[1] - b[1]).abs().max()) for a, b in zip(one, bat))
        dh = max(float((a[0].float() - b[0].float()).norm() / a[0].float().norm().clamp(min=1e-12)) for a, b in zip(one, bat))
        same = all(int(a[1].argmax()) == int(b[1].argmax()) for a, b in zip(one, bat))
    except Exception as e:  # an architecture that rejects position_ids or masks: no batching
        return False, f"error {type(e).__name__}: {e}"
    return same and dl <= tol and dh <= htol, f"max option-logit diff {dl:.3f}, max state diff {dh:.3%}"


_MPS = [0]


def _semantic_src(fn):
    import inspect
    lines = []
    for line in inspect.getsource(fn).splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        lines.append(line.rstrip())
    return "\n".join(lines)


def code_sha():
    """Hash of what defines a capture's outputs (prompt, readout hooks, forward pass, chat template), excluding
    progress logging/comments and model loading so cosmetic edits never invalidate multi-hour GPU captures."""
    from .data import state
    fns = (state, user_text, Model.__init__, Model.ids, Model.many, _run)
    src = SYSTEM + LETTERS + "".join(_semantic_src(f) for f in fns) + open(TEMPLATE).read()
    return hashlib.sha256(src.encode()).hexdigest()[:12]


def mps_peak():
    """Largest Metal allocation seen during capture, in bytes (0 off MPS)."""
    return _MPS[0]


def capture(model, rows, state_fmt, out_path, log_every=500):
    """Writes {ids, options, gold, logits, h, layers, batch_size} for every row; a failed row stops the run."""
    if getattr(model, "batch_size", 1) > 1 and rows and not getattr(model, "batch_checked", False):
        ok, why = batch_ok(model, rows, state_fmt)
        model.batch_checked = True  # decided once per model, so every set of a run is captured the same way
        print(f"batch {model.batch_size}: {'matches' if ok else 'differs from'} one row at a time ({why})" + ("" if ok else "; using one row"))
        if not ok:
            model.batch_size = 1
    bs = getattr(model, "batch_size", 1)
    n_rows = len(rows)
    H, Lg, t0 = [None] * n_rows, [None] * n_rows, time.time()
    # Sort by prompt length when batching so rows in each right-padded batch have similar lengths (minimal pad waste).
    if bs > 1 and n_rows > 1:
        from .data import state as _state
        lens = [len(model.ids(_state(r, state_fmt), r["instruction"], r["options"], r.get("descriptions"))) for r in rows]
        order = sorted(range(n_rows), key=lens.__getitem__)
    else:
        order = list(range(n_rows))
    done = 0
    for i in range(0, n_rows, bs):
        idxs = order[i:i + bs]
        for idx, (h, lg) in zip(idxs, _run(model, [rows[k] for k in idxs], state_fmt)):
            H[idx] = h
            Lg[idx] = lg.tolist()
        done += len(idxs)
        if torch.backends.mps.is_available():
            _MPS[0] = max(_MPS[0], torch.mps.driver_allocated_memory())
        if (i // bs + 1) % max(1, log_every // bs) == 0:
            r = (time.time() - t0) / done
            print(f"captured {done}/{n_rows} ({r:.3f} s/row, about {r * (n_rows - done) / 60:.0f} min left)", flush=True)
    torch.save({"ids": [r["id"] for r in rows], "options": [r["options"] for r in rows], "gold": [r["gold"] for r in rows],
                "logits": Lg, "h": torch.stack(H) if H else torch.zeros(0), "layers": model.layers + ["xf"], "batch_size": bs,
                "code": code_sha()}, out_path)
    return out_path


def load(path, mmap=False):
    return torch.load(path, weights_only=True, mmap=mmap)  # tensors, lists and strings only
