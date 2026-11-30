"""wisetrim-lab search <config>: screen a grid of settings for one edit function on dev, with repeated selection splits.

    [search]
    edit = "wisetrim_lab.edits:task_arith"
    args = { donor = "Qwen/Qwen3.5-0.8B", revision = "<commit>" }   # fixed arguments
    grid = { t = [0.1, 0.25, 0.5, 0.75] }             # every combination is one setting
    screen_fraction = 0.4                              # slice A (selection) per split, by conversation; B is the rest
    splits = 20                                        # repeated A/B splits
    kl_rows = 50                                       # prompts for each token-KL proxy
    kl_max = 0.1                                       # optional KL budget (generic KL)
    changed_max = 0.03                                 # optional budget: share of retention dev answers a setting may change
    max_settings = 24                                  # budget
    tail_rows = 3000                                   # up to this many dev + retention rows are scored from the first block an edit changed

Every setting is scored once on all dev rows, with two token-KL proxies: the mean over positions of KL(base || edited)
on the base's top 64 next tokens plus one bucket for the rest, on retention dev prompts (`kl`, the budget) and on the
task's own prompts (`kl_task`, recorded), and the measured retention change and right-to-wrong share on the retention
dev rows (`ret_delta`, `ret_r2w`, recorded: evidence for R2 / R10), with the rest of a regression check beside them:
share of answers changed and calibration error on the task's dev rows and on the retention rows (`changed`, `ece`,
`ret_changed`, `ret_ece`; `changed_max` makes the retention share a budget like `kl_max`). Then, for each of `splits` seeded conversation splits, the procedure picks
the setting with the best slice-A accuracy within the KL budget (ties to the smaller KL) and scores it on slice B
against the untouched model. Reported: the procedure's mean slice-B gain and its spread across splits, and how often
each setting won. A winner that changes from split to split is noise. The pick is the most frequent winner, only if
the mean gain is above zero, it won at least `min_win_share` (0.5) of the splits, and its paired grouped-bootstrap
gain on all of dev clears zero (95%; splits remove selection bias inside dev, not luck on dev itself; the sealed
look confirms, so this gate only keeps a noise pick from spending it: a Bonferroni gate here cut real picks by a
third to a half at no gain in false claims, H43). Selecting and scoring on the same item once is the winner's curse (Xu et al. 2026);
repeating the split estimates the tune-then-deploy procedure instead. The spread is across splits, not a sampling CI:
the dev rows are fixed, so the sealed sets are still what test the pick. Writes search.json and prints the
[[candidate]]; the number of settings tried is recorded in the ledger and copied into the next pre-registration.

KL caps damage; it does not rank benefit (H38), so it is a budget and a tie-break only.
Only dev and retention dev rows are read. One model in memory at a time.
"""
import gc
import itertools
import json
import os
import re

import numpy as np
import torch

from . import data, ledger, stats
from . import capture as cap_mod
from .pipeline import load_model, peak_gb, source_file

TOPK = 64


def settings(sp):
    keys = sorted(sp.get("grid", {}))
    combos = [dict(zip(keys, v)) for v in itertools.product(*(sp["grid"][k] for k in keys))]
    assert len(combos) <= sp.get("max_settings", 100), f"{len(combos)} settings exceed max_settings"
    return [{**sp.get("args", {}), **c} for c in combos], keys


@torch.inference_mode()
def _logp(model, text):
    model.rows = [{"task_id": None}]
    ids = torch.tensor([model.tok.encode(text, add_special_tokens=False)[:256]], device=model.device)
    return torch.log_softmax(model.head(model.backbone(input_ids=ids, use_cache=False).last_hidden_state[0]).float(), -1)


def base_topk(model, texts):
    """Per prompt and position: the base's top-k next-token ids, and log-probs of those k tokens plus the tail."""
    out = []
    for t in texts:
        top = _logp(model, t).topk(TOPK, -1)
        out.append((top.indices.cpu(), _with_tail(top.values).cpu()))
    return out


def _with_tail(lp):
    """k log-probs -> k + 1, the last being the mass of every other token."""
    return torch.cat([lp, torch.log((1 - lp.exp().sum(-1, keepdim=True)).clamp(min=1e-12))], -1)


def kl_topk(model, texts, base):
    """Mean over positions of KL(base || edited) over the base's top k tokens plus one tail bucket: mass moved outside
    the top k still counts. Cheap: only k + 1 values per position are kept for the base."""
    vals = []
    for t, (idx, lb) in zip(texts, base):
        lo = _with_tail(_logp(model, t).cpu().gather(-1, idx))
        vals.append(float((lb.exp() * (lb - lo)).sum(-1).mean()))
    return float(np.mean(vals))


def first_block(changed):
    """The first block an edit changed (names from capture.edit_stats), 0 when it touched anything before the blocks
    or nothing at all: scoring can start at that block (write.Tail)."""
    blocks = [int(m.group(1)) for k in changed for m in [re.search(r"^0\.layers\.(\d+)\.", k)] if m]
    early = any(k.startswith("0.") and not re.search(r"^0\.(layers\.\d+|norm)\.", k) for k in changed)
    return 0 if early or not blocks else min(blocks)


def score(model, rows, fmt, bs=1, tail=None):
    """Per row: is the model's top option the gold one ("hit"), which option it is ("pick"), and the options'
    log-probabilities ("logp"). `tail`: a write.Tail of these rows, to score from."""
    if tail is not None:
        lgs = tail.logits_all(model) if hasattr(tail, "logits_all") else [tail.logits(model, i).cpu() for i in range(len(rows))]
    else:
        model.batch_size = bs
        if bs > 1 and not cap_mod.batch_ok(model, rows, fmt)[0]:
            bs = model.batch_size = 1
        lgs = [lg for i in range(0, len(rows), bs) for _, lg in cap_mod._run(model, rows[i:i + bs], fmt)]
    lp = [torch.log_softmax(lg.float(), -1).numpy() for lg in lgs]
    pick = [r["options"][int(x.argmax())] for r, x in zip(rows, lp)]
    return {"hit": np.array([a == r["gold"] for a, r in zip(pick, rows)], dtype=float), "pick": pick, "logp": lp}


def regress(s, base, rows):
    """What a regression check reads beside accuracy, against the untouched model's `score` of the same rows: share of
    answers changed, right-to-wrong and wrong-to-right shares, calibration error."""
    return {"changed": float(np.mean([a != b for a, b in zip(s["pick"], base["pick"])])), "lost": float(((base["hit"] == 1) & (s["hit"] == 0)).mean()),
            "won": float(((base["hit"] == 0) & (s["hit"] == 1)).mean()),
            "ece": stats.calibration([r["gold"] for r in rows], [(r["options"], x) for r, x in zip(rows, s["logp"])])["ece"]}


def answered(model, rows, fmt, tail=None, probe_idx=None, batch_tokens=4096):
    """Share of rows whose likeliest next token, over the whole vocabulary, is one of the row's option letters. Accuracy
    here is read from the option letters only, so an edit can keep it and still push a model that generates its answer
    off the letters (the check engine_transfer runs before accepting a dose)."""
    from . import write
    if not rows:
        return 0.0
    n = 0
    if tail is not None and probe_idx is not None:
        norm = getattr(model.backbone, "norm", None)
        with torch.inference_mode():
            for r, ti in zip(rows, probe_idx):
                model.rows = [r]
                args, kw = write._to(tail.state[ti], model.device)
                h, rest = (args[0], args[1:]) if args else (kw.pop("hidden_states"), ())
                for layer in model.backbone.layers[tail.k:]:
                    o = layer(h, *rest, **kw)
                    h = o[0] if isinstance(o, tuple) else o
                last = (norm(h) if norm is not None else h)[0, -1]
                top = int(model.head(last).argmax())
                n += top in model.slot_ids[:len(r["options"])]
        return n / len(rows)
    no_mask = getattr(model, "_no_mask", None)
    if no_mask is not None and len(rows) > 1 and getattr(model.device, "type", "cpu") != "cpu":
        seqs = [write._ids(model, r, fmt) for r in rows]
        order = sorted(range(len(rows)), key=lambda i: len(seqs[i]))
        pad = getattr(getattr(model, "tok", None), "pad_token_id", 0) or 0
        i = 0
        with torch.inference_mode():
            while i < len(order):
                j = i + 1
                while j < len(order) and (j - i + 1) * len(seqs[order[j]]) <= batch_tokens:
                    j += 1
                grp = order[i:j]
                x = torch.full((len(grp), len(seqs[grp[-1]])), pad, dtype=torch.long, device=model.device)
                ends = torch.empty(len(grp), dtype=torch.long, device=model.device)
                for bi, k in enumerate(grp):
                    s = seqs[k]
                    x[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=model.device)
                    ends[bi] = len(s) - 1
                model.rows = [rows[k] for k in grp]
                last = model.backbone(input_ids=x, use_cache=False, attention_mask=no_mask).last_hidden_state[torch.arange(len(grp), device=model.device), ends]
                tops = model.head(last).argmax(-1).tolist()
                for k, top in zip(grp, tops):
                    n += top in model.slot_ids[:len(rows[k]["options"])]
                i = j
        return n / len(rows)
    for r in rows:
        ids = torch.tensor([write._ids(model, r, fmt)], device=model.device)
        with torch.inference_mode():
            kw = {"attention_mask": no_mask} if no_mask is not None else {}
            top = int(model.head(model.backbone(input_ids=ids, use_cache=False, **kw).last_hidden_state[0, -1]).argmax())
        n += top in model.slot_ids[:len(r["options"])]
    return n / len(rows)


def _reg_cost(e):
    """Scalar worst-case regression cost across retention right-to-wrong, retention accuracy drop, and far-wording drop."""
    r2w = float(e.get("ret_r2w", 0.0) or 0.0)
    rdrop = max(0.0, -float(e.get("ret_delta", 0.0) or 0.0))
    fdrop = max(0.0, -float(e.get("far_delta", 0.0) or 0.0))
    return max(r2w, rdrop, fdrop)


def pareto_frontier(res):
    """Non-dominated operating points trading task accuracy (`dev_acc` or `hits.mean()`) against `_reg_cost(e)`
    (worst of retention r2w, retention acc drop, and far-wording acc drop). Sorted from lowest regression to highest."""
    pts = []
    for i, e in enumerate(res):
        acc = float(e["dev_acc"]) if "dev_acc" in e else float(e["hits"].mean())
        pts.append((i, acc, _reg_cost(e), float(e.get("kl") or 0.0)))
    # Sort by (reg_cost asc, acc desc, kl asc); keep strictly increasing accuracy envelope.
    pts.sort(key=lambda t: (round(t[2], 6), -round(t[1], 6), t[3]))
    front, best_acc = [], -1.0
    for i, acc, cost, kl in pts:
        if acc > best_acc + 1e-9:
            best_acc = acc
            front.append({"index": i, "args": res[i]["args"], "dev_acc": round(acc, 4), "max_regression": round(cost, 4),
                          "ret_r2w": round(float(res[i].get("ret_r2w", 0.0) or 0.0), 4),
                          "ret_delta": round(float(res[i].get("ret_delta", 0.0) or 0.0), 4),
                          **({"far_acc": round(float(res[i]["far_acc"]), 4), "far_delta": round(float(res[i]["far_delta"]), 4)}
                             if "far_acc" in res[i] else {}),
                          "ece": round(float(res[i].get("ece", 0.0) or 0.0), 4),
                          "kl": None if res[i].get("kl") is None else round(float(res[i]["kl"]), 4)})
    return front


def shortlist(res, keep=3, kl_max=None, changed_max=None, ret_loss_max=None, ret_drop_max=None,
              far_drop_max=None, ece_max=None, regression_weight=0.0):
    """Settings within all user-configured safety budgets (KL, retention changed, retention right-to-wrong, retention
    acc drop, far-wording drop, ECE), ranked by `acc_A - regression_weight * reg_cost` (ties to smaller regression/KL)."""
    ok = [
        e for e in res
        if (kl_max is None or (e["kl"] or 0.0) <= kl_max)
        and (changed_max is None or e.get("ret_changed", 0.0) <= changed_max)
        and (ret_loss_max is None or e.get("ret_r2w", 0.0) <= ret_loss_max)
        and (ret_drop_max is None or max(0.0, -float(e.get("ret_delta", 0.0) or 0.0)) <= ret_drop_max)
        and (far_drop_max is None or max(0.0, -float(e.get("far_delta", 0.0) or 0.0)) <= far_drop_max)
        and (ece_max is None or float(e.get("ece", 0.0) or 0.0) <= ece_max)
    ]
    w = float(regression_weight or 0.0)
    return sorted(ok, key=lambda e: (-(e["acc_A"] - w * _reg_cost(e)), _reg_cost(e), e["kl"] or 0.0))[:keep]


def procedure(res, base, splits, kl_max=None, changed_max=None, ret_loss_max=None, ret_drop_max=None,
              far_drop_max=None, ece_max=None, regression_weight=0.0):
    """Repeated select-on-A, score-on-B. res[i]["hits"] and base are per-row arrays over dev; splits a list of
    (A indices, B indices). Returns the mean slice-B gain of the picked setting, its spread, and win counts by index."""
    gains, wins = [], {}
    for a, b in splits:
        top = shortlist([{**e, "acc_A": float(e["hits"][a].mean()), "i": i} for i, e in enumerate(res)], 1,
                        kl_max=kl_max, changed_max=changed_max, ret_loss_max=ret_loss_max, ret_drop_max=ret_drop_max,
                        far_drop_max=far_drop_max, ece_max=ece_max, regression_weight=regression_weight)
        if not top:
            continue
        w = top[0]["i"]
        wins[w] = wins.get(w, 0) + 1
        gains.append(float(res[w]["hits"][b].mean() - base[b].mean()))
    if not gains:
        return {"splits": 0, "gain_mean": None, "wins": {}}
    return {"splits": len(gains), "gain_mean": float(np.mean(gains)), "gain_p2.5": float(np.percentile(gains, 2.5)),
            "gain_p97.5": float(np.percentile(gains, 97.5)), "wins": wins}


def pick(res, base, P, groups, min_win_share=0.5):
    """Index of the setting to pick, or None. It must win at least min_win_share of the splits (a moving winner is
    noise), and, because repeated splits cannot remove luck on dev as a whole, its paired grouped-bootstrap gain over
    the untouched model on all of dev must clear zero (95%): the sealed look, not this gate, confirms (H43)."""
    if not P["wins"] or P["gain_mean"] is None or P["gain_mean"] <= 0:
        return None
    top = max(P["wins"], key=lambda i: (P["wins"][i], -(res[i]["kl"] or 0)))
    if P["wins"][top] < min_win_share * P["splits"]:
        return None
    lo = stats.boot([1.0] * len(base), list(res[top]["hits"]), groups, base=list(base))[1]
    return top if lo > 0 else None


def _gc():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def main(cfg, out):
    sp = cfg["search"]
    fmt = cfg["task"]["state_format"]
    dev = data.load(os.path.join(out, "dev.jsonl"))
    f = sp.get("screen_fraction", 0.4)
    pos = {r["id"]: i for i, r in enumerate(dev)}
    splits = []
    for k in range(sp.get("splits", 20)):
        sl = data.split(dev, {"A": f, "B": 1 - f}, f"search:{k}")
        if sl["A"] and sl["B"]:
            splits.append((np.array([pos[r["id"]] for r in sl["A"]]), np.array([pos[r["id"]] for r in sl["B"]])))
    assert splits, "dev is too small to split into two search slices"
    rt = cfg.get("retention", {})
    ret = [r for i in range(len(rt.get("rows", []))) for r in data.load(os.path.join(out, f"retention_{i}_dev.jsonl"))]
    far_path = os.path.join(out, "novel_dev.jsonl")
    far = data.load(far_path) if os.path.exists(far_path) and sp.get("score_far", True) else []
    texts = [cap_mod.user_text(data.state(r, rt.get("state_format", "{utterance}")), r["instruction"], r["options"])
             for r in ret[:sp.get("kl_rows", 50)]]
    assert texts or sp.get("kl_max") is None, "kl_max needs retention dev rows to measure KL on"
    # KL on the task's own prompts too (RL's Razor: forgetting tracks KL on the new task's inputs); recorded for R10.
    # Spread over dev so the prompts come from many conversations. shortcut: raw user text, no system line or chat
    # template (as the retention KL); render through the model's template if a screen comes to depend on it
    k_ = sp.get("kl_rows", 50)
    ttexts = [cap_mod.user_text(data.state(r, fmt), r["instruction"], r["options"]) for r in dev[::max(1, len(dev) // k_)][:k_]]
    S, keys = settings(sp)
    print(f"search: {len(S)} settings of {sp['edit']}; {len(dev)} dev rows, {len(splits)} A/B splits, KL on {len(texts)} + {len(ttexts)} prompts"
          + (f", far {len(far)} rows" if far else ""))
    base = load_model(cfg)
    bs = cfg["model"].get("batch_size", 1)  # batching only pays on CUDA; on MPS the check would fail and cost a pass
    base_d, base_tok, base_ttok = score(base, dev, fmt, bs), base_topk(base, texts), base_topk(base, ttexts)
    base_rs = score(base, ret, fmt, bs) if ret else None  # scored as the pipeline's retention captures are
    base_fs = score(base, far, fmt, bs) if far else None
    base_h, base_r, base_f = base_d["hit"], base_rs and base_rs["hit"], base_fs and base_fs["hit"]
    probe_step = max(1, len(dev) // 200)
    probe_idx = list(range(0, len(dev), probe_step))[:200]
    probe = [dev[i] for i in probe_idx]  # the generation check, on a spread sample
    base_ans = answered(base, probe, fmt)
    # Keep ONE loaded model and a CPU snapshot of its untouched weights: avoids reloading 1.6 GB from disk per setting.
    has_bb = hasattr(base, "backbone") and hasattr(base, "head")
    edit_fn = cap_mod.load_edit(sp["edit"]) if has_bb else None
    base_cpu = {k: v.detach().cpu().clone() for k, v in cap_mod.tensors((base.backbone, base.head)).items()} if has_bb else None
    # each finished setting is appended here, so a crash or an extended grid resumes instead of starting over; the key
    # holds the edit's source, the setting and what it was scored on
    part = os.path.join(out, "search.partial.jsonl")
    done = {}
    if os.path.exists(part):
        for x in open(part):
            if x.strip():
                e = json.loads(x)
                done[e.pop("key")] = e
    src = ledger.sha(source_file(sp["edit"]))
    res, tails = [], {}  # tails: block -> the dev and retention rows' states entering it, shared by every setting that edits no earlier block
    for s in S:
        # a setting that names files is that content: a candidate fitted again under the same name is scored again
        files = [ledger.sha(f) for v in s.values() for f in ([v] if isinstance(v, str) else v if isinstance(v, list) else []) if isinstance(f, str) and os.path.isfile(f)]
        key = ledger.sha_text(json.dumps({"edit": sp["edit"], "src": src, "args": s, "texts": texts, "ttexts": ttexts, "ret": len(ret),
                                          "code": cap_mod.code_sha(), **({"files": files} if files else {})}, sort_keys=True, default=str))
        if key in done:
            e = {**done[key], "hits": np.array(done[key]["hits"])}
            res.append(e)
            print(f"  {json.dumps({k: s[k] for k in keys})} dev {e['hits'].mean():.4f} (saved)", flush=True)
            continue
        if has_bb:
            with torch.no_grad():
                edit_fn(base, **s)
            cur_t = cap_mod.tensors((base.backbone, base.head))
            m_edit = cap_mod.edit_stats(base_cpu, (base.backbone, base.head))
            m = base
        else:
            m = load_model(cfg, {"name": "s", "edit": sp["edit"], "args": s})
            m_edit = getattr(m, "edit", None)
        k = first_block(m_edit.get("changed", [])) if m_edit else 0
        # shortcut: the states of every row stay in memory (about 0.5 MB a row at 0.8B), so only up to `tail_rows` rows; a disk store beyond that
        if k and len(dev) + len(ret) + len(far) <= sp.get("tail_rows", 3500):
            k0 = max((b for b in tails if b <= k), default=k)
            if k0 not in tails:
                from . import write
                tails[k0] = [write.Tail(m, rows, fmt, k0) if rows else None for rows in (dev, ret, far)]
                print(f"  scoring from block {k0}: " + ("the earlier blocks run once for all settings" if all(t is None or t.ok for t in tails[k0])
                                                         else "differs from whole passes on this model, so whole passes are used"), flush=True)
            td, tr, tf = tails[k0] if all(t is None or t.ok for t in tails[k0]) else (None, None, None)
        else:
            td = tr = tf = None
        e = {"args": s, "edit": m_edit and {k_: v for k_, v in m_edit.items() if k_ != "changed"}, "hits": (sd := score(m, dev, fmt, bs, td))["hit"],
             "kl": kl_topk(m, texts, base_tok) if texts else None, "kl_task": kl_topk(m, ttexts, base_ttok),
             "answered": answered(m, probe, fmt, tail=td, probe_idx=probe_idx) if td is not None else answered(m, probe, fmt), **regress(sd, base_d, dev)}
        if ret:  # measured damage beside the KL screens, so each search adds evidence on whether KL tracks it (R2, R10)
            g = regress(sr := score(m, ret, fmt, bs, tr), base_rs, ret)
            e.update(ret_delta=float((sr["hit"] - base_r).mean()), ret_r2w=g["lost"], ret_changed=g["changed"], ret_ece=g["ece"])
        if far:
            gf = regress(sf := score(m, far, fmt, bs, tf), base_fs, far)
            e.update(far_acc=float(sf["hit"].mean()), far_delta=float((sf["hit"] - base_f).mean()), far_r2w=gf["lost"], far_changed=gf["changed"])
        # Restore untouched weights in-place (only changed tensors); reload only if shapes changed (e.g. edits.widen).
        if has_bb:
            shape_changed = any(cur_t[ck].shape != base_cpu[ck].shape for ck in m_edit.get("changed", []))
            if shape_changed:
                del base
                _gc()
                base = load_model(cfg)
                base_cpu = {ck: v.detach().cpu().clone() for ck, v in cap_mod.tensors((base.backbone, base.head)).items()}
            else:
                with torch.no_grad():
                    for ck in m_edit.get("changed", []):
                        cur_t[ck].copy_(base_cpu[ck].to(cur_t[ck].device))
        else:
            del m
            _gc()
        res.append(e)
        with open(part, "a") as fh:
            fh.write(json.dumps({**e, "hits": e["hits"].tolist(), "key": key}, default=str) + "\n")
        print(f"  {json.dumps({k: s[k] for k in keys})} dev {e['hits'].mean():.4f} (base {base_h.mean():.4f}) "
              f"KL {e['kl'] if e['kl'] is None else round(e['kl'], 4)} KL task {e['kl_task']:.4f}"
              + (f" retention {e['ret_delta']:+.3f} (right to wrong {e['ret_r2w']:.3f}, answers changed {e['ret_changed']:.3f}, calibration error {e['ret_ece']:.3f})" if ret else "")
              + f" task answers changed {e['changed']:.3f} (right to wrong {e['lost']:.3f}), calibration error {e['ece']:.3f}"
              + f" answers with an option letter {e['answered']:.3f} (base {base_ans:.3f}) peak {peak_gb():.2f} GB", flush=True)
    del base, base_cpu
    _gc()
    P = procedure(res, base_h, splits, kl_max=sp.get("kl_max"), changed_max=sp.get("changed_max"),
                  ret_loss_max=sp.get("ret_loss_max"), ret_drop_max=sp.get("ret_drop_max"),
                  far_drop_max=sp.get("far_drop_max"), ece_max=sp.get("ece_max"),
                  regression_weight=sp.get("regression_weight", 0.0))
    front = pareto_frontier(res)
    if front:
        print("pareto frontier (accuracy vs worst-case regression):")
        for pt in front:
            far_s = f" far {pt['far_acc']:.4f} ({pt['far_delta']:+.3f})" if "far_acc" in pt else ""
            print(f"  dev {pt['dev_acc']:.4f} | max_reg {pt['max_regression']:.4f} (ret_r2w {pt['ret_r2w']:.4f}, ret_d {pt['ret_delta']:+.3f}{far_s}) | ece {pt['ece']:.3f} | {json.dumps({k: pt['args'][k] for k in keys})}")
    for i, n in sorted(P["wins"].items(), key=lambda x: -x[1]):
        print(f"  won {n} of {P['splits']} splits: {json.dumps({k: res[i]['args'][k] for k in keys})}")
    if P["gain_mean"] is not None:
        print(f"procedure: mean slice-B gain over the untouched model {P['gain_mean']:+.4f} "
              f"(splits 2.5-97.5%: {P['gain_p2.5']:+.4f} to {P['gain_p97.5']:+.4f})")
    i = pick(res, base_h, P, [r["group_id"] for r in dev], sp.get("min_win_share", 0.5))
    pick_ = None if i is None else res[i]
    for e in res:
        e["dev_acc"] = float(e.pop("hits").mean())
    P["wins"] = {json.dumps(res[i]["args"], sort_keys=True): n for i, n in P["wins"].items()}
    base_ece = {"dev": regress(base_d, base_d, dev)["ece"], **({"retention": regress(base_rs, base_rs, ret)["ece"]} if ret else {})}
    json.dump({"search": sp, "base_dev_acc": float(base_h.mean()), **({"base_far_acc": float(base_f.mean())} if far else {}),
               "base_answered": base_ans, "base_ece": base_ece, "pareto": front, "settings": res, "procedure": P, "pick": pick_, "n_settings": len(S)},
              open(os.path.join(out, "search.json"), "w"), indent=1, default=str)
    ledger.rec(kind="search", task=cfg["task"]["id"], run=out, edit=sp["edit"], n_settings=len(S), pick=pick_ and pick_["args"])
    if not pick_:
        print(f"\nno pick: the procedure does not beat the untouched model, no setting won {sp.get('min_win_share', 0.5):.0%} "
              f"of the splits, or the winner's dev gain does not clear zero at 95% ({len(S)} settings tried; record that too). Next: a lesson in "
              f"the registry, then another card, or a frontier scan (docs/surgery/RESEARCH.md#frontier-scan)")
    else:
        name = sp.get("name", "search-pick")
        print(f"\npick ({len(S)} settings tried; say so in the pre-registration):\n\n[[candidate]]\nname = \"{name}\"\nedit = \"{sp['edit']}\"\n"
              f"args = {{ {', '.join(f'{k} = {json.dumps(v)}' for k, v in pick_['args'].items())} }}")
