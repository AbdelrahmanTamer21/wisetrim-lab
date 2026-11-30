"""wisetrim-lab locate <config>: which MLP neurons work against the wanted answers, and which ones other tasks lean on.

    [locate]
    rows = "path.jsonl"        # optional: rows whose gold is the wanted answer (default: this task's train rows)
    n = 400                    # rows scored (seeded sample)
    keep = 200                 # retention dev rows scored for the guard (needs [retention])
    max_tokens = 384           # longer prompts are skipped: memory grows with length
    module = "layers.{}.mlp.down_proj"

For every neuron (an input column of each block's MLP output matrix) and every row: activation x gradient of the
wanted answer's margin (its letter's logit minus the best other letter's), summed over positions. That is the
first-order change in the margin if the neuron were removed, with the sign turned so that
  harm > 0   the neuron lowers the wanted answer's margin on these rows: scaling it down should help;
  keep       how much the untouched model's own answers on retention rows move with it, in absolute value.
Writes locate.pt to the run dir and prints the [search] block that screens `wisetrim_lab.edits:patch` over k, with the
random-neuron control beside it. Only train rows (or yours) and retention dev rows are read; rows from a sealed
conversation are refused. Gradients run in the config's dtype: in bfloat16 a 0.8B model holds 3.1 GB on a laptop GPU
(4.9 GB process peak) and picks the same neurons as float32 (98% of the top 4,096, measured), which needs 7.3 GB.
"""
import os
import random

import torch

from . import data
from . import capture as cap_mod


def scores(model, rows, keep_rows, fmt, module="layers.{}.mlp.down_proj", max_tokens=384, log=print):
    """{harm, keep: [blocks, neurons] float64, n, n_keep, skipped, module}. `model` is a capture.Model."""
    mods = dict(model.backbone.named_modules())
    names = [module.format(i) for i in range(len(model.backbone.layers))]
    acts, hooks = {}, [model.backbone.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))]  # puts every activation in the graph
    for li, nm in enumerate(names):
        hooks.append(mods[nm].register_forward_pre_hook(lambda m, i, li=li: acts.__setitem__(li, i[0])))
    width = mods[names[0]].in_features
    out = {"harm": torch.zeros(len(names), width, dtype=torch.float64), "keep": torch.zeros(len(names), width, dtype=torch.float64)}
    n = {"harm": 0, "keep": 0, "skipped": 0}
    try:
        for kind, rs in (("harm", rows), ("keep", keep_rows)):
            for j, r in enumerate(rs):
                ids = model.ids(data.state(r, fmt), r["instruction"], r["options"], r.get("descriptions"))
                if len(ids) > max_tokens:
                    n["skipped"] += 1
                    continue
                model.rows = [r]
                kw = {"attention_mask": model._no_mask} if getattr(model, "_no_mask", None) is not None else {}
                last = model.backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False, **kw).last_hidden_state[0, -1]
                if hasattr(model, "slot_logits"):
                    lg = model.slot_logits(last, len(r["options"]))
                else:
                    lg = model.head(last).float()[model.slot_ids[:len(r["options"])]]
                g = r["options"].index(r["gold"]) if kind == "harm" else int(lg.argmax())  # keep rows: the model's own answer
                margin = lg[g] - torch.cat([lg[:g], lg[g + 1:]]).max()
                grads = torch.autograd.grad(margin, [acts[li] for li in range(len(names))])
                for li in range(len(names)):
                    c = (acts[li].detach() * grads[li]).sum((0, 1)).cpu().double()  # detached: an attached sum keeps every row's graph alive
                    out[kind][li] += -c if kind == "harm" else c.abs()
                n[kind] += 1
                acts.clear(); model._cap.clear(); del grads, margin, lg, last  # the capture hooks hold graph slices too
                if model.device.type == "mps":
                    cap_mod._MPS[0] = max(cap_mod._MPS[0], torch.mps.driver_allocated_memory())  # the peak `pipeline.peak_gb` reports
                    if j % 50 == 49:
                        torch.mps.empty_cache()
                if j % 100 == 99:
                    log(f"{kind} rows {j + 1}/{len(rs)}" + (f", gpu {cap_mod.mps_peak() / 2**30:.1f} GB" if model.device.type == "mps" else ""))
    finally:
        for h in hooks:
            h.remove()
    assert n["harm"], "no row fits max_tokens; raise [locate] max_tokens"
    return {"harm": out["harm"] / n["harm"], "keep": out["keep"] / max(1, n["keep"]), "n": n["harm"], "n_keep": n["keep"],
            "skipped": n["skipped"], "module": module}


def main(cfg, out):
    from . import pipeline
    lc, fmt = cfg.get("locate", {}), cfg["task"]["state_format"]
    assert os.path.exists(os.path.join(out, "train.jsonl")), "run `wisetrim-lab run <config> --stage prepare` first"
    if lc.get("rows"):
        rows = pipeline.task_rows(cfg, lc["rows"])
        pipeline.refuse_sealed(out, rows)
    else:
        rows = data.load(os.path.join(out, "train.jsonl"))
    random.Random(0).shuffle(rows)
    keep = [r for i in range(len(cfg.get("retention", {}).get("rows", []))) for r in data.load(os.path.join(out, f"retention_{i}_dev.jsonl"))]
    random.Random(1).shuffle(keep)
    if not keep:
        print("no [retention] rows: the guard is zero, so the ranking ignores what other tasks need")
    m = cfg["model"]
    model = cap_mod.Model(m["path"], m.get("revision"), layers=m.get("layers", "auto"), device=m.get("device"),
                          dtype=m.get("dtype", "bfloat16"), chat_template=m.get("chat_template", "qwen3_5"))
    for p in list(model.backbone.parameters()) + list(model.head.parameters()):
        p.requires_grad_(False)
    s = scores(model, rows[:lc.get("n", 400)], keep[:lc.get("keep", 200)], fmt, lc.get("module", "layers.{}.mlp.down_proj"),
               lc.get("max_tokens", 384))
    path = os.path.join(out, "locate.pt")
    torch.save(s, path)
    score = s["harm"] - s["keep"]
    top = torch.topk(score.flatten(), 4096).indices // score.shape[1]
    print(f"scored {s['n']} rows and {s['n_keep']} retention rows ({s['skipped']} skipped as too long), peak {pipeline.peak_gb():.1f} GB")
    print("top 4096 neurons per block: " + " ".join(f"{b}:{int((top == b).sum())}" for b in range(score.shape[0]) if (top == b).any()))
    print(f'''saved {path}. Screen it on dev, with the random control beside it:

[search]
edit = "wisetrim_lab.edits:patch"
args = {{ path = "{path}" }}
grid = {{ k = [256, 1024, 4096], factor = [0.2] }}

[[candidate]]                # the control: same blocks, random neurons. A patch that does not beat it found nothing.
name = "patch-random"
edit = "wisetrim_lab.edits:patch"
args = {{ path = "{path}", k = 1024, seed = 0 }}''')
