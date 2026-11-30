"""One look at the second half of the airline test conversations (half B) with the paper's recipes. Done on 2026-11-30;
the look phase refuses to run again.
  fit          refit every graft recipe, save the weights, score dev, test half A and far-wording dev (all open) beside
               the paper's figures
  lora [w4x]   train the KL Retention-LoRA baseline (block 12, rank 14), save it, score the same open sets; `w4x` adds
               the 275 wordings four times over, as the +w4x grafts get
  extra        the unrelated-task set and the sealed far set (opened before; the look is recorded) for every saved arm
  look         load those weights, record the look in the ledger, score half B
  look smoke   the look's code path on 16 dev rows and a throwaway ledger; scores no half-B row
Predictions and the choice of lead method were written first: cf_iter/prereg.md, H130.
Neither `fit`, `lora` nor `extra` scores a half-B row. Run: python run_half_b_confirm.py fit, then lora, lora w4x, extra, look."""
import json
import os
import random
import re
import sys
import time
import warnings

import torch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_lora_equal_data as L  # noqa: E402  the LoRA recipe and the scoring helpers, used as they are
import run_paper_fixes_onejev as P  # noqa: E402  the bag-of-words recipe

from wisetrim_lab import capture, data, edits, graft, ledger, mps_gdn, write  # noqa: E402

PHASE, OPT = sys.argv[1], (sys.argv[2:] + [""])[0]
assert (PHASE, OPT) in (("fit", ""), ("lora", ""), ("lora", "w4x"), ("extra", ""), ("look", ""), ("look", "smoke"))
SMOKE = OPT == "smoke"
LAB, CF, RUN = L.LAB, L.CF, L.RUN
GRAFTS, LORAS = f"{HERE}/half_b_grafts.pt", {"kl_ret_lora_b12": f"{HERE}/half_b_lora.pt", "kl_ret_lora_b12_w4x": f"{HERE}/half_b_lora_w4x.pt"}
OUT = f"{HERE}/half_b_confirm{'_smoke' if SMOKE else ''}.json"
# Before any model is loaded. The ledger entry also covers a look whose result file is missing or was never written.
DONE = "half_b" in (json.load(open(OUT)) if os.path.exists(OUT) else {})
if PHASE == "look" and not SMOKE and (DONE or any(e.get("set") == "test, half B" for e in ledger.records("test_look"))):
    sys.exit("half B was scored once (prereg.md H130, ledger look cfe1f9b4bdab, result in half_b_confirm.json). It is not scored again.")
if DONE and not SMOKE:
    sys.exit("half_b_confirm.json is the published record of the look. Move it aside before refitting; no phase overwrites it.")
REASON = ("the full test file was scored on 2026-11-07 and 2026-11-09 by earlier methods, and unseen_audit.json scored 500 test "
          "rows of unrecorded selection; first look at half B with these recipes (prereg.md H130)")
PAPER = {"mse_b12": ("paper_fixes_onejev_distill.json", "one_block_mse_10k_3seed"),
         "distill_b12": ("paper_fixes_onejev_distill.json", "distill_1block_10k_3seed"),
         "distill_b12_w4x": ("paper_fixes_onejev_distill.json", "distill_1block_10k_w4x_3seed"),
         "mse_b13": ("paper_fixes_r2_qwen25_b13.json", "onejev_b13_3seed", "mse_b13_3seed"),
         "distill_b13": ("paper_fixes_r2_qwen25_b13.json", "onejev_b13_3seed", "distill_b13_3seed"),
         "cascade_safe": ("paper_fixes_r3.json", "part1_onejev", "fixed_cascade_onejev", "cascade_safe"),
         "cascade_bal": ("paper_fixes_r3.json", "part1_onejev", "fixed_cascade_onejev", "cascade_bal"),
         "kl_ret_lora_b12": ("paper_fixes_onejev_lora.json", "lora_ret_b12_r14"), "untouched": ("paper_fixes_onejev.json", "untouched"),
         "bag_of_words": ("paper_fixes_onejev.json", "bow_10k"), "bag_of_words_w4x": ("paper_fixes_onejev.json", "bow_10k_w4x")}


class _Sub:
    def __init__(self, layers): self.layers = layers


def paper(arm):
    """The paper's own dev, half-A and far-wording dev accuracy for this arm and seed, or None for an arm it never ran."""
    name, sd = re.fullmatch(r"(.*?)(?:_s(\d))?", arm).groups()
    if name not in PAPER:
        return None
    f, *keys = PAPER[name]
    d = json.load(open(f"{HERE}/{f}"))
    for k in keys + ([f"seed_{sd}"] if sd else []):
        d = d[k]
    return [d[k]["acc"] for k in ("dev_2242", "test_2180", "clinc_dev_708")]


t0 = time.time()
os.chdir(LAB)
ns = {}
exec(open(f"{CF}/variants_src.txt").read().replace('DESCS = {"human": HUMAN,', "DESCS = {"), ns)
fmt = "A: {history}\nB: {utterance}"
model = capture.Model(L.MODEL_PATH, None, layers=[12], dtype="bfloat16")
mps_gdn.install()
for p in model.backbone.parameters():
    p.requires_grad_(False)
train, dev_all, test_all, novel_dev = (data.load(f"{RUN}/{k}.jsonl") for k in ("train", "dev", "test", "novel_dev"))
byid = {r["id"]: r for r in train + dev_all + test_all + novel_dev}
labels = sorted(train[0]["options"])
tab = torch.load(f"{CF}/h113/h113_table.pt", map_location="cpu", weights_only=False)
r19, r22 = json.load(open(f"{CF}/h119/h119_rows.json")), json.load(open(f"{CF}/h122/h122_rows.json"))
fit_rows = [byid[i] for i in tab["ids"]]
wordings = data.load(f"{LAB}/data/airline_wordings.jsonl")  # 25 wordings per intent: the +w4x arms fit on them 4 times over
dev = [byid[i] for i in r19["airline dev"]["ids"]]
half_a = [byid[i] for i in r22["test, half A"]["ids"]]
half_b = [r for r in test_all if r["group_id"] not in {r["group_id"] for r in half_a}]
assert len(half_a) == 2180 and len(half_b) == 2098 and len(half_a) + len(half_b) == len(test_all)
assert not {r["group_id"] for r in half_b} & {r["group_id"] for r in train + dev_all + half_a + wordings}, \
    "half B shares a conversation with an open set"
OPEN = {"dev_2242": dev, "test_half_a_2180": half_a, "far_dev_708": [byid[i] for i in r19["far wordings (CLINC, six shared intents)"]["ids"]]}
mlp12, mlp13 = model.backbone.layers[12].mlp, model.backbone.layers[13].mlp
pool_p = data.load(f"{LAB}/runs/skill/pool2_rows.jsonl")[:200]


def score(rows, tail):
    r = L.eval_logits(rows, L.score_tail(model, tail))
    return {"acc": float(r["hit"].mean()), "ece": r["ece"], "hits": "".join("1" if h else "0" for h in r["hit"]),
            "picks": "".join(chr(65 + row["options"].index(p)) for row, p in zip(rows, r["pick"]))}  # the option chosen, as a letter


def bag_of_words(fit, rows):
    hit = [p == r["gold"] for p, r in zip(P.bag_of_words(fit, rows), rows)]
    return {"acc": sum(hit) / len(hit), "hits": "".join("1" if h else "0" for h in hit)}


def with_graft(obj, fn):
    tmp = f"{HERE}/_half_b_tmp.pt"
    torch.save(obj, tmp)
    with torch.no_grad():
        edits.graft(model, tmp)
    try:
        return fn()
    finally:
        with torch.no_grad():
            edits.ungraft(model, tmp)
        os.remove(tmp)


def with_lora(deltas, fn):
    ws = [getattr(model.backbone.layers[b].mlp, n).weight for b, n in deltas]
    keep = [w.detach().clone() for w in ws]  # adding then subtracting a delta does not give bfloat16 weights back exactly
    L.apply_deltas(model, deltas, +1.0)
    try:
        return fn()
    finally:
        with torch.no_grad():
            for w, k in zip(ws, keep):
                w.copy_(k)


def run(sets, grafts=None, loras=None, bow=False):
    """Score every arm given on every set. `fit`, `lora` and `look` all go through here."""
    mps_gdn.fuse_model(_Sub(model.backbone.layers[14:]))
    tails = {k: write.Tail(model, v, fmt, 12) for k, v in sets.items()}
    all_sets = lambda: {k: score(sets[k], tails[k]) for k in sets}
    res = {"untouched": all_sets()}

    def show(arm):
        line = "  ".join(f"{k} {100 * v['acc']:.2f}" for k, v in res[arm].items())
        if "dev_2242" in sets and paper(arm):
            line += "   paper: " + " / ".join(f"{100 * x:.2f}" for x in paper(arm))
        print(f"  [{arm}] {line} ({time.time() - t0:.0f}s)", flush=True)

    show("untouched")
    for arm, obj in (grafts or {}).items():
        res[arm] = with_graft(obj, all_sets)
        show(arm)
    for arm, deltas in (loras or {}).items():
        res[arm] = with_lora(deltas, all_sets)
        show(arm)
    if bow:
        for arm, fit in (("bag_of_words", fit_rows), ("bag_of_words_w4x", fit_rows + wordings * 4)):
            res[arm] = {k: bag_of_words(fit, v) for k, v in sets.items()}
            show(arm)
    return res


def save(key, value):
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    out[key] = value
    json.dump(out, open(OUT, "w"), indent=1)


if PHASE == "fit":
    y = torch.tensor([labels.index(r["gold"]) for r in fit_rows])
    yw = torch.tensor([labels.index(r["gold"]) for r in wordings]).repeat(4)
    X12, D12, Xh12 = tab["X"].float(), tab["D"].float(), tab["Xh"].float()
    Xneg12 = torch.cat([tab["Xp"].float(), tab["Xo"].float(), tab["Xpo"].float()])
    d13 = torch.load(f"{HERE}/onejev_D13.pt", map_location="cpu", weights_only=False)
    D13 = (d13["D13"] if "D13" in d13 else d13["D"]).float()
    c13 = torch.load(f"{HERE}/onejev_b13_equal10k.pt", map_location="cpu", weights_only=False)
    X13, X13neg = c13["X13"].float(), c13["X13neg"].float()
    held = [r for r in train if r["id"] not in set(tab["ids"])][:300]
    sn_a, sn_o = graft.inputs(model, held[:200] + pool_p, fmt, mlp13, others=4)  # run_r3_accept_push.py: 2,000 rows, more than the width
    seen_next = torch.cat([sn_a, sn_o])
    Xw12, Xw13 = (graft.inputs(model, wordings, fmt, m, others=0)[0].float().cpu().repeat(4, 1) for m in (mlp12, mlp13))
    idx12, _ = graft.unused(mlp12, torch.cat([X12[:2000], Xneg12[:8000]]), 64)
    idx13, _ = graft.unused(mlp13, torch.cat([X13[:2000], X13neg[:8000]]), 64)
    h119 = torch.load(f"{CF}/h119/h119_grafts.pt", map_location="cpu", weights_only=False)

    def pack(block, mlp, idx, G, U, Dn):
        return {"block": block, "neurons": idx, "gate": G, "up": U, "down": Dn, "was": edits.rows_sha(mlp, idx),
                "old": [mlp.gate_proj.weight[idx].detach().cpu().clone(), mlp.up_proj.weight[idx].detach().cpu().clone(),
                        mlp.down_proj.weight[:, idx].detach().cpu().clone()]}

    def fit(X, D, Xneg, labels_y=None, **more):
        kw = dict(lam=10.0, steps=3000, device=model.device, batch=4096, log=lambda _: None)
        if labels_y is None:  # the plain graft
            return graft.fit(X, D[y], Xneg, 64, wd=0.0, gate_reg=0.0, bias_init=0.0, **kw, **more)
        return graft.fit(X, D[labels_y], Xneg, 64, wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D, loss="ce", labels_y=labels_y,
                         distill=True, distill_temp=0.35, distill_C=0.05, **kw, **more)

    G = {}
    for sd in (0, 1, 2):
        G[f"mse_b12_s{sd}"] = pack(12, mlp12, h119["neurons"], *h119[f"graft, seed {sd}"])  # the stored grafts the paper scored
        G[f"distill_b12_s{sd}"] = pack(12, mlp12, idx12, *fit(X12, D12, Xneg12, y, seed=sd))
        G[f"distill_b12_w4x_s{sd}"] = pack(12, mlp12, idx12, *fit(torch.cat([X12, Xw12]), D12, Xneg12, torch.cat([y, yw]), seed=sd))
        G[f"mse_b13_s{sd}"] = pack(13, mlp13, idx13, *fit(X13, D13, X13neg, seed=sd))
        G[f"distill_b13_s{sd}"] = pack(13, mlp13, idx13, *fit(X13, D13, X13neg, y, seed=sd))
        G[f"distill_b13_w4x_s{sd}"] = pack(13, mlp13, idx13, *fit(torch.cat([X13, Xw13]), D13, X13neg, torch.cat([y, yw]), seed=sd))
        for name, th, ds in (("cascade_safe", 2.0, 1.08), ("cascade_bal", 0.8, 1.35)):
            G[f"{name}_s{sd}"] = graft.cascade(model, fmt, labels, X12, y, Xneg12, Xh12, D13, 12, seen_next, held[:32], theta=th,
                                               alpha_g=3.5, C=0.02, rho=0.04, rho_g=0.20, tau=0.10, dose=ds, n_dec=128, steps=3000,
                                               cancel_scratch=True, seed=sd, log=lambda _: None)
        print(f"  fitted seed {sd} ({time.time() - t0:.0f}s)", flush=True)
    torch.save(G, GRAFTS)
    save("open_sets_grafts", run(OPEN, grafts=G, bow=True))
elif PHASE == "lora":
    arm = "kl_ret_lora_b12" + ("_w4x" if OPT else "")
    fs = graft.formats({"questions": ns["MORE"][:3], "descriptions": [ns["DESCS"]["a"], ns["DESCS"]["b"]]})
    rng = random.Random(5)
    solve = [graft.reword(r, rng.choice(fs)) for r in fit_rows + (wordings * 4 if OPT else [])]  # the first 10,000 draws are the paper's
    protect = pool_p + data.load(f"{RUN}/retention_0_dev.jsonl")[:100] + data.load(f"{RUN}/retention_1_dev.jsonl")[:100]
    deltas, n_params, secs = L.train_lora_chunked(model, fmt, solve, protect, [12], 14, retention_weight=2.0, lr=8e-4,
                                                  micro_bs=16, grad_accum=1, seed=0)
    deltas = {k: v.detach().cpu() for k, v in deltas.items()}
    torch.save(deltas, LORAS[arm])
    print(f"  LoRA trained: {n_params} weights, {secs}s", flush=True)
    save("open_sets_" + arm, run(OPEN, loras={arm: deltas}))
else:
    G = torch.load(GRAFTS, map_location="cpu", weights_only=False)
    loras = {a: torch.load(f, map_location="cpu", weights_only=False) for a, f in LORAS.items() if os.path.exists(f)}
    art = ledger.sha_text("".join(ledger.sha(f) for f in [GRAFTS] + [LORAS[a] for a in loras]))
if PHASE == "extra":
    seal = {r["id"]: r for r in data.load(f"{RUN}/novel_seal.jsonl")}
    sets = {"unseen_300": data.load(f"{LAB}/runs/skill/unseen_measure.jsonl"), "novel_seal_192": [seal[i] for i in r22["sealed far set"]["ids"]]}
    print(ledger.open_tests([("sealed far set", sets["novel_seal_192"], ledger.sha(f"{RUN}/novel_seal.jsonl"))], art,
                            reason="opened several times before; scored again for the wording arms and the refitted baselines (prereg.md H130)"), flush=True)
    res = run(sets, grafts=G, loras=loras)
    b = res["untouched"]["unseen_300"]
    changed = lambda r: sum(x != y for x, y in zip(r["picks"], b["picks"])) / len(b["picks"])
    r2w = lambda r: sum(h == "1" and g == "0" for h, g in zip(b["hits"], r["hits"])) / len(b["hits"])  # right before, wrong now
    save("open_extra", {arm: {"unseen_300": {"acc": r["unseen_300"]["acc"], "changed": changed(r["unseen_300"]),
                                             "r2w": r2w(r["unseen_300"])}, "novel_seal_192": r["novel_seal_192"]}
                        for arm, r in res.items()})
elif PHASE == "look":
    rows = dev[:16] if SMOKE else half_b  # a smoke pass never scores a half-B row
    led = "/tmp/half_b_smoke_ledger.jsonl" if SMOKE else None
    pre = ledger.rec(ledger=led, kind="prereg", task="multidogo-airline", text="cf_iter/prereg.md, H130",
                     binding={"weights": art, "script": ledger.sha(os.path.abspath(__file__))})
    status = ledger.open_tests([("test, half B", rows, ledger.sha(f"{RUN}/test.jsonl"))], art, reason=REASON, prereg=pre["id"], ledger=led)
    print(f"look recorded: {status}", flush=True)
    res = run({"test_half_b_2098": rows}, grafts=G, loras=loras, bow=True)
    save("half_b", {"status": status, "prereg": pre["id"], "weights_sha": art, "ids": [r["id"] for r in rows], "arms": res})
    ledger.rec(ledger=led, kind="result", task="multidogo-airline", prereg=pre["id"],
               acc={arm: round(r["test_half_b_2098"]["acc"], 4) for arm, r in res.items()})
print(f"DONE {PHASE} {OPT} {time.time() - t0:.0f}s -> {OUT}", flush=True)
