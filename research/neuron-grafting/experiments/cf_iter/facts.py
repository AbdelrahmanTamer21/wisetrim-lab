"""H82 facts: knowledge the model cannot have (which desk handles a made-up product), written where the product's
name is read, without fine-tuning. Run from wisetrim-lab with PYTHONPATH=.:<this folder>:
    python facts.py ceiling <cap> <block> [<block> ...]   # one vector per desk, added at the name's last token
    python facts.py capture <block>                       # activations at the names (many contexts) and elsewhere
"""
import os
import random
import sys

import torch

from wisetrim_lab import capture as cap_mod
from wisetrim_lab import write

OUT, FMT, MODEL = "runs/facts", "{utterance}", "../wisetrim-decision-0.8b/model"
DESKS = sorted(["Lagos desk", "Oslo desk", "Lima desk", "Hanoi desk", "Perth desk", "Quito desk"])
FIT = [("A customer is asking about {}.", "Which desk handles this product?"),
       ("Ticket: problem with my {} order.", "Route this ticket to the right desk."),
       ("{}", "Which desk is responsible for this product?"),
       ("Hi, I bought a {} last week and need help.", "Pick the desk that owns this product.")]
HELD = [("Can someone help me with the {}? It stopped working.", "Where should this message go?"),
        ("Order 48213, item: {}, status: delayed.", "Select the desk in charge of the item."),
        ("My {} arrived damaged and I want a refund.", "Which desk should handle this?"),
        ("I've been waiting two weeks. The {} I ordered for my mother's birthday still hasn't shipped and nobody answers.",
         "Assign the responsible desk.")]
PREFIX = ["", "The ", "My ", "I think the ", "Yesterday my ", "We sell the ", "Is the ", "About the ", "Re: ", "Question on ",
          "She returned her ", "They love their ", "Product: ", "Anyone tried the ", "Our new ", "Please check my "]


def names(n=96, seed=7):
    """Made-up product names; the first half get a desk and are written, the second half are controls."""
    rng, out = random.Random(seed), []
    while len(out) < n:
        w = "".join(rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") + rng.choice(["", "", "l", "n", "r", "x"]) for _ in range(rng.choice([2, 3]))).capitalize()
        if w not in out and len(w) >= 5:
            out.append(w)
    return out


def desk(name, all_names):
    return DESKS[all_names.index(name) % len(DESKS)]  # arbitrary and balanced: nothing in the name tells the desk


def rows(model, some, templates, seed):
    """One row per name and template, options in a shuffled order, "at" = the name's last token counted from the end."""
    rng, every, out = random.Random(seed), names(), []
    for name in some:
        for state, instruction in templates:
            opts = DESKS[:]
            rng.shuffle(opts)
            r = {"id": f"{name}:{state}", "group_id": name, "task_id": "facts", "history": "", "utterance": state.format(name),
                 "instruction": instruction, "options": opts, "gold": desk(name, every)}
            ids = write._ids(model, r, FMT)
            r["at"] = next(t for t in range(1, len(ids) + 1) if name in model.tok.decode(ids[:t])) - 1 - len(ids)
            out.append(r)
    return out


def acc(model, rs):
    with torch.inference_mode():
        return sum(int(write._logits(model, r, FMT).argmax()) == r["options"].index(r["gold"]) for r in rs) / len(rs)


def load():
    model = cap_mod.Model(MODEL, None, layers=[12], dtype="bfloat16")
    for p in list(model.backbone.parameters()) + list(model.head.parameters()):
        p.requires_grad_(False)
    return model


def ceiling(cap, blocks):
    model, every = load(), names()
    fit, held = rows(model, every[:48], FIT, 0), rows(model, every[:48], HELD, 1)
    print(f"untouched: {acc(model, fit):.3f} on the fit wordings, {acc(model, held):.3f} on the held wordings (chance {1 / len(DESKS):.3f})", flush=True)
    os.makedirs(OUT, exist_ok=True)
    for b in blocks:
        layer = model.backbone.layers[b]
        D = write.vectors(model, fit, FMT, layer, DESKS, 8, cap, log=lambda s: None)
        print(f"block {b}, cap {cap}: {write.ceiling(model, fit, FMT, layer, DESKS, D):.3f} on the fit wordings, "
              f"{write.ceiling(model, held, FMT, layer, DESKS, D):.3f} on the held wordings with the desk's vector added at the name", flush=True)
        torch.save(D.cpu(), f"{OUT}/D_{b}_{cap}.pt")


if __name__ == "__main__":
    if sys.argv[1] == "ceiling":
        ceiling(float(sys.argv[2]), [int(b) for b in sys.argv[3:]])
