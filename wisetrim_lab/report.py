"""One Markdown report from the test-stage results."""
from .understand import FAR


def _ci(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def _d(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def _f(x):
    return "-" if x is None else f"{x:.4f}"


def _bands(S, methods):
    L = ["| wording vs train (max char cosine) | n | " + " | ".join(methods) + " |", "|---|---|" + "---|" * len(methods)]
    for b, v in S["bands"].items():
        L.append(f"| {b} | {v['n']} | " + " | ".join(f"{v[m]:.2f}" for m in methods) + " |")
    return L


def _examples(S):
    L = ["", f"Farthest examples (lowest max cosine to any training message; 'far' = below {FAR}):", "",
         "| message | nearest training message | cosine | gold | served |", "|---|---|---|---|---|"]
    for e in S.get("far_examples", []):
        L.append(f"| {e['utterance'][:60]} | {e['nearest_train'][:50]} | {e['cos']:.2f} | {e['gold']} | {e['served']} |")
    return L


def _set(name, S, title):
    m = list(S["acc"])
    L = [f"## {title}", "", f"{S['n']} rows from {S['groups']} groups; far rows (cosine below {FAR}): {S['n_far']}.", "",
         "| method | all rows | far rows | ECE |", "|---|---|---|---|"]
    for k in m:
        f_ = S["far"].get(k)
        L.append(f"| {k} | {_ci(S['acc'][k])} | {_ci(f_) if f_ else '-'} | {S['calibration'][k]['ece']:.3f} |")
    L += [""] + _bands(S, m) + _examples(S) + ["", "| class | n | " + " | ".join(m) + " |", "|---|---|" + "---|" * len(m)]
    for k, v in S["per_class"].items():
        L.append(f"| {k} | {v['n']} | " + " | ".join(f"{v[x]:.2f}" for x in m) + " |")
    return L + [""]


def markdown(cfg, R):
    F, srv = R["fit"], R["served"]
    L = [f"# WiseTrim Lab report: {cfg['task']['id']}", "",
         "Looks: " + ", ".join(f"{k} **{v}**" for k, v in R["status"].items()) + (f" (pre-registration `{R['prereg']}`)" if R.get("prereg") else
                                                                                   " (no pre-registration)") + ".",
         f"Model: `{cfg['model']['path']}` @ `{cfg['model'].get('revision', 'local')}`. Peak memory {R['peak_gb']:.2f} GB. "
         f"Ledger: `{R.get('ledger', '?')}`.",
         f"Served method: **{srv}**, chosen on dev among {len(F['qualified'])} of {len(F['served_pool'])} methods that passed every "
         f"leak gate ({F['rule']}). The bar: `{F['best_control']}`.", "",
         f"**Acceptance: {R['acceptance']['verdict']}**" + ("" if R["acceptance"]["verdict"] == "ACCEPT" else " (failed: " + ", ".join(
             k for k, v in R["acceptance"]["checks"].items() if not v) + ")") +
         (" REJECT means not shown to work: no endpoint FAILED, so it is not shown to be worse either."
          if R["acceptance"]["verdict"] != "ACCEPT" and R["verdict"] != "PASS" and not any(e["verdict"] == "FAIL" for e in R["endpoints"])
          else " The endpoints pass; it is rejected on the safety checks." if R["acceptance"]["verdict"] != "ACCEPT" else "") +
         ". Endpoints, isolation and, for a served weight change, "
         "sealed retention and contracts must all pass.", "",
         f"## Endpoints: **{R['verdict']}** (every endpoint must pass)", "",
         "| method | minus | rows | n | margin | delta [95% CI] | verdict |", "|---|---|---|---|---|---|---|"]
    for e in R["endpoints"]:
        L.append(f"| {e['method']}{' (' + e['resolved'] + ')' if e.get('resolved') not in (None, e['method']) else ''} | {e['vs']} | {e['rows']} | "
                 f"{e.get('n', '-')} | {e['margin']} | {_d(e['delta']) if 'delta' in e else '-'} | {e['verdict']} |")
    L.append("")
    L += _set("test", R["test"], "Test (company rows)")
    U = R.get("unseen", {})
    if U:
        L += ["Seen = an exact copy of a training message after normalising; unseen = everything else.", "",
              "| method | unseen | seen |", "|---|---|---|"]
        for k in R["test"]["acc"]:
            u, s = U.get("unseen", {}).get(k), U.get("seen", {}).get(k)
            L.append(f"| {k} | {_ci(u[1:]) + f' (n={u[0]})' if u else '-'} | {_ci(s[1:]) + f' (n={s[0]})' if s else '-'} |")
        L.append("")
    if "novel_seal" in R:
        L += _set("novel_seal", R["novel_seal"], "Never-seen wordings (novel_seal: rows written by other people)")
    ev = F["dev_eval"]
    L += ["## Dev choices and leak gates (no sealed row read)", "",
          f"alpha={F['alpha']} (1 = probe only), T={F['T']:.2f}, C={F['C']} by group-CV in train. Probe-only dev {F['probe_dev']:.3f}; "
          f"shuffled-label sham dev {F['sham_dev']:.3f}. Controls on dev: " + ", ".join(f"{k} {v:.3f}" for k, v in F["controls_dev"].items()) + ".", ""]
    if F.get("defer", {}).get("head"):
        L += [f"Defer head fitted on {F['defer']['rows']} dev + novel_dev rows ({F['defer']['helps']} where only the model was right); "
              "its dev and novel_dev numbers are out-of-fold.", ""]
    L += ["| method | dev acc | dev ECE | option-order flips | novel_dev far | gates |", "|---|---|---|---|---|---|"]
    for m, e in sorted(ev.items(), key=lambda x: -x[1].get("dev_acc", 0)):
        g = F["gates"].get(m)
        L.append(f"| {m} | {_f(e.get('dev_acc'))} | {_f(e.get('dev_ece'))} | {_f(e.get('flips'))} | {_f(e.get('novel_far'))} | "
                 + ("-" if g is None else "pass" if all(g.values()) else "fails " + ", ".join(k for k, v in g.items() if not v)) + " |")
    L.append("")
    if R.get("changes"):
        cm = sorted({m for d in R["changes"].values() for m in d})
        L += ["## Changes under input edits (share of predictions that change)", "", "| input edit | " + " | ".join(cm) + " | n |",
              "|---|" + "---|" * (len(cm) + 1)]
        for v, d in R["changes"].items():
            L.append(f"| {v.replace('test_', '')} | " + " | ".join(f"{d[m][0]:.3f}" if m in d else "-" for m in cm) + f" | {next(iter(d.values()))[1]} |")
        L += ["", "nohist/swap are stability checks only: no accuracy is claimed for edited inputs.", ""]
    if R.get("edits"):
        L += ["## Weight edits (candidates)", "", "| candidate | tensors changed | params changed | norm of dW / norm of W |", "|---|---|---|---|"]
        for k, e in R["edits"].items():
            L.append(f"| {k} | {e['tensors_changed']} of {e['tensors']} | {e['params_changed']:,} of {e['params']:,} | {e['rel_change']:.4f} |")
        L.append("")
    if F.get("router"):
        r = F["router"]
        L += ["## Input router (a cheap proxy for the task-id gate)", "",
              "Every gate here reads the row's task id. A deployed router does not: TF-IDF on utterance and history, trained "
              "on this task's train rows against the retention dev rows, false fires out of fold by conversation.", "",
              f"- false fires on other tasks: {_ci(r['false_fire'])} of {r['n_other']} rows; on the {r['n_near']} most "
              f"similar (near misses): {_ci(r['false_fire_near'])}",
              f"- misses on this task's dev rows (they get the untouched model): {_ci(r['miss'])}", ""]
    for half, rt in (("dev", F.get("retention_dev", {})), ("seal", R.get("retention", {}))):
        if rt.get("sets"):
            L += [f"## Retention, {half} half (other tasks: a weight change must not damage the untouched model)", "",
                  f"Non-inferiority margin {rt['margin']}: PASS needs the whole CI above -{rt['margin']}, so a small set is "
                  "INCONCLUSIVE unless it has enough conversations (raise `[retention] n`). INCONCLUSIVE passes the gate while "
                  f"the accuracy difference itself is at or above -{rt['margin']} and the ECE rise is within `[keep] "
                  "ece_rise_max`; `[keep] strict_retention = true` makes it fail. "
                  "KL = mean KL(model || candidate) over the options.", "",
                  "| set | n | model | candidate | accuracy | minus model | verdict | ECE rise | answers changed | right to wrong | wrong to right | KL |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for k, e in rt["sets"].items():
                if e.get("missing"):
                    L.append(f"| {k} | - | - | - | - | - | MISSING | - | - | - | - | - |")
                    continue
                for m in [m for m in e if m.startswith("cand:")] or [None]:
                    c = e.get(m)
                    L.append(f"| {k} ({', '.join(e['tasks'])}) | {e['n']} | {e['model'][0]:.3f} | " +
                             (f"{m} | {_ci(c['acc'])} | {_d(c['delta'])} | {c['verdict']} | {c['ece_rise']:+.3f} | {c['changed']:.3f} | "
                              f"{_f(c.get('r2w'))} | {_f(c.get('w2r'))} | {c['kl']:.4f} |" if c else "- | - | - | - | - | - | - | - | - |"))
            L.append("")
            op = [(k, m, e[m]["open"]) for k, e in rt["sets"].items() for m in e if m.startswith("cand:") and "open" in e[m]]
            if op:
                L += ["Gated hooks with the gate forced open (here the gate reads the task id, an oracle; a real router "
                      "false-fires). Damage scales with the false-fire rate, so the router must stay below the last column.", "",
                      "| set | candidate | minus model, gate open | verdict | right to wrong | router false-fire rate max |", "|---|---|---|---|---|---|"]
                L += [f"| {k} | {m} | {_d(o['delta'])} | {o['verdict']} | {o['r2w']:.3f} | {o['router_ffr_max']:.3f} |" for k, m, o in op]
                L.append("")
    if any(R.get("contracts", {}).values()):
        L += ["## Generation contracts, seal half (candidate against the untouched model)", "",
              "| candidate | contract | kind | n | model | candidate | minus model | verdict |", "|---|---|---|---|---|---|---|---|"]
        for cn, cs in R["contracts"].items():
            for k, r in cs.items():
                if r["verdict"] == "MISSING":
                    L.append(f"| {cn} | {k} | {r['kind']} | - | - | - | - | MISSING |")
                    continue
                L.append(f"| {cn} | {k} | {r['kind']} | {r['n']} | {r['base']:.3f} | {r['cand']:.3f} | {_d(r['delta'])} | {r['verdict']} |")
        L.append("")
    g = R["gate"]
    L += ["## Isolation (code layer)", "",
          f"- same labels, other task id: passes through unchanged: {g['same_labels_other_task_passthrough']}",
          f"- right task, unknown label: refused: {g['unknown_label_refused']}",
          f"- other tasks' rows: {g['false_activations']} activations of {g['other_task_rows']} (a code-path check: the gate reads "
          "the task id, so this cannot fail; the input router section estimates false fires without it)",
          f"- **{'PASS' if g['pass'] else 'FAIL'}**", ""]
    return "\n".join(L)
