"""wisetrim-lab <command> ...: a bench for weight edits on small decision models.

`wisetrim-lab` lists the commands, `wisetrim-lab help <command>` (or `<command> --help`) one command's flags, and
`wisetrim-lab help --json` the same as data, all read from the parser below: it is the only list of commands.
Also: python -m wisetrim_lab <command>. The guides are README.md, AGENTS.md and docs/.
"""
import argparse
import json
import os
import sys
import time
import tomllib

from . import ledger, pipeline

STAGES = ("prepare", "capture", "fit", "test")


def load_cfg(path):
    cfg = tomllib.load(open(path, "rb"))
    pipeline.check_config(cfg)
    out = pipeline.run_dir(cfg)
    os.makedirs(out, exist_ok=True)
    return cfg, out


def run(cfg, out, stage=None, relook=None):
    print("run dir", out)
    for st in STAGES[:STAGES.index(stage) + 1] if stage else STAGES:  # a stage runs the ones before it (done ones skip)
        if st == "test":
            print("[test]", flush=True)
            pipeline.test(cfg, out, relook)
            continue
        done, h = os.path.join(out, st + ".done"), pipeline.stage_hash(cfg, st, out) if st != "capture" else ""
        if st != "capture" and os.path.exists(done) and open(done).read().split()[0] == h and \
                (st != "fit" or os.path.exists(os.path.join(out, "fit.json")) and "gates" in json.load(open(os.path.join(out, "fit.json")))):
            print(f"[{st}] done, skipping")
        else:
            print(f"[{st}]", flush=True)
            {"prepare": pipeline.prepare, "capture": pipeline.capture, "fit": pipeline.fit}[st](cfg, out)
            open(done, "w").write(f"{h or '-'} {time.strftime('%Y-%m-%dT%H:%M:%S')}")
        if st == "prepare":
            pipeline.sets(cfg, out)


def parser():
    ap = argparse.ArgumentParser(prog="wisetrim-lab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="<command>")
    cmd = lambda name, help: sub.add_parser(name, help=help, description=help)  # one sentence: the list's line and the command's own --help
    hp = cmd("help", "the commands, or one command's flags; --json gives either as data")
    hp.add_argument("topic", nargs="?", help="a command name")
    hp.add_argument("--json", action="store_true", dest="as_json", help="every command and flag as JSON, read from the parser")
    r = cmd("run", "prepare -> capture -> fit -> test, resuming; --stage stops early (use --stage fit while tuning: test opens the sealed sets)")
    r.add_argument("config")
    r.add_argument("--stage", choices=STAGES)
    r.add_argument("--relook", help="reason for an exploratory look (a set already opened, or no pre-registration)")
    p = cmd("prereg", "bind config, code and fit before the sealed look")
    p.add_argument("config")
    p.add_argument("--note", default="")
    p.add_argument("--force", action="store_true", help="record pre-registration even when power < power_min")
    for name, h in (("diagnose", "where the errors come from, on dev only"), ("search", "screen a grid of edit settings on dev"),
                    ("locate", "rank MLP neurons by harm to the wanted answers, guarded by retention rows; feeds edits:patch"),
                    ("write", "write a labelling skill the model lacks into one MLP matrix, without fine-tuning; feeds edits:add_columns"),
                    ("graft", "the same skill as a few gated neurons pasted over unused ones: far less effect on other tasks; feeds edits:graft"),
                    ("explore", "write, graft and cascade variants side by side from one capture, each saved for one search grid; feeds edits:apply"),
                    ("audit", "every [audit] row asked closed book and with its fact in the prompt: known, a knowledge gap, or a missing skill"),
                    ("lookup", "many facts of one kind as one key per subject, built by hand and added as new neurons; feeds edits:apply"),
                    ("scout", "a map of every block from one gradient pass, before any block is paid for; feeds [explore] blocks"),
                    ("census", "how much each MLP neuron adds: which are idle enough to host a graft or be pruned; feeds edits:prune")):
        cmd(name, h).add_argument("config")
    q = cmd("predict", "answers for new unlabeled rows from the served method")
    q.add_argument("config")
    q.add_argument("rows", help="jsonl rows without labels (id, group_id, task_id, utterance, history, instruction, options)")
    q.add_argument("out")
    q.add_argument("--allow-sealed", action="store_true", help="allow rows overlapping this run's sealed conversations")
    sc = cmd("score", "model, layer, best control and served method on labelled outside rows (a stress set); exploratory")
    sc.add_argument("config")
    sc.add_argument("rows", help="jsonl rows with gold labels, from conversations outside this run's sealed sets")
    sc.add_argument("--by", default="category", help="row field to split the table by (default: category)")
    sc.add_argument("--allow-sealed", action="store_true", help="allow rows overlapping this run's sealed conversations")
    dc = cmd("discover", "auto depth-scan + multi-method Pareto discovery for your regression budget")
    dc.add_argument("config")
    dc.add_argument("--profile", choices=["strict", "balanced", "max-accuracy"], default="balanced",
                    help="default regression tolerance preset (default: balanced)")
    dc.add_argument("--max-ret-loss", type=float, default=None, help="max allowed retention right-to-wrong share (overrides profile)")
    dc.add_argument("--max-ret-drop", type=float, default=None, help="max allowed retention accuracy drop (overrides profile)")
    dc.add_argument("--max-far-drop", type=float, default=None, help="max allowed OOD/novel_dev accuracy drop (overrides profile)")
    dc.add_argument("--max-shuf-gap", type=float, default=None, help="max allowed dev minus option-shuffled dev gap")
    dc.add_argument("--methods", nargs="+", choices=["write", "graft_ce", "graft_distill", "cascade"], default=None,
                    help="subset of methods to compare (default: all four)")
    dc.add_argument("--blocks", nargs="+", type=int, default=None, help="override blocks to scan")
    pr = cmd("profile", "profile op bottlenecks and benchmark inference speedups (slot head, Metal fusion, prefix cache, micro-batching)")
    pr.add_argument("config")
    pr.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8, 16, 32], help="batch sizes to benchmark (default: 1 4 8 16 32)")
    pr.add_argument("--n-prompts", type=int, default=16, help="number of dev prompts to sample (default: 16)")
    pr.add_argument("--iters", type=int, default=8, help="timed iterations per config (default: 8)")
    pr.add_argument("--target-rps", type=float, default=None, help="target throughput in requests/sec for capacity advice")
    pr.add_argument("--max-p95-ms", type=float, default=None, help="latency SLA (p95 ms) for selecting the best serving batch size")
    g = cmd("registry", "lessons, pre-registrations and results in the ledger")
    gs = g.add_subparsers(dest="action", required=True)
    ga = gs.add_parser("add")
    ga.add_argument("kind", choices=["lesson"])
    ga.add_argument("--task", required=True)
    ga.add_argument("--rung", type=int, choices=range(6))
    ga.add_argument("--method")
    ga.add_argument("--outcome", choices=["helped", "no effect", "hurt", "unknown"], required=True)
    ga.add_argument("--text", required=True)
    ga.add_argument("--run")
    gs.add_parser("backfill", help="add conversations to old looks that carry only a file hash (scans runs/*/)")
    gl = gs.add_parser("list")
    gl.add_argument("--kind", choices=["lesson", "prereg", "result", "test_look"])
    gl.add_argument("--task")
    i = cmd("init", "rows and a config from a csv, tsv or jsonl of texts and labels")
    i.add_argument("source")
    i.add_argument("--task", required=True, help="a short id for the task; names the rows file and the config")
    for k, h in (("text", "column holding the message"), ("label", "column holding the label"),
                 ("group", "column naming the conversation or customer; rows sharing it never straddle a split"),
                 ("model", "hub id or local directory (default: the public OneJev 0.8B checkpoint)"), ("revision", "40-hex commit of a hub model")):
        i.add_argument("--" + k, help=h)
    i.add_argument("--instruction", default="Which option applies?", help="the question the model is asked")
    i.add_argument("--no-e5", action="store_true", help="skip the e5 baseline (saves a 470 MB download)")
    cmd("doctor", "what a run needs and what would stop it; exit code 1 on a problem").add_argument("config", nargs="?")
    return ap, sub


def catalog(sub):
    """Every command with its usage line and flags, read from the parser (`help --json`). A command with actions of its
    own (`registry add`) lists them under "actions", each with its flags."""
    def one(p):
        inner = next((x for x in p._actions if isinstance(x, argparse._SubParsersAction)), None)
        return {"help": p.description, "usage": " ".join(p.format_usage().split()[1:]),
                "flags": [{"flags": x.option_strings or [x.dest], "help": x.help, "default": x.default,
                           **({"choices": list(x.choices)} if x.choices else {})} for x in p._actions if x.dest != "help"],
                **({"actions": catalog(inner)} if inner else {})}
    return {n: one(p) for n, p in sub.choices.items()}


def main(argv=None):
    ap, sub = parser()
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        print(ap.format_help())
        return
    a = ap.parse_args(argv)
    if a.cmd == "help":
        if a.topic and a.topic not in sub.choices:
            raise SystemExit(f"no command {a.topic!r}; the commands are: {', '.join(sub.choices)}")
        if a.as_json:
            c = catalog(sub)
            print(json.dumps(c[a.topic] if a.topic else c, indent=2, default=str))
        else:
            print((sub.choices[a.topic] if a.topic else ap).format_help())
        return
    try:  # a mistyped path or a broken config is the user's to fix: one line, not a traceback
        if a.cmd in ("init", "doctor"):
            from . import start
            if a.cmd == "doctor":
                raise SystemExit(1 if start.doctor(a.config) else 0)
            start.init(a.source, a.task, a.text, a.label, a.group, a.instruction, a.model, a.revision, e5=not a.no_e5)
            return
        if a.cmd != "registry":
            cfg, out = load_cfg(a.config)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise SystemExit(f"{getattr(a, 'config', None) or getattr(a, 'source', '')}: {e}")

    if a.cmd == "registry":
        if a.action == "backfill":
            import glob
            print(f"backfilled {ledger.backfill(glob.glob('runs/*/*.jsonl'))} look(s) in {ledger.path()}")
        elif a.action == "add":
            e = ledger.rec(kind="lesson", task=a.task, rung=a.rung, method=a.method, outcome=a.outcome, text=a.text, run=a.run)
            print(f"lesson {e['id']} recorded")
        else:
            for e in ledger.records(a.kind):
                if (a.kind or e.get("kind") != "test_look") and a.task in (None, e.get("task")):
                    print(json.dumps({k: v for k, v in e.items() if k not in ("groups", "binding")}))
        return
    print("ledger", ledger.path())
    if a.cmd == "run":
        run(cfg, out, a.stage, a.relook)
    elif a.cmd == "prereg":
        pipeline.prereg(cfg, out, a.note, force=a.force)
    elif a.cmd == "predict":
        pipeline.predict(cfg, out, a.rows, a.out, allow_sealed=a.allow_sealed)
    elif a.cmd == "score":
        pipeline.score(cfg, out, a.rows, a.by, allow_sealed=a.allow_sealed)
    elif a.cmd == "locate":
        from . import locate
        locate.main(cfg, out)
    elif a.cmd == "write":
        from . import write
        write.main(cfg, out)
    elif a.cmd == "graft":
        from . import graft
        graft.main(cfg, out)
    elif a.cmd == "explore":
        from . import explore
        explore.main(cfg, out)
    elif a.cmd == "discover":
        from . import discover
        discover.main(cfg, out, profile=a.profile, ret_loss_max=a.max_ret_loss, ret_drop_max=a.max_ret_drop,
                      far_drop_max=a.max_far_drop, shuf_gap_max=a.max_shuf_gap, methods=a.methods, blocks=a.blocks)
    elif a.cmd == "profile":
        from . import infer
        infer.main(cfg, out, batches=tuple(a.batches), n_prompts=a.n_prompts, iters=a.iters,
                   target_rps=a.target_rps, max_p95_ms=a.max_p95_ms)
    elif a.cmd == "audit":
        from . import audit
        audit.main(cfg, out)
    elif a.cmd == "lookup":
        from . import lookup
        lookup.main(cfg, out)
    elif a.cmd == "scout":
        from . import scout
        scout.main(cfg, out)
    elif a.cmd == "census":
        from . import neurons
        neurons.main(cfg, out)
    elif a.cmd == "diagnose":
        from . import diagnose
        diagnose.main(cfg, out)
    else:
        from . import search
        search.main(cfg, out)


if __name__ == "__main__":
    main()
