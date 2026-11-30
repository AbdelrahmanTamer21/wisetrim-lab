"""Tests for Apple Silicon Metal GDN autograd safety, tail-cached write.vectors, and auto-minibatch graft.fit."""
import pytest
import torch

from wisetrim_lab import graft, mps_gdn, write


class _TinyBlock(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = torch.nn.Linear(d, d, bias=False)

    def forward(self, x, *args, **kwargs):
        return x + 0.1 * torch.tanh(self.lin(x))


class _TinyModel:
    """Two-block model exposing the minimal interface write.vectors and Tail expect."""

    def __init__(self, d=8, vocab=16):
        torch.manual_seed(0)
        self.device = torch.device("cpu")
        self.slot_ids = [0, 1, 2]
        self.rows = []
        self.embed = torch.nn.Embedding(vocab, d)
        self.backbone = torch.nn.Module()
        self.backbone.layers = torch.nn.ModuleList([_TinyBlock(d), _TinyBlock(d), _TinyBlock(d)])
        self.backbone.norm = torch.nn.LayerNorm(d)

        blocks = self.backbone.layers

        def bb_forward(input_ids, use_cache=False):
            h = self.embed(input_ids)
            for lyr in blocks:
                h = lyr(h)
            h = self.backbone.norm(h)
            return type("Out", (), {"last_hidden_state": h})()

        self.backbone.forward = bb_forward
        self.head = torch.nn.Linear(d, vocab, bias=False)
        for p in list(self.embed.parameters()) + list(self.backbone.parameters()) + list(self.head.parameters()):
            p.requires_grad_(False)

    def ids(self, state, instruction, options, descriptions=None):
        return [1 + (ord(c) % 12) for c in state[:6]] or [1, 2, 3]


def test_tail_cached_vectors_matches_full_hook_path():
    m = _TinyModel()
    labels = ["a", "b", "c"]
    rows = [
        {"id": f"r{i}", "utterance": f"msg{i}x", "history": "", "instruction": "?",
         "options": labels, "gold": labels[i % 3]}
        for i in range(12)
    ]
    # 1. Tail-cached fast path (block 0 has 2 layers after it)
    D_tail = write.vectors(m, rows, "{utterance}", m.backbone.layers[0], labels, passes=12, cap=0.8, batch=4, log=lambda _: None)
    # 2. Full-hook path (wrap layer so `m is layer` fails index lookup -> forces fallback)
    orig_layers = m.backbone.layers
    m.backbone.layers = torch.nn.ModuleList(list(orig_layers))
    layer0 = orig_layers[0]
    m.backbone.layers = None
    try:
        D_full = write.vectors(m, rows, "{utterance}", layer0, labels, passes=12, cap=0.8, batch=4, log=lambda _: None)
    finally:
        m.backbone.layers = orig_layers
    assert D_tail.shape == (3, 8) and torch.isfinite(D_tail).all()
    assert torch.allclose(D_tail, D_full, atol=1e-5), f"max diff {(D_tail - D_full).abs().max()}"
    assert write.ceiling(m, rows, "{utterance}", layer0, labels, D_tail) >= 0.75


def test_graft_fit_auto_minibatch_and_full_batch():
    torch.manual_seed(0)
    X = torch.randn(32, 16)
    V = torch.randn(32, 16)
    # >8192 Xneg triggers auto-minibatch (4096) cleanly without error
    Xneg = torch.randn(9000, 16)
    G, U, Dn = graft.fit(X, V, Xneg, n=8, lam=2.0, steps=15, device="cpu", log=lambda _: None)
    assert G.shape == (8, 16) and U.shape == (8, 16) and Dn.shape == (16, 8)
    assert torch.isfinite(G).all() and torch.isfinite(Dn).all()
    # batch=0 forces full batch
    G0, U0, Dn0 = graft.fit(X, V, Xneg[:64], n=4, lam=2.0, steps=10, device="cpu", batch=0, log=lambda _: None)
    assert G0.shape == (4, 16) and torch.isfinite(Dn0).all()


def test_mps_gdn_autograd_fallback_preserves_gradients():
    if not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")):
        pytest.skip("MPS Metal shader not available")
    mps_gdn.install(norm=True)
    from transformers.models.qwen3_next.modeling_qwen3_next import torch_chunk_gated_delta_rule
    q = torch.randn(1, 8, 2, 128, device="mps", dtype=torch.float32, requires_grad=True)
    k = torch.randn(1, 8, 2, 128, device="mps", dtype=torch.float32, requires_grad=True)
    v = torch.randn(1, 8, 2, 128, device="mps", dtype=torch.float32, requires_grad=True)
    g = -torch.rand(1, 8, 2, device="mps") * 0.5
    beta = torch.rand(1, 8, 2, device="mps")
    # Inference mode -> Metal kernel
    with torch.inference_mode():
        o_inf, _ = torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    # Grad mode -> differentiable fallback with matching output and real gradients
    o_grad, _ = torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    o_grad.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert (o_inf.float() - o_grad.detach().float()).abs().max().item() < 1e-4


def test_right_padded_many_and_slot_logits_match_single_on_tiny_qwen3_5():
    import transformers
    from wisetrim_lab import capture

    cfg = transformers.Qwen3_5TextConfig(
        vocab_size=320, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=2, layer_types=["linear_attention", "full_attention"], tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    full = transformers.Qwen3_5ForCausalLM(cfg).eval()
    m = capture.Model.__new__(capture.Model)
    m.device = torch.device("cpu")
    m.backbone, m.head = full.model, full.lm_head
    m.tok = type("Tok", (), {"pad_token_id": 0})()
    m.slot_ids = list(range(1, 27))
    m._w_slot, m._w_slot_ptr = None, None
    m._no_mask = {"full_attention": None, "linear_attention": None}
    m.layers = [0, 1]
    m._cap, m._ends = {}, None
    for li in m.layers:
        m.backbone.layers[li].register_forward_hook(
            lambda mod, i, o, li=li: m._record_cap(li, o[0] if isinstance(o, tuple) else o))
    m.backbone.norm.register_forward_pre_hook(lambda mod, i: m._record_cap("xf", i[0]))

    g = torch.Generator().manual_seed(7)
    seqs = [torch.randint(1, 320, (n,), generator=g).tolist() for n in (5, 37, 12, 61, 19)]
    nopts = [3, 5, 2, 4, 6]
    batched = m.many(seqs, nopts)
    singles = [m.one(s, k) for s, k in zip(seqs, nopts)]
    for (hb, lb), (hs, ls) in zip(batched, singles):
        assert (lb - ls).abs().max().item() < 1e-4
        assert (hb.float() - hs.float()).abs().max().item() < 1e-3
    # Regression: slot_logits initialized under inference_mode must still work under autograd (graft.polish).
    h_grad = torch.randn(1, 64, requires_grad=True)
    m.slot_logits(h_grad, 4).sum().backward()
    assert h_grad.grad is not None and torch.isfinite(h_grad.grad).all()


def test_graft_fit_subspace_ce_gate_reg_and_early_stop():
    from tests.test_graft import data as toy_data
    X, lab, Xneg = toy_data(0)
    Xh, labh, Xnh = toy_data(1)
    D = 2 * torch.eye(12)[9:12]
    # Subspace-locked CE + wd + gate_reg + bias_init + early stopping
    G, U, Dn = graft.fit(
        X, D[lab], Xneg, n=8, lam=10.0, steps=600, device="cpu", log=lambda _: None,
        wd=1e-2, gate_reg=0.1, bias_init=1.0, subspace=D, loss="ce", labels_y=lab,
        val=(Xh, D[labh], labh, D),
    )
    out_h = graft.net(Xh, G, U, Dn)
    out_n = graft.net(Xnh, G, U, Dn)
    # Must classify held rows accurately AND stay silent on Xnh AND stay strictly inside span(D) (first 9 dims == 0!)
    assert ((out_h @ D.T).argmax(-1) == labh).float().mean() > 0.95
    assert float(out_n.norm(dim=-1).mean() / D.norm(dim=-1).mean()) < 0.08
    assert out_h[:, :9].abs().max().item() < 1e-5
    assert out_n[:, :9].abs().max().item() < 1e-5


def test_graft_hard_neg_and_polish_preserve_subspace_and_improve_logits():
    from tests.test_graft import Mlp, data as toy_data
    X, lab, Xneg = toy_data(0)
    Xh, labh, Xnh = toy_data(1)
    D = 2 * torch.eye(12)[9:12]
    # Hard-negative mining runs cleanly on >256 negatives and keeps silence tight.
    G, U, Dn = graft.fit(
        X, D[lab], Xneg, n=8, lam=10.0, steps=400, device="cpu", log=lambda _: None,
        wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D, hard_neg=0.5, batch=64,
    )
    assert float(graft.net(Xnh, G, U, Dn).norm(dim=-1).mean() / D.norm(dim=-1).mean()) < 0.1

    # End-to-end polish on a tiny 3-block model with SwiGLU MLPs.
    m = _TinyModel(d=12, vocab=16)
    for lyr in m.backbone.layers:
        lyr.mlp = Mlp(12, 24)
        for p in lyr.mlp.parameters():
            p.requires_grad_(False)
        orig_fwd = lyr.forward
        lyr.forward = lambda x, _o=orig_fwd, _m=lyr.mlp: _o(x) + 0.1 * _m(x)
    labels = ["a", "b", "c"]
    rows = [
        {"id": f"r{i}", "utterance": f"msg{i}x", "history": "", "instruction": "?",
         "options": labels, "gold": labels[i % 3]}
        for i in range(18)
    ]
    Gp, Up, Dnp = graft.polish(
        m, rows, "{utterance}", block=1, labels=labels, G=G, U=U, Dn=Dn, Xneg=Xneg,
        lam=5.0, epochs=2, batch=6, lr=5e-3, subspace=D, max_rows=18, log=lambda _: None,
    )
    assert Gp.shape == G.shape and Up.shape == U.shape and Dnp.shape == Dn.shape
    assert torch.isfinite(Gp).all() and torch.isfinite(Dnp).all()
    # Subspace lock strictly preserved after end-to-end tail polishing!
    assert graft.net(Xh, Gp, Up, Dnp)[:, :9].abs().max().item() < 1e-5


def test_multiblock_cascade_edits_and_pareto_search(tmp_path):
    import numpy as np
    from tests.test_graft import Mlp
    from wisetrim_lab import edits, search

    # 1. Multi-block edits.graft / edits.ungraft / edits.apply bit-for-bit reversibility + scale_dose=False.
    m = _TinyModel(d=12, vocab=16)
    for lyr in m.backbone.layers:
        lyr.mlp = Mlp(12, 24)
        for p in lyr.mlp.parameters():
            p.requires_grad_(False)
        orig_fwd = lyr.forward
        lyr.forward = lambda x, _o=orig_fwd, _m=lyr.mlp: _o(x) + 0.1 * _m(x)

    idx0 = torch.tensor([0, 1, 2, 3])
    idx1 = torch.tensor([4, 5, 6, 7, 8, 9])
    mlp0, mlp1 = m.backbone.layers[0].mlp, m.backbone.layers[1].mlp
    old0 = [mlp0.gate_proj.weight[idx0].clone(), mlp0.up_proj.weight[idx0].clone(), mlp0.down_proj.weight[:, idx0].clone()]
    old1 = [mlp1.gate_proj.weight[idx1].clone(), mlp1.up_proj.weight[idx1].clone(), mlp1.down_proj.weight[:, idx1].clone()]
    g0 = (torch.randn(4, 12), torch.randn(4, 12), torch.randn(12, 4))
    g1 = (torch.randn(6, 12), torch.randn(6, 12), torch.randn(12, 6))
    p = str(tmp_path / "cascade.pt")
    torch.save({
        "kind": "cascade",
        "blocks": [
            {"block": 0, "neurons": idx0, "gate": g0[0], "up": g0[1], "down": g0[2],
             "was": edits.rows_sha(mlp0, idx0), "old": old0, "scale_dose": False},
            {"block": 1, "neurons": idx1, "gate": g1[0], "up": g1[1], "down": g1[2],
             "was": edits.rows_sha(mlp1, idx1), "old": old1, "scale_dose": True},
        ],
    }, p)
    edits.apply(m, p, dose=1.5)
    assert torch.allclose(mlp0.down_proj.weight[:, idx0], g0[2], atol=1e-5)        # scale_dose=False kept exact!
    assert torch.allclose(mlp1.down_proj.weight[:, idx1], 1.5 * g1[2], atol=1e-5)  # scale_dose=True scaled!
    edits.ungraft(m, p)
    assert torch.equal(mlp0.down_proj.weight[:, idx0], old0[2])
    assert torch.equal(mlp1.down_proj.weight[:, idx1], old1[2])

    # 2. User-configurable regression budgets + Pareto frontier discovery in search.py.
    res = [
        {"args": {"m": "safe"},   "hits": np.array([1]*87 + [0]*13, float), "kl": 0.01, "ret_r2w": 0.000, "ret_delta":  0.000, "far_acc": 0.90, "far_delta":  0.000, "ece": 0.04},
        {"args": {"m": "bal"},    "hits": np.array([1]*90 + [0]*10, float), "kl": 0.02, "ret_r2w": 0.008, "ret_delta": -0.005, "far_acc": 0.89, "far_delta": -0.010, "ece": 0.05},
        {"args": {"m": "agg"},    "hits": np.array([1]*92 + [0]*8,  float), "kl": 0.05, "ret_r2w": 0.020, "ret_delta": -0.015, "far_acc": 0.85, "far_delta": -0.050, "ece": 0.06},
        {"args": {"m": "dom"},    "hits": np.array([1]*86 + [0]*14, float), "kl": 0.04, "ret_r2w": 0.020, "ret_delta": -0.020, "far_acc": 0.84, "far_delta": -0.060, "ece": 0.12},
    ]
    front = search.pareto_frontier(res)
    assert [pt["args"]["m"] for pt in front] == ["safe", "bal", "agg"]  # "dom" is strictly dominated and excluded!

    # Strict zero-regression budget picks "safe"; 1% budget picks "bal"; 5% budget picks "agg".
    scored = [{**e, "acc_A": float(e["hits"].mean())} for e in res]
    assert search.shortlist(scored, keep=1, ret_loss_max=0.0, far_drop_max=0.0)[0]["args"]["m"] == "safe"
    assert search.shortlist(scored, keep=1, ret_loss_max=0.01, far_drop_max=0.015)[0]["args"]["m"] == "bal"
    assert search.shortlist(scored, keep=1, ret_loss_max=0.03, far_drop_max=0.06)[0]["args"]["m"] == "agg"

    # 3. End-to-end graft.cascade() runs cleanly on synthetic 3-block model and pastes/ungrafts reversibly.
    torch.manual_seed(0)
    labels = ["a", "b", "c"]
    X = torch.randn(45, 12)
    y = torch.tensor([i % 3 for i in range(45)])
    X[y == 0, 0] += 3.0; X[y == 1, 1] += 3.0; X[y == 2, 2] += 3.0
    X[:, 3] += 4.0  # task-gate direction
    Xneg = torch.randn(60, 12); Xneg[:, 3] -= 4.0
    D_next = torch.eye(12)[:3] * 2.0
    rows = [{"id": f"r{i}", "utterance": f"u{i}", "history": "", "instruction": "?", "options": labels, "gold": labels[i % 3]} for i in range(12)]
    obj = graft.cascade(m, "{utterance}", labels, X, y, Xneg, X[:12], D_next, block=0,
                        seen_next=torch.randn(40, 12), probe_rows=rows, steps=60, n_dec=8, log=lambda _: None)
    assert obj["kind"] == "cascade" and len(obj["blocks"]) == 2
    edits.graft(m, obj, dose=1.0)
    edits.ungraft(m, obj)


def test_discover_scan_shuffle_profiles_and_distill_graft():
    import numpy as np
    from tests.test_graft import Mlp, data as toy_data
    from wisetrim_lab import discover

    # 1. Depth-proportional block selection generalizes across any depth (6..64 layers).
    assert discover.candidate_blocks(24) == [6, 12, 16, 18]
    assert discover.candidate_blocks(32) == [8, 16, 21, 24]
    assert all(b <= 10 for b in discover.candidate_blocks(12))

    # 2. Option-letter shuffle stress generator permutes options deterministically without losing gold.
    rows = [{"id": f"r{i}", "group_id": f"g{i}", "utterance": f"u{i}", "history": "", "instruction": "?",
             "options": ["a", "b", "c"], "gold": ["a", "b", "c"][i % 3]} for i in range(15)]
    shuf = discover.shuffle_rows(rows, seed=0, limit=10)
    assert len(shuf) == 10
    assert any(s["options"] != r["options"] for s, r in zip(shuf, rows))
    assert all(s["gold"] in s["options"] for s in shuf)

    # 3. scan_blocks + has_swiglu_mlp on synthetic 3-block model.
    m = _TinyModel(d=12, vocab=16)
    for lyr in m.backbone.layers:
        lyr.mlp = Mlp(12, 24)
        for p in lyr.mlp.parameters():
            p.requires_grad_(False)
        orig_fwd = lyr.forward
        lyr.forward = lambda x, _o=orig_fwd, _m=lyr.mlp: _o(x) + 0.1 * _m(x)
    assert discover.has_swiglu_mlp(m.backbone.layers[0])
    sc = discover.scan_blocks(m, rows, rows[:6], "{utterance}", ["a", "b", "c"], blocks=[0, 1], log=lambda _: None)
    assert len(sc) == 2 and all("probe_acc" in x and x["swiglu"] for x in sc)

    # 4. Multi-profile recommendations honor strict/balanced/max-accuracy AND reject letter-memorizing shuf_gap!
    def _hits(n_ok):
        h = np.ones(100, float)
        if n_ok < 100:
            h[np.round(np.linspace(1, 98, 100 - n_ok)).astype(int)] = 0.0
        return h

    base_hits = _hits(50)
    groups = [f"g{i // 2}" for i in range(100)]
    splits = [(np.arange(0, 40), np.arange(40, 100)), (np.arange(60, 100), np.arange(0, 60))]
    cands = [
        {"name": "strict_ok",  "method": "cascade_strict",   "args": {"p": 1}, "hits": _hits(86),
         "kl": 0.01, "ret_r2w": 0.000, "ret_delta": 0.000, "far_acc": 0.90, "far_delta": -0.005, "shuf_acc": 0.85, "shuf_gap": 0.01, "ece": 0.04},
        {"name": "bal_ok",     "method": "cascade_balanced", "args": {"p": 2}, "hits": _hits(90),
         "kl": 0.02, "ret_r2w": 0.008, "ret_delta": -0.005, "far_acc": 0.88, "far_delta": -0.020, "shuf_acc": 0.89, "shuf_gap": 0.01, "ece": 0.05},
        {"name": "peak_ok",    "method": "cascade_peak",     "args": {"p": 3}, "hits": _hits(92),
         "kl": 0.03, "ret_r2w": 0.020, "ret_delta": -0.015, "far_acc": 0.85, "far_delta": -0.050, "shuf_acc": 0.91, "shuf_gap": 0.01, "ece": 0.06},
        {"name": "memorizer",  "method": "bad",              "args": {"p": 4}, "hits": _hits(98),
         "kl": 0.00, "ret_r2w": 0.000, "ret_delta": 0.000, "far_acc": 0.90, "far_delta": 0.000, "shuf_acc": 0.40, "shuf_gap": 0.58, "ece": 0.02},
    ]
    recs = discover.recommend_profiles(cands, base_hits, splits, groups)
    assert recs["strict"]["name"] == "strict_ok"
    assert recs["balanced"]["name"] == "bal_ok"
    assert recs["max-accuracy"]["name"] == "peak_ok"  # memorizer rejected on shuf_gap!
    # one more right answer than the untouched model is not a gain the search would pick, so no profile names it
    barely = [{**cands[0], "name": "barely", "hits": np.maximum(base_hits, np.eye(100)[1])}]
    assert barely[0]["hits"].mean() > base_hits.mean()
    assert all(v is None for v in discover.recommend_profiles(barely, base_hits, splits, groups).values())

    # 5. Probe-distilled single-block graft.fit(..., distill=True) preserves subspace and classifies cleanly.
    X, lab, Xneg = toy_data(0)
    Xh, labh, Xnh = toy_data(1)
    D = 2 * torch.eye(12)[9:12]
    G, U, Dn = graft.fit(X, D[lab], Xneg, n=8, lam=10.0, steps=400, device="cpu", log=lambda _: None,
                         wd=1e-2, gate_reg=0.05, bias_init=1.0, subspace=D, loss="ce", labels_y=lab, distill=True)
    out_h = graft.net(Xh, G, U, Dn)
    assert ((out_h @ D.T).argmax(-1) == labh).float().mean() > 0.95
    assert out_h[:, :9].abs().max().item() < 1e-5


def test_cli_help_and_inference_profiler(capsys, tmp_path):
    """CLI `help` (overview, one command, --json: all read from the parser) and `infer` profiler + optimization benchmark."""
    import json
    from wisetrim_lab import cli, infer

    # 1. Bare invocation and structured help topics + JSON output for AI models.
    cli.main([])
    out0 = capsys.readouterr().out
    assert "discover" in out0 and "profile" in out0 and "help --json" in out0

    # the catalog is the parser: every command it lists parses, and a flag the parser has is in it
    cli.main(["help", "--json"])
    schema = json.loads(capsys.readouterr().out)
    assert ["--max-far-drop"] in [f["flags"] for f in schema["discover"]["flags"]]
    assert ["--outcome"] in [f["flags"] for f in schema["registry"]["actions"]["add"]["flags"]]  # a nested command's flags too
    cli.main(["help", "discover"])
    assert "--max-far-drop" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no command 'bogus'"):
        cli.main(["help", "bogus"])

    # 2. Inference profiler & optimization matrix on synthetic model.
    m = _TinyModel(d=16, vocab=32)
    m.dtype = "float32"
    m.slot_logits = lambda h, k=None: m.head(h).float()[..., m.slot_ids[:k] if k else m.slot_ids]
    rows = [{"id": f"r{i}", "group_id": f"g{i}", "utterance": f"hello world message {i}",
             "history": "", "instruction": "pick?", "options": ["a", "b", "c"], "gold": "a"} for i in range(6)]
    arch = infer.inspect_architecture(m)
    assert arch["n_layers"] == 3 and arch["vocab_size"] == 32

    seqs = [infer._encode_row(m, r) for r in rows]
    op_prof = infer.profile_ops(m, seqs, reps=2)
    assert op_prof["synced_forward_ms"] > 0 and "linear_gemm" in op_prof["categories"]

    bench = infer.bench_optimizations(m, rows, batches=(1, 2, 4), iters=3, log=lambda _: None)
    names = [r["name"] for r in bench["runs"]]
    assert "stock_full_head" in names and "slot_head" in names and "batch(bs=4)" in names
    assert all(r["agree"] == 1.0 and r["max_logit_diff"] < 1e-4 for r in bench["runs"])

    advice = infer.recommend_inference(arch, op_prof, bench, target_rps=1e9, max_p95_ms=50.0)
    assert advice["best_overall"] is not None and len(advice["recommendations"]) >= 1





def test_slot_logits_follow_a_head_written_in_place():
    """Regression: the option-letter projection was cached by storage address, so an edit that writes the head in place
    (a tied head is the embedding matrix that ablate_direction and merges write) was scored through the old head."""
    import types
    from wisetrim_lab import capture
    m = types.SimpleNamespace(head=torch.nn.Linear(8, 40, bias=False), slot_ids=list(range(5)), _w_slot=None, _w_slot_ptr=None)
    h = torch.randn(3, 8)
    capture.Model.slot_logits(m, h)
    with torch.no_grad():
        m.head.weight.mul_(2.0)
    assert torch.allclose(capture.Model.slot_logits(m, h), h @ m.head.weight[m.slot_ids].T.detach(), atol=1e-6)
    with torch.inference_mode():  # a weight made here keeps no version: the cache must rebuild, not raise
        m.head.weight = torch.nn.Parameter(torch.ones(40, 8))
    assert torch.allclose(capture.Model.slot_logits(m, h), h.sum(-1, keepdim=True).expand(3, 5), atol=1e-5)


def test_the_metal_norm_follows_a_weight_written_after_its_first_use():
    """Regression: the fused RMSNorm kept `1 + weight` from its first call, so a merge that writes norm weights was scored
    with the old ones for as long as the model stayed loaded."""
    import types
    mod = types.SimpleNamespace(weight=torch.nn.Parameter(torch.zeros(2)), eps=1e-6)
    with torch.no_grad():
        assert mps_gdn._rms_params(mod, torch.device("cpu"))[0].tolist() == [1.0, 1.0]
        mod.weight.add_(1.0)
        assert mps_gdn._rms_params(mod, torch.device("cpu"))[0].tolist() == [2.0, 2.0]


def test_a_fused_mlp_uses_weights_written_after_fusing():
    """Regression: fuse_model kept a stacked copy of gate and up, so a graft or write made afterwards changed the model's
    weights but not what the fused forward computed."""
    if not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")):
        pytest.skip("needs Apple Silicon MPS")
    torch.manual_seed(0)
    mlp = torch.nn.Module()
    mlp.gate_proj, mlp.up_proj, mlp.down_proj = (torch.nn.Linear(16, 32, bias=False), torch.nn.Linear(16, 32, bias=False),
                                                 torch.nn.Linear(32, 16, bias=False))
    mlp.forward = lambda x: mlp.down_proj(torch.nn.functional.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
    layer = torch.nn.Module()
    layer.mlp = mlp
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([layer]).to("mps", torch.bfloat16)
    assert mps_gdn.fuse_model(model)[1] == 1
    x = torch.randn(4, 16, device="mps", dtype=torch.bfloat16)
    with torch.no_grad():
        before = mlp.forward(x).float().cpu()
        mlp.gate_proj.weight.mul_(-1.0)  # an edit made after fusing
        after = mlp.forward(x).float().cpu()
        mps_gdn.unfuse_model(model)
        plain = mlp.forward(x).float().cpu()
    assert (after - plain).abs().max() < 0.05 < (before - plain).abs().max()
