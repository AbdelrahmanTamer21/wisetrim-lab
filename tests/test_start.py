"""init and doctor: a newcomer's first two commands, without a model."""
import importlib
import os

import pytest

import wisetrim_lab
from wisetrim_lab import cli, data, start


def _csv(tmp_path, n=90):
    p = tmp_path / "tickets.csv"
    p.write_text("message,intent,customer\n" + "".join(f"please help with thing {i},{'abc'[i % 3]},c{i // 2}\n" for i in range(n)) + ",a,c0\n")
    return str(p)


def test_init_writes_rows_and_a_config_the_bench_accepts_and_never_overwrites(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)  # load_cfg makes the run folder under the working directory
    rp, cp = start.init(_csv(tmp_path), "tickets", group="customer", root=str(tmp_path))
    rows = data.load(rp)  # validates every row
    assert len(rows) == 90 and rows[0]["options"] == ["a", "b", "c"] and rows[0]["group_id"] == rows[1]["group_id"] != rows[2]["group_id"]
    cfg, _ = cli.load_cfg(cp)  # check_config passes
    assert cfg["task"]["id"] == "tickets" and cfg["data"]["rows"] == rp
    assert "1 dropped" in capsys.readouterr().out  # the row with an empty message
    with pytest.raises(SystemExit, match="exists"):
        start.init(_csv(tmp_path), "tickets", root=str(tmp_path))


def test_init_refuses_a_task_name_with_a_path_in_it_and_an_unpinned_hub_model(tmp_path):
    with pytest.raises(SystemExit, match="--task"):
        start.init(_csv(tmp_path), "../escape", root=str(tmp_path / "in"))
    assert not (tmp_path / "data").exists() and not (tmp_path / "in").exists()  # nothing written, inside or outside the root
    for rev in (None, "main"):  # a branch is not a pin either
        with pytest.raises(SystemExit, match="--revision"):
            start.init(_csv(tmp_path), "t", model="someone/some-model", revision=rev, root=str(tmp_path))


def test_init_names_the_columns_it_could_not_find(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("body,tag\nhello,a\nbye,b\n")
    with pytest.raises(SystemExit, match="body"):
        start.init(str(p), "t", root=str(tmp_path))
    rp, _ = start.init(str(p), "t", text="body", label="tag", root=str(tmp_path))
    assert len(data.load(rp)) == 2


def test_doctor_reports_a_missing_rows_file_and_an_edit_without_retention(tmp_path, monkeypatch):
    monkeypatch.setenv("WISETRIM_LEDGER", str(tmp_path / "ledger.jsonl"))
    _, cp = start.init(_csv(tmp_path), "tickets", root=str(tmp_path), e5=False)
    assert not [b for b in start.doctor(cp) if "rows" in b or "config" in b]
    cfg = open(cp).read()
    open(cp, "w").write(cfg.replace("tickets.jsonl", "gone.jsonl") + '\n[[candidate]]\nname = "x"\nedit = "wisetrim_lab.edits:scale_columns"\n')
    bad = start.doctor(cp)
    assert any("does not exist" in b for b in bad) and any("retention" in b for b in bad)


def test_the_package_caps_the_laptop_gpu_and_keeps_the_low_mark_below_a_users_high_mark(monkeypatch):
    monkeypatch.delenv("PYTORCH_MPS_LOW_WATERMARK_RATIO", raising=False)
    monkeypatch.setenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.2")
    importlib.reload(wisetrim_lab)
    assert float(os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]) < 0.2
