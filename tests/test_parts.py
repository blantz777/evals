# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from conftest import task_toml

from evals import answer, config, model, tasks
from evals.config import Role

# ── config ──────────────────────────────────────────────────────────────


def test_properties_resolve_references_and_skip_comments(tmp_path):
    p = tmp_path / "c.properties"
    p.write_text(
        "# comment\n! also\n\ncluster.router.url=http://r:8080\n"
        "cluster.ollama.ultra64.gateway-url=${cluster.router.url}/ollama/ultra64\n"
        "x=${missing:fallback}\ny=${nothing}\nloop=${loop}\nnot a pair\n"
    )
    props = config.read_properties(p)
    assert props["cluster.ollama.ultra64.gateway-url"] == "http://r:8080/ollama/ultra64"
    assert props["x"] == "fallback" and props["y"] == "" and "not a pair" not in props
    assert "${" not in props["loop"] or props["loop"].count("${") == 1


def test_roles_prefer_the_gateway_and_check_their_keys(tmp_path):
    roles_file = tmp_path / "roles.toml"
    roles_file.write_text(
        '[coder]\nnode = "ultra64"\nmodel = "code"\n'
        '[judge]\nnode = "ultra128"\nmodel = "brainiac"\nthink = true\nnum_predict = 4096\n'
    )
    props = {
        "cluster.ollama.ultra64.gateway-url": "http://r/ollama/ultra64/",
        "cluster.ollama.ultra128.url": "http://d:11434",
        "cluster.model.code": "qwen3.8:27b-mlx",
        "cluster.num-ctx.code": "32768",
        "cluster.model.brainiac": "gpt-oss:120b",
    }
    roles = config.roles(props, roles_file)
    assert roles["coder"] == Role(
        "coder", "qwen3.8:27b-mlx", 32768, "http://r/ollama/ultra64/api/chat", False, 12000
    )
    assert roles["judge"].url == "http://d:11434/api/chat" and roles["judge"].num_ctx == 0
    assert roles["judge"].think and roles["judge"].num_predict == 4096
    with pytest.raises(ValueError, match="no URL for node"):
        config.roles({"cluster.model.code": "m"}, roles_file)
    with pytest.raises(ValueError, match="no cluster.model.code"):
        config.roles({"cluster.ollama.ultra64.url": "u"}, roles_file)


def test_the_shipped_roles_file_reads(monkeypatch, tmp_path):
    props = {f"cluster.ollama.{n}.url": f"http://{n}" for n in ("ultra64", "m2max", "ultra128")}
    props |= {f"cluster.model.{m}": m for m in ("code", "critic", "plan", "brainiac")}
    assert set(config.roles(props)) == {"coder", "critic", "planner", "judge"}
    monkeypatch.setenv("CLUSTER_CONFIG", str(tmp_path / "x.properties"))
    assert config.properties_path() == tmp_path / "x.properties"
    monkeypatch.delenv("CLUSTER_CONFIG")
    assert config.properties_path() == config.DEFAULT_PROPERTIES


# ── tasks ───────────────────────────────────────────────────────────────


def test_tasks_parse_and_check():
    cache = {"base": "a" * 40, "fix": "b" * 40}
    task = tasks.parse(task_toml(cache, difficulty="easy"))
    assert task.files == ("calc.py",) and task.hidden_tests == ("test_calc.py",)
    assert task.model_role == "coder" and task.extra == {"difficulty": "easy"}
    assert tasks.parse(task_toml(cache, kind="plan", role="judge")).model_role == "judge"
    with pytest.raises(ValueError, match="missing grade"):
        tasks.parse(task_toml(cache, grade=""))
    with pytest.raises(ValueError, match="kind must be"):
        tasks.parse(task_toml(cache, kind="essay"))
    with pytest.raises(ValueError, match="needs fix and hidden_tests, or plant"):
        tasks.parse(task_toml(cache, fix=""))
    with pytest.raises(ValueError, match="each plant needs file and find"):
        tasks.parse(task_toml(cache) + '[[plant]]\nfile = "calc.py"\n')


def test_tasks_load_by_kind_and_refuse_duplicates(tmp_path):
    cache = {"base": "a" * 40, "fix": "b" * 40}
    (tmp_path / "fix").mkdir()
    (tmp_path / "plan").mkdir()
    (tmp_path / "fix" / "b.toml").write_text(task_toml(cache, id="b"))
    (tmp_path / "plan" / "a.toml").write_text(task_toml(cache, id="a", kind="plan"))
    assert [t.id for t in tasks.load(tmp_path)] == ["a", "b"]
    assert [t.id for t in tasks.load(tmp_path, ("fix",))] == ["b"]
    (tmp_path / "fix" / "c.toml").write_text(task_toml(cache, id="b"))
    with pytest.raises(ValueError, match="duplicate task ids: b"):
        tasks.load(tmp_path)


def test_the_shipped_tasks_folder_loads():
    assert all(t.kind in tasks.KINDS for t in tasks.load())


# ── answer ──────────────────────────────────────────────────────────────


def test_the_prompt_shows_each_file_and_the_answer_form():
    prompt = answer.coding_prompt("Fix it.", {"a.py": "x = 1\n", "b.py": ""}, notes="Python 3")
    assert "Task: Fix it." in prompt and "Notes about this repository: Python 3" in prompt
    assert "=== FILE: a.py ===\nx = 1\n=== END ===" in prompt
    assert "Change only what the task needs" in prompt
    assert "Notes about" not in answer.coding_prompt("Fix it.", {"a.py": ""})


def test_answers_become_files_cleaned():
    text = (
        "Here you go.\n=== FILE: `a.py` ===\n```python\nx = 2\n```\n=== END ===\n"
        "=== FILE: b.py ===\n</parameter>\ny = 3\n\n=== FILE: secret.py ===\nz\n=== END ===\n"
        "=== FILE: c.py ===\n\n=== END ===\n"
    )
    files = answer.files_from(text, ("a.py", "b.py", "c.py"))
    assert files == {"a.py": "x = 2\n", "b.py": "y = 3\n"}
    assert answer.files_from("```\nonly\n```", ("a.py",)) == {"a.py": "only\n"}
    assert answer.files_from("no markers", ("a.py", "b.py")) == {}
    assert answer.clean("<tag>\n</tag>\n") == ""


# ── model ───────────────────────────────────────────────────────────────


class _Ollama(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Ollama.seen.append((self.path, dict(self.headers), body))
        out = json.dumps(
            {
                "message": {"content": "<think>hmm</think>\n=== FILE: a.py ===\nx\n=== END ===\n"},
                "prompt_eval_count": 11,
                "eval_count": 7,
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def test_a_model_call_goes_through_the_gate_at_background_priority():
    server = HTTPServer(("127.0.0.1", 0), _Ollama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/ollama/ultra64/api/chat"
        role = Role("coder", "qwen", 32768, url, False, 12000)
        reply = model.chat(role, "fix it", model="candidate:7b", fixed=True)
        model.chat(role, "fix it")
    finally:
        server.shutdown()
    assert _Ollama.seen[-1][2]["options"] == {"num_ctx": 32768, "num_predict": 12000}
    _Ollama.seen.pop()
    path, headers, body = _Ollama.seen[-1]
    assert path == "/ollama/ultra64/api/chat" and headers["X-Cluster-Priority"] == "background"
    assert body["model"] == "candidate:7b" and body["think"] is False and body["stream"] is False
    assert body["options"] == {"num_ctx": 32768, "num_predict": 12000, "temperature": 0, "seed": 42}
    assert body["messages"] == [{"role": "user", "content": "fix it"}]
    assert reply.text.startswith("=== FILE: a.py") and "hmm" not in reply.text
    assert (reply.prompt_tokens, reply.output_tokens) == (11, 7) and reply.seconds >= 0


def test_paths_point_at_the_repo():
    assert tasks.TASKS_DIR == Path(answer.__file__).resolve().parent.parent / "tasks"
