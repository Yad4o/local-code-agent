import json

import pytest

import agent

PLAN = {"title": "Adder", "test_command": "python -m pytest -q", "steps": [{
    "title": "add two numbers", "description": "return a + b", "commit": "feat: add",
    "tests": ["tests/test_core.py"], "files": ["calc/__init__.py", "calc/core.py"],
    "function": "calc.core:add", "signature": "add(a, b)",
    "examples": [{"args": [1, 2], "expect": 3}]}]}


class Fake:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, **kw):
        self.seen.append(messages)
        return agent._reply(self.replies.pop(0), False)


def test_no_key_means_no_cloud(monkeypatch, tmp_path):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert agent.make_cloud(agent.Config()) is None


def test_cloud_client_sends_key_over_https(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    cloud = agent.make_cloud(agent.Config())
    assert cloud.api_key == "nvapi-test"
    assert cloud.base.startswith("https://")
    with pytest.raises(agent.LLMError):
        agent.make_cloud(agent.Config(cloud_url="http://example.com"))


def test_plan_is_retried_until_valid():
    llm = Fake("not json", "```json\n" + json.dumps(PLAN) + "\n```")
    text = agent.generate_plan(llm, "an adder", guide="guide")
    assert agent.parse_plan(text).title == "Adder"
    assert len(llm.seen) == 2


def test_cloud_takes_over_when_local_model_fails(tmp_path):
    cfg = agent.Config(max_attempts=1, rescue=False, step_cooldown_s=0, use_ruff=False,
                       min_free_mem_mb=0, min_free_disk_mb=0, min_battery_pct=0, max_temp_c=999)
    local = Fake("FILE: calc/core.py\n```python\n    return 0\n```")
    cloud = Fake("FILE: calc/core.py\n```python\n    return a + b\n```")
    report = agent.Runner(cfg, agent.parse_plan(json.dumps(PLAN)), agent.Workspace(tmp_path, 100_000),
                          local, cloud=cloud).run()
    assert [(r.status, r.via) for r in report.results] == [("done", "cloud model")]


def test_secrets_are_never_sent_to_cloud():
    cloud = agent.CloudClient(agent.Config(backend="openai", base_url="https://x.test",
                                           allow_remote_llm=True), api_key="nvapi-test")
    with pytest.raises(agent.LLMError, match="secret"):
        cloud.chat([{"role": "user", "content": "token ghp_" + "a" * 36}])
