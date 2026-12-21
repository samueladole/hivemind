from __future__ import annotations

import json

from hivemind.main import main


def test_cli_config_outputs_safe_dict(monkeypatch, capsys):
    class S:
        def safe_dict(self):
            return {"provider": "openai", "openai_api_key_configured": True}

    monkeypatch.setattr("hivemind.main.settings", S())
    code = main(["--config"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["provider"] == "openai"
    assert "openai_api_key" not in payload


def test_cli_show_profile(monkeypatch, capsys):
    monkeypatch.setattr("hivemind.main.get_profile_prompt", lambda name: f"PROMPT:{name}")
    code = main(["--show-profile", "developer"])
    assert code == 0
    assert capsys.readouterr().out.strip() == "PROMPT:developer"
