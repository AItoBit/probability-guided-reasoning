import json

import pytest

from pgr.cli import main


def test_demo_cli(capsys):
    main(["demo"])
    record = json.loads(capsys.readouterr().out)
    assert record["answer"] == "B" and record["tokens"] == 10


def test_evaluate_cli(tmp_path, capsys):
    data = tmp_path / "eval.jsonl"
    record = {
        "gold": "B",
        "pgr": "B",
        "pgr_tokens": 10,
        "paths": [{"answer": "A", "tokens": 7, "confidence": 0.8, "path_probability": 0.2}],
    }
    data.write_text(json.dumps(record), encoding="utf-8")
    main(["evaluate", str(data)])
    assert json.loads(capsys.readouterr().out)["pgr_correct_without_vote"] == 1
    data.write_text("\nBad JSON", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["evaluate", str(data)])
    assert exc.value.code == 2
    assert "line 2" in capsys.readouterr().err
