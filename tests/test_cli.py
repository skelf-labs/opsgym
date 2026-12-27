import json

import pytest

from opsgym.cli import main


def test_cli_generate_verify_roundtrip(tmp_path, capsys):
    assert main(["families"]) == 0
    assert "order_batching" in capsys.readouterr().out
    assert main(["generate", "cvrp", "--seed", "2", "--difficulty", "easy", "--solve"]) == 0
    task = json.loads(capsys.readouterr().out)
    (tmp_path / "task.json").write_text(json.dumps(task))
    (tmp_path / "answer.txt").write_text(json.dumps(task["reference"]["solution"]))
    assert main(["verify", str(tmp_path / "task.json"), str(tmp_path / "answer.txt")]) == 0
    score = json.loads(capsys.readouterr().out)
    assert score["optimal"] and score["reward"] == 1.0
    assert (
        main(
            [
                "export",
                "--split",
                "dev",
                "--n",
                "1",
                "--families",
                "knapsack",
                "--difficulties",
                "easy",
                "--out",
                str(tmp_path / "x.jsonl"),
            ]
        )
        == 0
    )
    assert len((tmp_path / "x.jsonl").read_text().splitlines()) == 1


def test_cli_families_json(capsys):
    assert main(["families", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 7
    assert all(set(row["presets"]) == {"easy", "medium", "hard"} for row in rows)
    knapsack = next(row for row in rows if row["name"] == "knapsack")
    assert set(knapsack) == {
        "name",
        "title",
        "sense",
        "objective_name",
        "repair",
        "presets",
    }
    assert knapsack["sense"] == "max"
    assert knapsack["presets"]["easy"]["n_items"] == 8


def test_cli_generate_params(capsys):
    args = ["generate", "jobshop", "--seed", "1", "--params", '{"n_jobs": 4}']
    assert main(args) == 0
    task = json.loads(capsys.readouterr().out)
    assert task["params"]["n_jobs"] == 4
    assert task["custom"] is True
    assert "+custom-" in task["id"]


@pytest.mark.parametrize(
    "params",
    ["{not json", "[1]", '{"nope": 1}', '{"n_items": NaN}', '{"n_items": Infinity}', '{"n_items": -Infinity}'],
)
def test_cli_generate_bad_params(capsys, params):
    args = ["generate", "knapsack", "--params", params]
    assert main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(f"opsgym {args[0]}: error: ")
    assert len(captured.err.splitlines()) == 1


@pytest.mark.parametrize("case", ["missing_task", "bad_json", "wrong_shape", "negative_seed"])
def test_cli_user_errors_are_concise(tmp_path, capsys, case):
    task = tmp_path / "task.json"
    answer = tmp_path / "answer.txt"
    answer.write_text("{}")
    if case == "bad_json":
        task.write_text("{")
    elif case == "wrong_shape":
        task.write_text("{}")
    args = ["generate", "knapsack", "--seed", "-1"] if case == "negative_seed" else ["verify", str(task), str(answer)]
    assert main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(f"opsgym {args[0]}: error: ")
    assert len(captured.err.splitlines()) == 1
    assert "Traceback" not in captured.err


def test_cli_unexpected_errors_still_propagate(monkeypatch):
    from opsgym import cli

    def fail(args):
        raise RuntimeError("unexpected bug")

    monkeypatch.setattr(cli, "_families", fail)
    with pytest.raises(RuntimeError, match="unexpected bug"):
        cli.main(["families"])
