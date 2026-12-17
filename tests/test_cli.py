import json

from quantumlab.cli import main


def run(capsys, argv):
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured


def test_cli_qubo(tmp_path, capsys):
    path = tmp_path / "qubo.json"
    path.write_text(json.dumps({"matrix": [[-1, 2], [2, -1]]}))
    code, captured = run(capsys, ["qubo", str(path), "--seed", "1"])
    assert code == 0
    out = json.loads(captured.out)
    assert out["exact_energy"] == -1
    assert out["gap"] == 0


def test_cli_maxcut(tmp_path, capsys):
    path = tmp_path / "maxcut.json"
    path.write_text(
        json.dumps({"n": 3, "edges": [[0, 1, 1], [1, 2, 1], [0, 2, 1]]})
    )
    code, captured = run(capsys, ["maxcut", str(path), "--seed", "1"])
    assert code == 0
    assert json.loads(captured.out)["cut_value"] == 2


def test_cli_grover(capsys):
    code, captured = run(capsys, ["grover", "--qubits", "4", "--marked", "5"])
    assert code == 0
    out = json.loads(captured.out)
    assert out["most_likely"] == 5
    assert out["success_probability"] > 0.9


def test_cli_vqe(capsys):
    code, captured = run(capsys, ["vqe", "--term=-1:Z"])
    assert code == 0
    assert json.loads(captured.out)["energy"] < -0.999


def test_cli_missing_file_returns_error_code(capsys):
    code, captured = run(capsys, ["qubo", "does-not-exist.json"])
    assert code == 2
    assert "error:" in captured.err
