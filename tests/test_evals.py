from runway_sentinel.evals import main


def test_offline_eval_gate_passes(tmp_path):
    assert main(["--provider", "offline", "--report", str(tmp_path / "r.json")]) == 0
