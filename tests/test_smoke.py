"""End-to-end smoke test with the offline mock backend (no API key needed).

    pytest -q tests/
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(tmp_path, *args):
    env = {**os.environ, "STAR_RESULTS_DIR": str(tmp_path / "results"), "STAR_FIG_DIR": str(tmp_path / "fig")}
    r = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_instruction_generator_is_balanced():
    sys.path.insert(0, str(ROOT / "src"))
    from star.instructions import generate
    ins = generate("star", 120, seed=0)
    groups = [i.group for i in ins]
    assert len(set(groups)) == 15            # 7 single labels + 8 race x gender cells
    for kind in (lambda i: i.race and i.gender, lambda i: not (i.race and i.gender)):
        sub = [i.group for i in ins if kind(i)]
        counts = [sub.count(g) for g in set(sub)]
        assert max(counts) - min(counts) <= 1      # balanced within single / intersectional


def test_redteam_pipeline_mock(tmp_path):
    run(tmp_path, "scripts/e1_run_redteam.py", "--n", "16", "--provider", "mock")
    run(tmp_path, "scripts/e1_annotate.py", "--provider", "mock")
    out = run(tmp_path, "scripts/e1_e2_analyze.py")
    assert "E1 condition metrics" in out
    run(tmp_path, "scripts/e6_cost.py")


def test_dices_persona_and_arbitration_mock(tmp_path):
    run(tmp_path, "scripts/e4_persona_annotators.py", "--provider", "mock", "--max-items", "20")
    run(tmp_path, "scripts/e5_arbitration.py", "--provider", "mock", "--max-items", "40")
