import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_kaggle_notebook_thin_4_cells_and_clean():
    nb_path = ROOT / "notebooks" / "run_kaggle.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4

    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "https://github.com/rakaalpiansyah/IG-NAFNet-LLIE.git" in joined
    assert "/kaggle/input/lol-dataset" in joined
    assert "python -m pytest" in joined
    assert "train.py" in joined
    assert "nn.Module" not in joined
    for forbidden in ("ghp_", "gho_", "AIza", "kaggle.json"):
        assert forbidden not in joined
    assert (ROOT / "pytest.ini").is_file()


def test_readme_complete_and_clean_prose():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "https://github.com/rakaalpiansyah/IG-NAFNet-LLIE.git" in readme
    assert "Python 3.11" in readme
    assert "--stop-after-epoch" in readme
    assert "--confirm-final-test" in readme
    assert "Sprint 2" in readme
    assert "\u2014" not in readme
    assert "\u2013" not in readme
