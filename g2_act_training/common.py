"""Small shared helpers; paths are relative to this project, not the shell cwd."""
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
CAMERAS = ["head", "wrist_left", "wrist_right"]


def project_path(value):
    return (ROOT / value).resolve()


def load_config(path=None):
    return yaml.safe_load(Path(path or ROOT / "config.yaml").read_text())


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
