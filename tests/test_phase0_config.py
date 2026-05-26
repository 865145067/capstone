from utils.config_loader import (
    artifacts_dir,
    ensure_artifact_dirs,
    load_config,
    project_root,
)


def test_project_root_exists() -> None:
    root = project_root()
    assert (root / "main.py").is_file()


def test_runtime_and_module_configs_non_empty() -> None:
    for name in ("runtime_config", "speech_config", "gesture_config", "generation_config"):
        cfg = load_config(name)
        assert cfg, f"{name} should load with keys"


def test_ensure_artifact_dirs() -> None:
    paths = ensure_artifact_dirs()
    assert len(paths) >= 2
    for p in paths:
        assert p.is_dir()
    assert (artifacts_dir() / "exports").is_dir()
