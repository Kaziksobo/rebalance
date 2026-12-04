from rebalance.paths import CONFIG, ROOT


def test_root_is_the_repository_root() -> None:
    assert (ROOT / "pyproject.toml").is_file()
    assert CONFIG.is_dir()
