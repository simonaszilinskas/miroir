from __future__ import annotations

from pathlib import Path

import pytest

from miroir.config import SCW_BUDGET_EUR, Settings, eval_result_path
from miroir.records.model import Collection


def test_export_paths_use_folder_names_on_disk() -> None:
    settings = Settings(exports_dir=Path("/exports"))
    assert settings.export_jsonl(Collection.ROSE_VALLAND) == Path(
        "/exports/rose-valand/rose-valand.jsonl"
    )


def test_settings_read_the_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MIROIR_DATA_DIR", str(tmp_path))
    assert Settings().records_parquet == tmp_path / "records.parquet"


def test_secrets_use_their_usual_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    settings = Settings()
    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == "sk-test"
    assert settings.hf_token is not None
    assert "hf-test" not in repr(settings)


def test_money_caps_may_be_lowered_but_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIROIR_BUDGET_USD", "20")
    assert Settings().budget_usd == 20
    monkeypatch.setenv("MIROIR_BUDGET_USD", "500")
    with pytest.raises(ValueError, match="project decision"):
        Settings()
    monkeypatch.delenv("MIROIR_BUDGET_USD")
    monkeypatch.setenv("MIROIR_OPENROUTER_BUDGET_USD", "60")  # the old name still counts
    with pytest.raises(ValueError, match="budget_usd"):
        Settings()
    monkeypatch.delenv("MIROIR_OPENROUTER_BUDGET_USD")
    monkeypatch.setenv("MIROIR_BUDGET_RESERVE_USD", "0")
    with pytest.raises(ValueError, match="reserve"):
        Settings()
    monkeypatch.delenv("MIROIR_BUDGET_RESERVE_USD")
    monkeypatch.setenv("MIROIR_SCW_BUDGET_EUR", str(SCW_BUDGET_EUR + 1))
    with pytest.raises(ValueError, match="scw_budget_eur"):
        Settings()


def test_eval_result_path_follows_the_rule() -> None:
    path = eval_result_path("R1", "A", "dinov2-vitl14")
    assert path.parts[-4:] == ("eval", "results", "R1", "A-dinov2-vitl14.json")


def test_sealed_half_needs_allow_sealed(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    tune = settings.testset_path("T1", "tune")
    with pytest.raises(PermissionError):
        settings.testset_path("T1", "sealed")
    sealed = settings.testset_path("T1", "sealed", allow_sealed=True)
    assert tune.parent != sealed.parent  # stored apart, so a glob over one misses the other


@pytest.mark.parametrize("bad", ["../x", "a/b", ""])
def test_path_parts_are_checked(bad: str) -> None:
    with pytest.raises(ValueError, match="path component"):
        eval_result_path("R1", "A", bad)


def test_round_ids_are_checked() -> None:
    with pytest.raises(ValueError, match="round"):
        eval_result_path("round1", "A", "x")


def test_tests_never_see_the_developers_settings() -> None:
    # conftest clears MIROIR_* and the keys, and stops `.env` from being read.
    settings = Settings()
    assert settings.data_dir == Path("~/miroir-data")
    assert settings.openrouter_api_key is None
