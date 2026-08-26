from pathlib import Path

import pytest

from decision_support_platform.core.profiler import profile_csv


def test_profile_csv_identifies_missing_values_and_duplicates(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "customer_id,income,risk_flag\n"
        "1,50000,0\n"
        "2,,1\n"
        "2,,1\n",
        encoding="utf-8",
    )

    result = profile_csv(csv_path, original_file_name="sample.csv")

    assert result.row_count == 3
    assert result.column_count == 3
    assert result.duplicate_row_count == 1
    assert result.overall_passed is False
    income = next(column for column in result.columns if column.name == "income")
    assert income.missing_count == 2


def test_profile_csv_passes_configured_minimum_sample_size(tmp_path: Path) -> None:
    csv_path = tmp_path / "adequate_sample.csv"
    csv_path.write_text("id,value\n1,10\n2,20\n3,30\n", encoding="utf-8")

    result = profile_csv(
        csv_path,
        original_file_name="adequate_sample.csv",
        minimum_sample_size=3,
    )

    finding = next(finding for finding in result.findings if finding.rule == "minimum_sample_size")
    assert finding.passed is True
    assert finding.observed == 3.0
    assert finding.threshold == 3.0
    assert result.overall_passed is True


def test_profile_csv_fails_configured_minimum_sample_size(tmp_path: Path) -> None:
    csv_path = tmp_path / "small_sample.csv"
    csv_path.write_text("id,value\n1,10\n2,20\n", encoding="utf-8")

    result = profile_csv(
        csv_path,
        original_file_name="small_sample.csv",
        minimum_sample_size=3,
    )

    finding = next(finding for finding in result.findings if finding.rule == "minimum_sample_size")
    assert finding.passed is False
    assert finding.observed == 2.0
    assert finding.threshold == 3.0
    assert result.overall_passed is False


def test_profile_csv_rejects_invalid_minimum_sample_size(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("id\n1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="minimum_sample_size must be at least 1"):
        profile_csv(
            csv_path,
            original_file_name="sample.csv",
            minimum_sample_size=0,
        )
