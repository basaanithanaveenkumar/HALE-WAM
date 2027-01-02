"""Tests for LicenseFilter flat/nested lookup, value normalization, and overrides."""
from __future__ import annotations

from pathlib import Path

from Navik_VLA.data.licensing.license_filter import LicenseFilter
from Navik_VLA.data.licensing.license_policy import LicensePolicy

POLICY_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "data" / "license_policy.yaml"
)


def _policy() -> LicensePolicy:
    return LicensePolicy.from_yaml(POLICY_PATH)


def test_flat_field_string_list_and_missing() -> None:
    """Filters flat license fields for string, list, empty, None, and missing values."""
    flt = LicenseFilter(_policy(), license_field="license")
    assert flt({"license": "mit"}) is True
    assert flt({"license": ["apache-2.0", "bsd-3-clause"]}) is True
    assert flt({"license": "gpl-3.0"}) is False
    assert flt({"license": ["mit", "cc-by-nc-4.0"]}) is False
    assert flt({"license": []}) is False
    assert flt({"license": None}) is False
    assert flt({}) is False


def test_nested_dotted_field_lookup() -> None:
    """Supports dotted nested keys such as metadata.license."""
    flt = LicenseFilter(_policy(), license_field="metadata.license")
    assert flt({"metadata": {"license": "Apache 2.0"}}) is True
    assert flt({"metadata": {"license": ["cc0-1.0"]}}) is True
    assert flt({"metadata": {"license": "lgpl-2.1"}}) is False
    assert flt({"metadata": {}}) is False
    assert flt({"metadata": "not-a-dict"}) is False


def test_allowed_override_restricts_licenses() -> None:
    """allowed_override narrows accepted licenses to the specified subset."""
    flt = LicenseFilter(
        _policy(),
        license_field="license",
        allowed_override={"mit"},
    )
    assert flt({"license": "mit"}) is True
    assert flt({"license": "apache-2.0"}) is False
