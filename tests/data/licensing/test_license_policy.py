"""Tests for LicensePolicy YAML loading, allowlist, attribution, and enforcement."""
from __future__ import annotations

from pathlib import Path

import pytest

from Navik_VLA.core.errors import LicenseViolationError
from Navik_VLA.data.licensing.license_policy import LicensePolicy

POLICY_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "data" / "license_policy.yaml"
)


def _load_policy() -> LicensePolicy:
    return LicensePolicy.from_yaml(POLICY_PATH)


@pytest.mark.parametrize(
    "lic",
    [
        "apache-2.0",
        "Apache 2.0",
        "mit",
        "MIT",
        "cc0",
        "CC0-1.0",
        "bsd-3-clause",
        "odc-by",
        "cc-by-4.0",
        "CC-BY 4.0",
    ],
)
def test_allowed_licenses_and_aliases(lic: str) -> None:
    """Policy accepts commercial permissive licenses and their configured aliases."""
    policy = _load_policy()
    assert policy.is_allowed([lic]) is True
    policy.assert_allowed([lic], source_name="test-dataset")


def test_requires_attribution_flags() -> None:
    """odc-by and cc-by-4.0 require attribution; mit/apache-2.0/cc0 do not."""
    policy = _load_policy()
    assert policy.requires_attribution(["odc-by"]) is True
    assert policy.requires_attribution(["cc-by-4.0"]) is True
    assert policy.requires_attribution(["CC-BY 4.0"]) is True
    assert policy.requires_attribution(["apache-2.0", "mit", "cc0"]) is False


@pytest.mark.parametrize(
    "licenses",
    [
        [],
        ["cc-by-nc-4.0"],
        ["cc-by-sa-4.0"],
        ["gpl-3.0"],
        ["lgpl-2.1"],
        ["unknown"],
        ["mit", "gpl-3.0"],
    ],
)
def test_disallowed_and_empty_licenses_rejected(licenses: list[str]) -> None:
    """Empty, non-commercial, share-alike, copyleft, and unknown licenses are rejected."""
    policy = _load_policy()
    assert policy.is_allowed(licenses) is False
    with pytest.raises(LicenseViolationError) as exc_info:
        policy.assert_allowed(licenses, source_name="forbidden-ds")
    assert "forbidden-ds" in str(exc_info.value)
