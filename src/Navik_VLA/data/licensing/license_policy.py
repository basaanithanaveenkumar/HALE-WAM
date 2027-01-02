"""Strict commercial permissive-license policy loaded from YAML."""

from pathlib import Path

import yaml

from Navik_VLA.core.errors import ConfigSchemaError, LicenseViolationError


class LicensePolicy:
    """Validates dataset and file licenses against an explicit commercial allowlist."""

    def __init__(
        self,
        allowed_licenses: set[str],
        attribution_required: set[str] | None = None,
        aliases: dict[str, str] | None = None,
        denied_patterns: set[str] | None = None,
    ) -> None:
        """Initialize normalized allowlist, aliases, attribution set, and denied patterns."""
        self.allowed_licenses = {lic.strip().lower() for lic in allowed_licenses}
        self.attribution_required = {
            lic.strip().lower() for lic in (attribution_required or set())
        }
        self.aliases = {
            k.strip().lower(): v.strip().lower() for k, v in (aliases or {}).items()
        }
        self.denied_patterns = {
            pat.strip().lower() for pat in (denied_patterns or set())
        }

    @classmethod
    def from_yaml(
        cls,
        path: str | Path = "configs/data/license_policy.yaml",
    ) -> "LicensePolicy":
        """Load policy from a YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"License policy YAML not found: {yaml_path}")
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "allowed_licenses" not in raw:
            raise ConfigSchemaError(f"Invalid license policy file: {yaml_path}")
        return cls(
            allowed_licenses=set(raw["allowed_licenses"]),
            attribution_required=set(raw.get("attribution_required", [])),
            aliases=dict(raw.get("aliases", {})),
            denied_patterns=set(raw.get("denied_patterns", [])),
        )

    def normalize(self, license_name: str) -> str:
        """Normalize case, whitespace, and known aliases for a license string."""
        cleaned = license_name.strip().lower()
        return self.aliases.get(cleaned, cleaned)

    def is_allowed(self, licenses: list[str]) -> bool:
        """Return True iff ``licenses`` is non-empty and every entry is allowed."""
        if not licenses:
            return False
        for raw_lic in licenses:
            if not isinstance(raw_lic, str) or not raw_lic.strip():
                return False
            norm = self.normalize(raw_lic)
            if norm not in self.allowed_licenses:
                return False
            if any(pat in norm.split("-") for pat in self.denied_patterns):
                return False
        return True

    def requires_attribution(self, licenses: list[str]) -> bool:
        """Return True if any normalized license requires attribution (e.g. ODC-By, CC-BY)."""
        return any(
            self.normalize(lic) in self.attribution_required for lic in licenses if lic
        )

    def assert_allowed(self, licenses: list[str], source_name: str) -> None:
        """Raise ``LicenseViolationError`` if ``licenses`` is empty or disallowed."""
        if not self.is_allowed(licenses):
            raise LicenseViolationError(
                f"Source '{source_name}' violates HALE-WAM commercial license policy: "
                f"licenses={licenses!r}."
            )
