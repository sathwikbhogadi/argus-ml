"""Retirement of the already evaluated Elliptic release holdout."""

ELLIPTIC_FROZEN_VERSION = "0c7452a7a915826cb4809bc6c31172662c43fed0faefd29154cb990e021e0fe4"


def require_open_holdout(manifest: dict) -> None:
    if not manifest.get("fixture") and (
        manifest.get("dataset") == "elliptic" or manifest.get("version") == ELLIPTIC_FROZEN_VERSION
    ):
        raise ValueError("The published Elliptic holdout is frozen. Use development windows or an independent release.")
