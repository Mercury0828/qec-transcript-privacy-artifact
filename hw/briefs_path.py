#!/usr/bin/env python3
"""Where briefs/pra lives, in the project repository and in the published artifact.

The project tree is <root>/sim/hw, so the plans and the analysis outputs sit two levels up. The
artifact is packaged flatter, as <artifact>/hw with briefs/pra beside it, because the artifact
carries no `sim` layer. A script that hard-codes "../../briefs/pra" therefore reads the right files
in one of the two trees and silently reaches outside the other, which is how a reader who downloads
the artifact discovers that nothing regenerates.

Both candidates are tried, nearest first, and the failure is loud rather than a missing-file
traceback three frames deep.
"""
from __future__ import annotations

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = (
    os.path.abspath(os.path.join(_HERE, "..", "..", "briefs", "pra")),   # <root>/sim/hw
    os.path.abspath(os.path.join(_HERE, "..", "briefs", "pra")),         # <artifact>/hw
)


def briefs_dir() -> str:
    for path in _CANDIDATES:
        if os.path.isdir(path):
            return path
    raise SystemExit(
        "cannot find briefs/pra: looked in\n  " + "\n  ".join(_CANDIDATES) +
        "\nThe frozen analysis plans and the analysis outputs live there; without them no figure "
        "or table in the manuscript can be regenerated."
    )


def brief(*parts: str) -> str:
    return os.path.join(briefs_dir(), *parts)
