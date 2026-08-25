# -*- coding: utf-8 -*-
"""Assemble a standalone artifact repository: code and data only, no manuscript, no credentials.

WHY SEPARATE.  The project repository carries drafts, review correspondence, scratch notes and a
14-round revision history.  None of that belongs in the artifact a journal cites: a reader wants the
code that produced the numbers and the data those numbers came from, at a fixed version, with nothing
else to wade through.  Keeping them apart also means the artifact can be made public without publishing
the review history.

WHAT IT REFUSES TO DO.  It will not copy anything that looks like a credential, and it verifies the
result before declaring success.  The API key for this project lives outside the repository by design
and must stay there; a key committed to a public artifact repository is not recoverable by deleting it
afterwards.

Run:  python make_artifact.py --dest E:/Project-git/qec-transcript-artifact
"""
from __future__ import print_function

import argparse
import fnmatch
import hashlib
import io
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
ROOT = os.path.dirname(SIM)

# what the artifact is for: reproducing the numbers in the paper
INCLUDE = [
    ("sim/hw", "*.py"),
    ("sim/hw/hw_data", "*.npz"),
    ("sim/hw/hw_data", "meta_*.json"),
    # Every JSON the analysis writes, rather than an enumerated list. The enumerated list went stale twice as
    # new sessions were added, silently dropping records from the artifact; the credential scanner below is
    # what keeps this safe, not the narrowness of the glob.
    ("sim/hw", "*.json"),
    ("sim", "*.py"),
]

# anything matching these is never copied, whatever else the rules say
CREDENTIAL_PATTERNS = ["*apikey*", "*api_key*", "*.pem", "*.key", "*credential*", "*secret*",
                       "*token*", "qiskit-ibm.json", ".env"]
CREDENTIAL_CONTENT = re.compile(
    # `crn:v1:` followed by a segment is a REAL cloud resource name; `crn:v1[` is a source file's own
# redaction regex. The broad form dropped submit_e5b.py from the artifact -- the submitter, i.e. the
# single most useful script in it -- because that file redacts CRNs and therefore names the pattern.
r"(ibm[_-]?quantum[_-]?token|apikey\s*[:=]|api_key\s*[:=]|crn:v1:[a-z0-9]|BEGIN [A-Z ]*PRIVATE KEY)",
    re.I)

README = """# Execution-transcript privacy — code and data artifact

Everything needed to reproduce the numbers in *Execution-transcript privacy for fault-tolerant
surface-code memories*. Code and data only; the manuscript lives elsewhere.

## What is here

    hw/            circuit construction, submission, analysis, and the audit scripts
    hw/hw_data/    raw per-shot detector records from ibm_cleveland (one .npz per circuit)
                   plus one metadata file per session (job ids, qubit lines, calibration,
                   acquisition order)
    *.py           the simulation and figure code

## Reproducing the checks

    cd hw
    python audit_si_constants.py     # re-derives every constant and measured number quoted in the paper
    python coset_distances.py        # d_X, d_Y, d_Z by exact enumeration
    python damping_order.py          # exact transcript laws under amplitude damping, and the order in gamma
    python oaqec_check.py            # operator-algebra correctability of the logical Z-algebra
    python local_validate.py         # the full local validation suite

`audit_si_constants.py` fails loudly if any number in the manuscript is not reproduced by the code that
is supposed to produce it.

## Hardware runs

Raw records are included, so none of the analysis requires quantum-processor access. To re-run the
hardware itself you need your own IBM Quantum credentials and allocation; the submission scripts read
them from your own environment and no credential is included here or should ever be added.

Acquisition order matters for the transcript measurements and is recorded per session: sessions tagged
`e1int-*` and `e5-*` used randomised, label-balanced interleaving under a recorded seed; the earlier
`e1full-*` / `e1rep-*` sessions used grouped order, and the manuscript reports both.

## Licence

Code: MIT. Data: CC BY 4.0.
"""

MIT = """MIT License

Copyright (c) 2026 Jiachen Shen and Hui Zhong

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO
EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR
THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

GITIGNORE = "__pycache__/\n*.pyc\n.ipynb_checkpoints/\n*.log\n"


# files whose contents are redacted on copy rather than dropped: they carry numbers the artifact needs
# to verify itself, alongside an identifier that should not be published.
REDACT = {"ccqc_preflight.json": [(re.compile(r"crn:v1[^\"]*"), "crn:REDACTED")]}


def looks_like_credential(path):
    base = os.path.basename(path)
    if base == os.path.basename(__file__):
        return None                                   # the scanner's own regex is not a credential
    if any(fnmatch.fnmatch(base.lower(), pat) for pat in CREDENTIAL_PATTERNS):
        return "filename"
    if base in REDACT:
        return None                                   # handled by redaction on copy
    if os.path.getsize(path) < 2_000_000 and path.endswith((".py", ".json", ".md", ".txt", ".cfg")):
        try:
            text = io.open(path, encoding="utf-8", errors="ignore").read()
        except Exception:
            return None
        if CREDENTIAL_CONTENT.search(text):
            return "content"
    return None


def copy_or_redact(src, dst):
    """Copy, stripping any identifier listed in REDACT. Returns True if the file was redacted."""
    base = os.path.basename(src)
    rules = REDACT.get(base)
    if not rules:
        shutil.copy2(src, dst)
        return False
    text = io.open(src, encoding="utf-8").read()
    for pattern, replacement in rules:
        text = pattern.sub(replacement, text)
    io.open(dst, "w", encoding="utf-8").write(text)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--force", action="store_true", help="overwrite a non-empty destination")
    args = ap.parse_args()

    dest = os.path.abspath(args.dest)
    if os.path.abspath(ROOT) in dest:
        raise SystemExit("REFUSING: destination is inside the project repository; the artifact must be separate.")
    if os.path.exists(dest) and os.listdir(dest) and not args.force:
        raise SystemExit("REFUSING: {} exists and is not empty (use --force)".format(dest))

    copied, skipped, redacted = [], [], []
    for subdir, pattern in INCLUDE:
        src_dir = os.path.join(ROOT, subdir)
        if not os.path.isdir(src_dir):
            continue
        rel_dir = subdir[len("sim/"):] if subdir.startswith("sim/") else subdir[len("sim"):].lstrip("/")
        out_dir = os.path.join(dest, rel_dir) if rel_dir else dest
        for name in sorted(os.listdir(src_dir)):
            src = os.path.join(src_dir, name)
            if not os.path.isfile(src) or not fnmatch.fnmatch(name, pattern):
                continue
            why = looks_like_credential(src)
            if why:
                skipped.append((src, why))
                continue
            os.makedirs(out_dir, exist_ok=True)
            if copy_or_redact(src, os.path.join(out_dir, name)):
                redacted.append(name)
            copied.append(os.path.relpath(os.path.join(out_dir, name), dest))

    io.open(os.path.join(dest, "README.md"), "w", encoding="utf-8").write(README)
    io.open(os.path.join(dest, "LICENSE"), "w", encoding="utf-8").write(MIT)
    io.open(os.path.join(dest, ".gitignore"), "w", encoding="utf-8").write(GITIGNORE)

    # verify: nothing credential-shaped survived the copy
    leaks = []
    for base, _dirs, names in os.walk(dest):
        for name in names:
            path = os.path.join(base, name)
            if looks_like_credential(path):
                leaks.append(os.path.relpath(path, dest))
    if leaks:
        raise SystemExit("REFUSING: credential-shaped files reached the artifact: {}".format(leaks))

    total = sum(os.path.getsize(os.path.join(dest, p)) for p in copied)
    digest = hashlib.sha256()
    for p in sorted(copied):
        digest.update(p.encode("utf-8"))
        digest.update(open(os.path.join(dest, p), "rb").read())

    print("artifact -> {}".format(dest))
    print("  {} files, {:.1f} MB".format(len(copied), total / 1e6))
    print("  content hash {}".format(digest.hexdigest()[:16]))
    if redacted:
        print("  redacted an account identifier from: {}".format(", ".join(redacted)))
    if skipped:
        print("  skipped {} credential-shaped file(s):".format(len(skipped)))
        for src, why in skipped:
            print("     {}  ({})".format(os.path.basename(src), why))
    print("  credential scan of the result: clean")
    print("\nnext: cd {} && git init && git add -A && git commit".format(dest))


if __name__ == "__main__":
    main()
