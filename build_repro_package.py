"""Build the anonymized reproducibility package from this repository.

Usage: python build_repro_package.py [destination]
       (default destination: ../reproducibility_package)

The package is this repository without the BEA/WIOT data, git history or the
repository-only parts of README.md, with an anonymous LICENSE and the Excel
last-user record of the Willems data scrubbed.
"""

import os
import re
import shutil
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
DST = (
    sys.argv[1]
    if len(sys.argv) > 1
    else os.path.join(os.path.dirname(REPO), "reproducibility_package")
)

DIRS = ["resilience", "experiments", "plots", "tables", "results"]
FILES = ["requirements.txt", "run_all.sh"]
DATA_README = """# Data

`msom-willems.xls`: the 38 real-world multi-echelon supply chains of
Willems, S. P. (2008), "Data set—Real-world multiechelon supply chains used
for inventory optimization", *Manufacturing & Service Operations
Management* 10(1):19–23. Sheet `NN_LL` holds the edge list of network `NN`
(`sourceStage -> destinationStage`) and sheet `NN_SD` the stage depths.
"""
IDENTIFYING = re.compile(
    rb"Marios|Papachristou|Rahimian|Azadegan|/Users/|Dropbox|mpapachr", re.I
)


def build():
    if os.path.exists(DST):
        shutil.rmtree(DST)
    os.makedirs(os.path.join(DST, "data"))
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
    for d in DIRS:
        shutil.copytree(
            os.path.join(REPO, d), os.path.join(DST, d), ignore=ignore
        )
    for f in FILES:
        shutil.copy2(os.path.join(REPO, f), os.path.join(DST, f))
    shutil.copy2(
        os.path.join(REPO, "packaging", "LICENSE.anonymous"),
        os.path.join(DST, "LICENSE"),
    )
    readme = open(os.path.join(REPO, "README.md")).read()
    readme = re.sub(
        r"<!-- repo-only -->.*?<!-- /repo-only -->\n", "", readme, flags=re.S
    )
    readme = readme.replace(
        "# Structural Measures of Resilience for Supply Chains: code",
        '# Reproducibility package: "Structural Measures of Resilience for '
        'Supply Chains"',
    )
    open(os.path.join(DST, "README.md"), "w").write(readme)
    open(os.path.join(DST, "data", "README.md"), "w").write(DATA_README)

    # Willems data: overwrite the Excel last-user (WRITEACCESS) record in
    # place, same length.
    b = open(os.path.join(REPO, "data", "msom-willems.xls"), "rb").read()
    name = b"Marios Papachristou"
    if name in b:
        b = b.replace(name, b"Anonymous".ljust(len(name)))
    open(os.path.join(DST, "data", "msom-willems.xls"), "wb").write(b)
    os.chmod(os.path.join(DST, "run_all.sh"), 0o755)

    for root, _, files in os.walk(DST):
        for f in files:
            p = os.path.join(root, f)
            assert not IDENTIFYING.search(open(p, "rb").read()), (
                f"identifying text left in {p}"
            )
    print("built", DST)


if __name__ == "__main__":
    build()
