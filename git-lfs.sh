#!/bin/bash
git lfs ls-files --all --size
git lfs ls-files --all --json | python3 -c '
import json, sys
files = json.load(sys.stdin)["files"]
sizes = {f["oid"]: f["size"] for f in files}  # one entry per unique LFS object
print(f"{len(sizes)} unique LFS objects, {sum(sizes.values()) / 1024**3:.2f} GiB in total")
seen = {}
for f in files:
    seen.setdefault(f["oid"], f)
for f in sorted(seen.values(), key=lambda f: -f["size"])[:15]:
    size_mib = f["size"] / 1024**2
    name = f["name"]
    print(f"{size_mib:9.1f} MiB  {name}")
'
