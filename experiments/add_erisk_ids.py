"""Add the official eRisk persona identifier to the released files.

The transcripts and the per-variant results identify each persona by the index
of its eRisk adapter (field `LLM`, 0-19). The official eRisk identifier
(`patient_id` in the gold file) is that index plus one. This script writes the
official identifier next to the index, without changing anything else:

  data/persona_ids.csv                      LLM, patient_id, name
  data/conversations/interactions_run*.json "patient_id" after "LLM"
  results/main/*/manifest.json                   "erisk_patient_ids"
  results/main/*/*/*/persona_*.json              "erisk_patient_id" after "persona_id"

Run from the version folder: python experiments/add_erisk_ids.py
"""
import csv
import glob
import json
from pathlib import Path


def insert_after(d: dict, after: str, key: str, value) -> dict:
    out = {}
    for k, v in d.items():
        if k == key:
            continue
        out[k] = v
        if k == after:
            out[key] = value
    return out


def rewrite(path: str, obj, indent: int) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent)


def main() -> None:
    # Names come from the manifests (same map in the three model families).
    names = {}
    for m in sorted(glob.glob("results/main/*/manifest.json")):
        man = json.load(open(m))
        if names and man["personas"] != names:
            raise ValueError(f"{m}: persona names differ from the other manifests")
        names = man["personas"]
        man["erisk_patient_ids"] = {k: int(k) + 1 for k in man["personas"]}
        rewrite(m, man, 2)

    Path("data").mkdir(exist_ok=True)
    with open("data/persona_ids.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["LLM", "patient_id", "name"])
        for k in sorted(names, key=int):
            w.writerow([k, int(k) + 1, names[k]])

    for c in sorted(glob.glob("data/conversations/interactions_run*.json")):
        entries = json.load(open(c))
        entries = [insert_after(e, "LLM", "patient_id", int(e["LLM"]) + 1) for e in entries]
        rewrite(c, entries, 4)

    n = 0
    for p in glob.glob("results/main/*/*/*/persona_*.json"):
        rec = json.load(open(p))
        pid = rec["persona_id"]
        if names[pid] != rec["persona_original_name"]:
            raise ValueError(f"{p}: name {rec['persona_original_name']} does not match LLM={pid}")
        rewrite(p, insert_after(rec, "persona_id", "erisk_patient_id", int(pid) + 1), 2)
        n += 1
    print(f"updated {n} result files")


if __name__ == "__main__":
    main()
