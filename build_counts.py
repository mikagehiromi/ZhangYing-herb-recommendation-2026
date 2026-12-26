"""Build the compact frequency tables from the optional course CSV files."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def build(folder, ids):
    def read(name):
        with (folder / (name + ".csv")).open(encoding="utf-8-sig") as f:
            yield from csv.DictReader(f)

    sig = {int(r["user_id"]): tuple(sorted(json.loads(r["symptom_ids"])))
           for r in read("user_features")}
    test = {int(r["user_id"]) for r in read("test")}
    rx = defaultdict(set)
    for r in read("train_interactions"):
        rx[int(r["user_id"])].add(int(r["item_id"]))
    if test.intersection(rx) or set(ids) != test:
        raise ValueError("Unexpected train/test identifiers")
    support = defaultdict(set)
    for uid, herbs in rx.items():
        support[sig[uid]].add(tuple(sorted(herbs)))
    raw = Counter(h for herbs in rx.values() for h in herbs)
    unique = Counter(h for group in support.values() for herbs in group for h in herbs)
    groups = {}
    return dict(raw=[raw[i] for i in range(805)],
                unique=[unique[i] for i in range(805)],
                group=[groups.setdefault(sig[i], len(groups)) for i in ids],
                support=[len(support[sig[i]]) for i in ids])


if __name__ == "__main__":
    from replay import load_arrays
    result = build(Path(sys.argv[1]), load_arrays("features.npz")["ids"])
    Path(__file__).with_name("counts.json").write_text(
        json.dumps(result, separators=(",", ":")), encoding="utf-8")
