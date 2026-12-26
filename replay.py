"""Recompute A and B_final using only the Python standard library."""
import ast
import csv
import hashlib
import io
import json
import math
import struct
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FLOAT = struct.Struct("<f")


def f32(x):
    # Match the single-precision operations of the original model.
    return FLOAT.unpack(FLOAT.pack(x))[0]


def read_array(stream):
    """Read the fixed C-order numeric NPY format used by the model."""
    if stream.read(8) != b"\x93NUMPY\x01\x00":
        raise ValueError("Unsupported NPY version")
    size = int.from_bytes(stream.read(2), "little")
    header = ast.literal_eval(stream.read(size).decode("latin1"))
    shape = header["shape"]
    if header["fortran_order"] or len(shape) not in (1, 2):
        raise ValueError("Unexpected array layout")
    code = {"<i8": "q", "<f4": "f", "|b1": "?", "|u1": "B", "<i4": "i"}[header["descr"]]
    values = struct.unpack(f"<{math.prod(shape)}{code}", stream.read())
    if len(shape) == 1:
        return values
    width = shape[1]
    return [values[k:k+width] for k in range(0, len(values), width)]


def load_arrays(name):
    with zipfile.ZipFile(ROOT / name) as archive:
        return {Path(key).stem: read_array(io.BytesIO(archive.read(key)))
                for key in archive.namelist()}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def encode(ids, rows, expected):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["user_id", "item_ids"])
    for uid, row in zip(ids, rows):
        check(len(row) == len(set(row)) == 5 and min(row) >= 0 and max(row) < 805,
              f"Invalid prediction for {uid}")
        writer.writerow([uid, json.dumps(row, separators=(",", ":"))])
    data = buf.getvalue().encode("utf-8-sig")
    digest = hashlib.sha256(data).hexdigest()
    check(digest == expected, f"Digest mismatch: {digest}")
    return data


def main():
    a = load_arrays("features.npz")
    votes = load_arrays("votes.npz")
    stats = json.loads((ROOT / "counts.json").read_text(encoding="utf-8"))
    with (ROOT / "order.npy").open("rb") as f:
        order = read_array(f)
    ids = a["ids"]
    check(ids == votes["ids"] and len(ids) == len(set(ids)) == 6753, "Invalid test IDs")
    rows = [[ref[k] for k in seq] for ref, seq in zip(a["ref"], order)]

    def rank(j, single):
        def score(k):
            if single:
                diff = f32(a["safe"][j][k] - a["local"][j][k])
                signal = f32(0.5 * diff - 0.5 * a["contrast"][j][k])
                delta = f32(f32(0.30) * signal)
            else:
                signal = f32(0.5 * a["dev"][j][k] + 0.5 * a["multi"][j][k])
                delta = f32(f32(0.15) * signal)
            return f32(a["score"][j][k] + delta)
        indices = sorted(range(len(a["ix"][j])), key=score, reverse=True)
        return [a["ix"][j][k] for k in indices[:5]]

    # A: multi-symptom records with one distinct historical prescription.
    for j in range(len(ids)):
        if (a["ok"][j] and a["L"][j] >= 3 and a["ex"][j] <= 4
                and stats["support"][j] == 1):
            proposed = rank(j, False)
            if len(set(proposed) - set(rows[j])) == 1:
                rows[j] = proposed
    baseline = encode(ids, rows, "2551517dfc50dbb50bd2064b7b8b579e9f31628eea7c899d59d892a7bc886086")

    # B_final: recompute each proposal and require both frequency tests.
    changed = Counter()
    for j, cached, n in zip(votes["j"], votes["p"], votes["vote"]):
        check(a["ok"][j] and a["L"][j] == 1 and a["N"][j] > 0 and a["ex"][j] <= 6,
              "Unexpected single-symptom candidate")
        proposed = rank(j, True)
        check(tuple(proposed) == cached, f"Proposal mismatch at {j}")
        plus, = set(proposed) - set(rows[j])
        minus, = set(rows[j]) - set(proposed)
        if n >= 3 and all(stats[key][plus] > stats[key][minus] for key in ("raw", "unique")):
            rows[j] = proposed
            changed[stats["group"][j]] += 1
    check((sum(changed.values()), len(changed), max(changed.values())) == (71, 26, 6),
          "Unexpected changes")
    final = encode(ids, rows, "fd19ef99f1f5bb63e2a00332885d2a80e65a20bb548826cd1476a515dd151884")
    folder = ROOT / "output"
    folder.mkdir(exist_ok=True)
    for name, data in [("A.csv", baseline), ("B_final.csv", final)]:
        path = folder / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Move the existing file before retrying: {path}")
        if not path.exists():
            path.write_bytes(data)
        check(path.read_bytes() == data, "Output verification failed")
        print(name, hashlib.sha256(data).hexdigest())
    print("PASS | 6753 rows | 5 herbs each | 71 changes | 26 groups | max 6")


if __name__ == "__main__":
    main()
