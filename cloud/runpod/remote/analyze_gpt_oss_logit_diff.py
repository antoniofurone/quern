import array
import struct
import sys

# Issue #134's BF16-native GEMM path: a numeric comparison of the real
# logits `generate.rs::complete`'s `sample()` call is given, not just
# the sampled token id or decoded text -- a single-prompt text match
# (the previous validation round's own check) can't catch an argmax
# flip that a different prompt's routing happens to expose, or a real
# but small-magnitude drift that never actually changes which token
# wins. Reads `QUERN_DUMP_LOGITS`'s own binary format (see
# `generate.rs::complete`'s doc comment on that env var): one record
# per generated token, a 4-byte little-endian step index, a 4-byte
# little-endian vocab length, then that many little-endian `f32`s --
# step 0 is the prefill-derived logits used to sample the first
# generated token, every step after it is decode-derived (with the KV
# cache populated), so a single dump file with >=2 records already
# covers both phases this check cares about.


def read_records(path):
    records = {}
    with open(path, "rb") as f:
        while True:
            header = f.read(8)
            if len(header) == 0:
                break
            if len(header) != 8:
                raise ValueError(f"{path}: truncated record header ({len(header)} bytes, expected 8)")
            step, vocab_len = struct.unpack("<II", header)
            buf = array.array("f")
            payload = f.read(vocab_len * 4)
            if len(payload) != vocab_len * 4:
                raise ValueError(f"{path}: truncated record body at step {step} ({len(payload)} bytes, expected {vocab_len * 4})")
            buf.frombytes(payload)
            records[step] = buf
    return records


def top1(vec):
    best_i, best_v = 0, vec[0]
    for i, v in enumerate(vec):
        if v > best_v:
            best_i, best_v = i, v
    return best_i, best_v


def compare(path_a, path_b, label):
    a = read_records(path_a)
    b = read_records(path_b)
    steps = sorted(set(a) & set(b))
    missing_a = sorted(set(b) - set(a))
    missing_b = sorted(set(a) - set(b))
    if missing_a or missing_b:
        print(f"  [{label}] WARNING: step mismatch -- only in {path_a}: {missing_b}, only in {path_b}: {missing_a}")
    if not steps:
        print(f"  [{label}] no common steps to compare")
        return None

    mismatches = []
    max_abs_diff_overall = 0.0
    sum_mean_abs_diff = 0.0
    for step in steps:
        va, vb = a[step], b[step]
        if len(va) != len(vb):
            print(f"  [{label}] step {step}: vocab length differs ({len(va)} vs {len(vb)}) -- skipping")
            continue
        top1_a, val_a = top1(va)
        top1_b, val_b = top1(vb)
        diffs = [abs(x - y) for x, y in zip(va, vb)]
        max_abs_diff = max(diffs)
        mean_abs_diff = sum(diffs) / len(diffs)
        max_abs_diff_overall = max(max_abs_diff_overall, max_abs_diff)
        sum_mean_abs_diff += mean_abs_diff
        if top1_a != top1_b:
            # Second-highest logit in `a`, to tell an alarming flip
            # (huge original margin) from a near-tie that's expected to
            # be sensitive to any numeric path change at all.
            second_val = max((v for i, v in enumerate(va) if i != top1_a), default=float("-inf"))
            margin = val_a - second_val
            mismatches.append((step, top1_a, val_a, top1_b, val_b, margin))
        print(f"  [{label}] step {step}: top1 {'MATCH' if top1_a == top1_b else 'MISMATCH'} (a={top1_a}@{val_a:.4f}, b={top1_b}@{val_b:.4f})  max_abs_diff={max_abs_diff:.6f}  mean_abs_diff={mean_abs_diff:.8f}")

    n = len(steps)
    print(f"  [{label}] summary over {n} steps: argmax_match={n - len(mismatches)}/{n}  max_abs_diff_overall={max_abs_diff_overall:.6f}  avg_mean_abs_diff={sum_mean_abs_diff / n:.8f}")
    for step, ta, va, tb, vb, margin in mismatches:
        print(f"  [{label}] ARGMAX FLIP at step {step}: a picks {ta} (logit {va:.4f}, margin over a's own 2nd place {margin:.6f}) vs b picks {tb} (logit {vb:.4f})")
    return {"n": n, "mismatches": len(mismatches), "max_abs_diff": max_abs_diff_overall}


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(f"usage: {sys.argv[0]} <dump_a> <dump_b> <label>", file=sys.stderr)
        sys.exit(2)
    # Always exits 0, even when a mismatch is found: this runs under the
    # orchestrating shell script's own `set -e`, and an argmax flip
    # report is exactly this tool's job, not a reason to abort the rest
    # of a multi-prompt sweep over one prompt's own result.
    compare(sys.argv[1], sys.argv[2], sys.argv[3])
