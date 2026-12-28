import re, sys
from collections import defaultdict

# Issue #161: is there real frequency skew in which MoE experts get
# selected, or is routing close to uniform? A frequency-aware
# (GDSF-style) eviction policy for `BoundedCache` (#96) only has
# something to exploit if some experts are picked far more often than
# others -- this script answers that from real per-tensor selection
# counts instead of guessing. See `qwen3.rs`'s own `expert_picks`/
# `log_expert_pick_diagnostic` doc comments for how the data is
# produced, and this script's caller
# (`qwen3_moe_expert_pick_diagnostic.sh`) for why several *different*
# prompts are used, not just one (a single topic's generation isn't a
# believable sample of the model's real workload -- see the
# conversation that motivated this script for the full reasoning).
#
# Same parsing posture as `analyze_breakdown.py`: the plain generated
# text (stdout) and the JSON trace lines (stderr) land in the same
# file with no guaranteed newline between them, so this greps for the
# one diagnostic message and pulls fields out of a bounded window
# after it by regex, rather than trying to parse each line as strict
# JSON.
WINDOW = 400_000  # expert_pick_counts can be a long CSV string on a model with many layers/experts


def parse_log(path):
    with open(path, "r", errors="replace") as f:
        text = f.read()
    m = re.search(r'"message":"expert pick diagnostic \(issue #161\)"', text)
    if not m:
        return None
    # Same convention as `analyze_breakdown.py`'s own `forward_batch
    # breakdown` parsing: this project's tracing JSON format always
    # puts "message" first inside "fields", then every field passed to
    # the `tracing::info!` call, in call order -- so the fields this
    # diagnostic line carries are found *after* the message, not before.
    window = text[m.end():m.end() + WINDOW]
    total_m = re.search(r'"total_picks":(\d+)', window)
    distinct_m = re.search(r'"distinct_pairs":(\d+)', window)
    csv_m = re.search(r'"expert_pick_counts":"([^"]*)"', window)
    if not csv_m:
        return None
    counts = defaultdict(int)
    for entry in csv_m.group(1).split(","):
        if not entry:
            continue
        key, n = entry.split("=")
        layer_s, expert_s = key.split(":")
        counts[(int(layer_s), int(expert_s))] = int(n)
    return {
        "total_picks": int(total_m.group(1)) if total_m else sum(counts.values()),
        "distinct_pairs": int(distinct_m.group(1)) if distinct_m else len(counts),
        "counts": counts,
    }


def gini(values):
    # Standard discrete Gini coefficient over non-negative counts: 0 =
    # perfectly uniform, close to 1 = almost all picks going to one
    # expert. Computed from the sorted values directly (n small enough
    # here -- at most a few hundred experts per layer -- that an O(n^2)
    # formula is simpler to read than the O(n log n) one and not worth
    # optimizing away).
    n = len(values)
    if n == 0 or sum(values) == 0:
        return 0.0
    sorted_vals = sorted(values)
    cum = 0
    for i, v in enumerate(sorted_vals):
        cum += (2 * (i + 1) - n - 1) * v
    return cum / (n * sum(sorted_vals))


def top_k_share(values, k):
    total = sum(values)
    if total == 0:
        return 0.0
    return sum(sorted(values, reverse=True)[:k]) / total


def report_one(label, counts):
    by_layer = defaultdict(dict)
    for (layer, expert), n in counts.items():
        by_layer[layer][expert] = n

    print(f"== {label} ==")
    total_picks = sum(counts.values())
    distinct = len(counts)
    print(f"total_picks={total_picks}  distinct (layer,expert) pairs touched={distinct}  layers touched={len(by_layer)}")
    if total_picks == 0:
        print("(no picks recorded)")
        return

    print(f'{"layer":>6}  {"experts_seen":>12}  {"top1_share":>10}  {"top3_share":>10}  {"gini":>6}')
    layer_top1, layer_top3, layer_gini = [], [], []
    for layer in sorted(by_layer):
        vals = list(by_layer[layer].values())
        t1, t3, g = top_k_share(vals, 1), top_k_share(vals, 3), gini(vals)
        layer_top1.append(t1)
        layer_top3.append(t3)
        layer_gini.append(g)
        print(f"{layer:>6}  {len(vals):>12}  {t1:>10.1%}  {t3:>10.1%}  {g:>6.2f}")

    n = len(layer_top1)
    print("")
    print(f"Across {n} MoE layers: top1_share min/median/max = {min(layer_top1):.1%}/{sorted(layer_top1)[n//2]:.1%}/{max(layer_top1):.1%}")
    print(f"Across {n} MoE layers: top3_share min/median/max = {min(layer_top3):.1%}/{sorted(layer_top3)[n//2]:.1%}/{max(layer_top3):.1%}")
    print(f"Across {n} MoE layers: gini       min/median/max = {min(layer_gini):.2f}/{sorted(layer_gini)[n//2]:.2f}/{max(layer_gini):.2f}")
    print("")


def main():
    paths = sys.argv[1:]
    if not paths:
        print("usage: analyze_expert_picks.py <log1> [log2 ...]")
        sys.exit(1)

    merged = defaultdict(int)
    per_run = {}
    for path in paths:
        parsed = parse_log(path)
        if parsed is None:
            print(f"(no expert-pick diagnostic line found in {path} -- skipping)")
            continue
        per_run[path] = parsed["counts"]
        for k, v in parsed["counts"].items():
            merged[k] += v

    if not per_run:
        print("No usable logs -- nothing to report.")
        sys.exit(0)

    for path, counts in per_run.items():
        report_one(path, counts)

    print("#" * 70)
    report_one(f"MERGED across all {len(per_run)} prompts", merged)

    # The question this whole diagnostic exists to answer (see this
    # script's own module comment): is there enough skew for a
    # frequency-aware eviction policy to exploit? A rough, explicit
    # read instead of leaving the numbers to speak for themselves --
    # still a judgment call for whoever reads this, not a verdict.
    by_layer = defaultdict(dict)
    for (layer, expert), n in merged.items():
        by_layer[layer][expert] = n
    top3_shares = [top_k_share(list(v.values()), 3) for v in by_layer.values()]
    if top3_shares:
        n = len(top3_shares)
        median_top3 = sorted(top3_shares)[n // 2]
        print("")
        print(f"Merged median per-layer top3_share across prompts: {median_top3:.1%}")
        if median_top3 > 0.40:
            print("-> Meaningful skew: a handful of experts dominate selection even across varied prompts.")
            print("   Worth prototyping a frequency-aware (GDSF-style) eviction score for issue #161.")
        else:
            print("-> Selection looks close to uniform across these prompts' experts.")
            print("   A frequency-aware eviction policy likely has little room to beat plain LRU here;")
            print("   consider closing #161 as 'measured, not worth it' rather than implementing it.")


if __name__ == "__main__":
    main()
