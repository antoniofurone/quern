import re, sys

# gpt-oss variant of qwen3_moe_profile_single_token_decode.sh's own
# analyze_breakdown.py -- same parsing approach (every "forward_batch
# breakdown" occurrence, fields pulled by regex out of a bounded window
# right after it, not a strict JSON parse, since stdout/stderr interleave
# in the same log file with no guaranteed newline between them), but a
# different field set: gpt-oss's forward_batch splits what qwen3.rs
# calls one `moe_ms` into three (`mlp_norm_ms`/`router_ms`/`experts_ms`),
# and has no dense-FFN branch at all (every gpt-oss layer is MoE).
log_path = sys.argv[1]
with open(log_path, "r", errors="replace") as f:
    text = f.read()

PER_CALL_FIELDS = [
    "total_tn", "embed_ms", "attn_ms", "mlp_norm_ms", "router_ms", "experts_ms", "lm_head_ms",
    "embed_gpu_miss", "embed_gpu_miss_bytes", "embed_ram_miss", "embed_ram_miss_bytes",
    "attn_gpu_miss", "attn_gpu_miss_bytes", "attn_ram_miss", "attn_ram_miss_bytes",
    "mlp_norm_gpu_miss", "mlp_norm_gpu_miss_bytes", "mlp_norm_ram_miss", "mlp_norm_ram_miss_bytes",
    "router_gpu_miss", "router_gpu_miss_bytes", "router_ram_miss", "router_ram_miss_bytes",
    "experts_gpu_miss", "experts_gpu_miss_bytes", "experts_ram_miss", "experts_ram_miss_bytes",
    "lm_head_gpu_miss", "lm_head_gpu_miss_bytes", "lm_head_ram_miss", "lm_head_ram_miss_bytes",
]
CUMULATIVE_FIELDS = [
    "gpu_cache_hits", "gpu_cache_misses", "gpu_cache_miss_bytes",
    "ram_cache_hits", "ram_cache_misses", "ram_cache_miss_bytes",
    "gpu_upload_ns", "gpu_gemm_ns", "gpu_dtoh_ns", "gpu_convert_ns", "gpu_prep_ns",
    # Issue #134's direct-BF16 GEMM path: host-side f32->bf16 narrowing
    # of the activation, 0 unless QUERN_GPT_OSS_BF16_NATIVE_GEMM was
    # set -- added to FIELD_RE's own extraction list here, not just to
    # the GPU-time-split print block below, after a first run showed it
    # always reading back as 0 even on a run where the raw JSON log
    # lines clearly had it growing: the print block's own `.get(...)`
    # call silently defaults to 0 for any field that was never captured
    # into a record in the first place.
    "gpu_bf16_native_narrow_ns",
    # Issue #134 point 3 step 2's real MXFP4 GPU kernel: counts only
    # successful GpuMatmul::matmul_wt_batched_cached_mxfp4_native
    # calls (see that counter's own doc comment) -- the positive
    # evidence that the kernel path actually ran, since a fallback
    # warning's absence in the log alone doesn't prove it (a user
    # review, 2027-01-02, caught that gap). 0 unless
    # QUERN_GPT_OSS_MXFP4_NATIVE_KERNEL was set.
    "gpu_mxfp4_native_kernel_calls",
    "ram_decode_ns", "ram_lock_ns",
    # Only nonzero when QUERN_GPT_OSS_MOE_KEY_DIAG was set for this run
    # (issue #134's own MoeKeyDiag) -- classifies each GPU-cache miss
    # the MoE dispatch sees into cold (first touch of this logical
    # expert ever), cross_layout (this expert was already loaded, just
    # under the other layout's own key -- the prefill/decode double-
    # copy a future layout-unification fix would address) or eviction
    # (this exact key was loaded before and has since been pushed out).
    "moe_cold_misses", "moe_cold_miss_bytes",
    "moe_cross_layout_misses", "moe_cross_layout_miss_bytes",
    "moe_eviction_misses", "moe_eviction_miss_bytes",
    # Also only nonzero under QUERN_GPT_OSS_MOE_KEY_DIAG -- the same
    # diagnostic's locality follow-up (issue #134, after the
    # cross_layout fix landed): moe_total_picks/moe_reused_from_prev_step
    # are additive per decode step like the fields above, but
    # moe_distinct_experts_touched/moe_max_expert_picks are already-
    # cumulative snapshots (a set size and a running max) -- read as an
    # absolute value off the final record, not a delta, see this
    # script's own locality print block below.
    "moe_total_picks", "moe_reused_from_prev_step",
    "moe_distinct_experts_touched", "moe_max_expert_picks",
    # Always-on (unlike the MoeKeyDiag fields above): CPU-only-path
    # counterpart to gpu_prep_ns, see GptOssModel::cpu_moe_decode_ns's
    # own doc comment -- both stay 0 for the lifetime of a --gpu run.
    "cpu_moe_decode_ns", "cpu_moe_matmul_ns",
    # Per-thread (RUSAGE_THREAD) minor/major page-fault deltas across
    # the same tensor_row calls cpu_moe_decode_ns times -- separates
    # real disk I/O (major) from in-memory BF16->F32 conversion that
    # merely touched an already-resident page (minor).
    "cpu_moe_decode_minflt", "cpu_moe_decode_majflt",
    # Snapshot, not additive (GpuMatmul::weight_cache_bf16_budget_bytes
    # -- see its own doc comment): read the last record's own value as
    # an absolute figure, never subtract between records.
    "gpu_cache_bf16_budget_bytes",
]
FIELD_RE = {name: re.compile(rf'"{name}":(-?[\d.]+)') for name in PER_CALL_FIELDS + CUMULATIVE_FIELDS}
# moe_trace_delta is a string field (MoeKeyDiag::trace_delta_str), not
# numeric -- its own regex, and a much wider WINDOW than the numeric
# fields need: at up to ~192 record() calls per decode step (4 experts
# x 2 projections x 24 layers), each trace entry ~40-50 chars, a single
# busy step's own delta can run well past the original 1600-char window
# this script used before this field existed, which would silently cut
# off whatever field happened to be declared after it in the same
# tracing::debug! call (gpu_cache_bf16_budget_bytes).
TRACE_DELTA_RE = re.compile(r'"moe_trace_delta":"([^"]*)"')
WINDOW = 65536

records = []
for m in re.finditer(r'"message":"gpt-oss forward_batch breakdown"', text):
    window = text[m.end():m.end() + WINDOW]
    fields = {}
    for name, rx in FIELD_RE.items():
        fm = rx.search(window)
        if fm:
            val = fm.group(1)
            fields[name] = float(val) if "." in val else int(val)
    tm = TRACE_DELTA_RE.search(window)
    fields["moe_trace_delta"] = tm.group(1) if tm else ""
    if "total_tn" in fields and "attn_ms" in fields and "experts_ms" in fields:
        records.append(fields)

if not records:
    print("No 'gpt-oss forward_batch breakdown' lines found -- nothing to report.")
    sys.exit(0)

# First record is the prompt's own prefill (total_tn > 1); every one
# after it is a single-token decode step (total_tn == 1).
prefill, decode = records[0], records[1:]
if not decode:
    print("Only a prefill record found -- no decode steps to report.")
    sys.exit(0)

n = len(decode)


def cumulative_delta(rec, prev, name):
    if name in rec and name in prev:
        return rec[name] - prev[name]
    return None


print(f"n={n} decode steps")
print("")
header = ("step", "attn_ms", "mlp_norm_ms", "router_ms", "experts_ms", "embed_ms", "lm_head_ms", "gpu_gemm_ns", "gpu_dtoh_ns", "gpu_miss", "ram_miss")
print("  ".join(f"{h:>12}" for h in header))
prev = prefill
for i, rec in enumerate(decode, start=1):
    gpu_gemm_d = cumulative_delta(rec, prev, "gpu_gemm_ns")
    gpu_dtoh_d = cumulative_delta(rec, prev, "gpu_dtoh_ns")
    gpu_miss_d = cumulative_delta(rec, prev, "gpu_cache_misses")
    ram_miss_d = cumulative_delta(rec, prev, "ram_cache_misses")
    row = (
        i, f'{rec["attn_ms"]:.2f}', f'{rec["mlp_norm_ms"]:.3f}', f'{rec["router_ms"]:.3f}', f'{rec["experts_ms"]:.2f}',
        f'{rec["embed_ms"]:.3f}', f'{rec["lm_head_ms"]:.2f}',
        gpu_gemm_d if gpu_gemm_d is not None else "-",
        gpu_dtoh_d if gpu_dtoh_d is not None else "-",
        gpu_miss_d if gpu_miss_d is not None else "-",
        ram_miss_d if ram_miss_d is not None else "-",
    )
    print("  ".join(f"{str(v):>12}" for v in row))
    prev = rec
print("")

# Steady-state aggregate: skip up to 3 cold-cache warm-up steps, same
# convention as qwen3's own analyzer.
warmup = min(3, max(0, n - 1))
steady = decode[warmup:]
if not steady:
    steady = decode
m = len(steady)
avg_attn = sum(r["attn_ms"] for r in steady) / m
avg_mlp_norm = sum(r["mlp_norm_ms"] for r in steady) / m
avg_router = sum(r["router_ms"] for r in steady) / m
avg_experts = sum(r["experts_ms"] for r in steady) / m
avg_embed = sum(r["embed_ms"] for r in steady) / m
avg_lm_head = sum(r["lm_head_ms"] for r in steady) / m
total_ms = avg_attn + avg_mlp_norm + avg_router + avg_experts + avg_embed + avg_lm_head
print(f"Steady-state average over the last {m} of {n} decode steps (first {warmup} skipped as cold-cache warm-up):")
print(f"  embed_ms={avg_embed:.3f}  attn_ms={avg_attn:.2f}  mlp_norm_ms={avg_mlp_norm:.3f}  router_ms={avg_router:.3f}  experts_ms={avg_experts:.2f}  lm_head_ms={avg_lm_head:.2f}  (sum={total_ms:.2f})")
if total_ms > 0:
    print(f"  share: embed={100*avg_embed/total_ms:.1f}%  attn={100*avg_attn/total_ms:.1f}%  mlp_norm={100*avg_mlp_norm/total_ms:.1f}%  router={100*avg_router/total_ms:.1f}%  experts={100*avg_experts/total_ms:.1f}%  lm_head={100*avg_lm_head/total_ms:.1f}%")

print("")
print(f"Per-category cache misses, summed over the same {m} steady-state steps:")
print(f'{"category":>10}  {"gpu_miss":>10}  {"gpu_MB":>10}  {"ram_miss":>10}  {"ram_MB":>10}')
for cat in ("embed", "attn", "mlp_norm", "router", "experts", "lm_head"):
    gm = sum(r.get(f"{cat}_gpu_miss", 0) for r in steady)
    gb = sum(r.get(f"{cat}_gpu_miss_bytes", 0) for r in steady)
    rm = sum(r.get(f"{cat}_ram_miss", 0) for r in steady)
    rb = sum(r.get(f"{cat}_ram_miss_bytes", 0) for r in steady)
    print(f"{cat:>10}  {gm:>10}  {gb/1e6:>10.1f}  {rm:>10}  {rb/1e6:>10.1f}")

# Issue #134's point-2 follow-up: "how slow does the GPU path stay once
# it isn't loading weights at all" can't be answered from the steady-
# state aggregate above alone, since that window is chosen specifically
# to *exclude* the early cold-miss steps it also needs to compare
# against -- this re-walks every decode step (prefill excluded, same as
# the per-step table above), buckets each one by whether *that step's
# own* gpu_cache_misses delta was 0, and averages each bucket
# separately. A miss-step's own gpu_upload_ns is expected to dominate;
# a no-miss step's shouldn't have any (nothing to upload), so whatever
# it still spends on gemm/dtoh/convert/prep/narrow is the real per-
# token GPU-compute floor this fix (and any future one) is actually
# narrowing.
if "gpu_upload_ns" in decode[-1] and "gpu_upload_ns" in prefill:
    print("")
    print(f"Per-step miss/no-miss split over all {n} decode steps (not just the steady-state window above -- the comparison needs both groups present):")
    miss_steps, nomiss_steps = [], []
    step_prev = prefill
    timer_fields = ("gpu_upload_ns", "gpu_gemm_ns", "gpu_dtoh_ns", "gpu_convert_ns", "gpu_prep_ns", "gpu_bf16_native_narrow_ns")
    for rec in decode:
        miss_d = cumulative_delta(rec, step_prev, "gpu_cache_misses") or 0
        entry = {"experts_ms": rec["experts_ms"]}
        for f in timer_fields:
            d = cumulative_delta(rec, step_prev, f)
            entry[f] = d if d is not None else 0
        (miss_steps if miss_d > 0 else nomiss_steps).append(entry)
        step_prev = rec

    def avg_group(group, label):
        if not group:
            print(f"  {label}: 0 steps")
            return
        gn = len(group)
        avg_experts = sum(g["experts_ms"] for g in group) / gn
        avgs = {f: sum(g[f] for g in group) / gn / 1e6 for f in timer_fields}
        print(
            f"  {label}: n={gn:<3}  avg_experts_ms={avg_experts:7.3f}  "
            f"avg_upload_ms={avgs['gpu_upload_ns']:7.3f}  avg_gemm_ms={avgs['gpu_gemm_ns']:6.3f}  "
            f"avg_dtoh_ms={avgs['gpu_dtoh_ns']:7.3f}  avg_convert_ms={avgs['gpu_convert_ns']:6.3f}  "
            f"avg_prep_ms={avgs['gpu_prep_ns']:6.3f}  avg_narrow_ms={avgs['gpu_bf16_native_narrow_ns']:6.3f}"
        )

    avg_group(miss_steps, "miss-steps   ")
    avg_group(nomiss_steps, "no-miss-steps")

if "gpu_upload_ns" in decode[-1] and "gpu_upload_ns" in prefill:
    steady_prev = decode[warmup - 1] if warmup > 0 else prefill
    upload_ns = decode[-1]["gpu_upload_ns"] - steady_prev["gpu_upload_ns"]
    gemm_ns = decode[-1]["gpu_gemm_ns"] - steady_prev["gpu_gemm_ns"]
    dtoh_ns = decode[-1]["gpu_dtoh_ns"] - steady_prev["gpu_dtoh_ns"]
    convert_ns = decode[-1].get("gpu_convert_ns", 0) - steady_prev.get("gpu_convert_ns", 0)
    prep_ns = decode[-1].get("gpu_prep_ns", 0) - steady_prev.get("gpu_prep_ns", 0)
    # Issue #134's direct-BF16 GEMM path (QUERN_GPT_OSS_BF16_NATIVE_GEMM):
    # host-side f32->bf16 narrowing of the activation, the one cost that
    # path pays that the widen-based path above never does -- it skips
    # `convert_ns` (no device-side widen kernel runs at all) but adds
    # this instead. `.get(...)` with a 0 default: absent entirely on a
    # run where that env var wasn't set, same posture as `convert_ns`/
    # `prep_ns` on an older log that predates them.
    narrow_ns = decode[-1].get("gpu_bf16_native_narrow_ns", 0) - steady_prev.get("gpu_bf16_native_narrow_ns", 0)
    total_ns = upload_ns + gemm_ns + dtoh_ns + convert_ns + prep_ns + narrow_ns
    # IMPORTANT: this "share" is a share of these five *measured* timers
    # only, not of wall-clock `experts_ms` (or whichever category these
    # GPU calls happened inside) -- cuBLAS dispatches asynchronously, so
    # `gemm_ns` is launch overhead, and the four non-`prep_ns` timers
    # together can legitimately sum to far less than `experts_ms` itself
    # (see `prep_ns`'s own doc comment in `gpu.rs`: on an RTX 4090 run
    # that first motivated adding it, these five summed to ~455ms of a
    # measured ~2187ms `experts_ms` average -- i.e. ~79% of that
    # category's own wall-clock time was *not* covered by any of these
    # counters until `prep_ns` was added specifically to close that gap).
    # Compare each of these against the category's own `_ms` average
    # above, not just against each other, to see the real uncovered
    # remainder if any.
    print("")
    print(f"GPU time split over the {m} steady-state steps, as a share of these 6 measured timers only -- NOT of real wall-clock category time, see this script's own comment just above (upload_ns is cache-miss uploads only; gemm_ns is launch overhead, not kernel time; convert_ns is the BF16->F32 widen kernel; prep_ns is the caller's own bf16/int8 closure call on a miss, e.g. gpt-oss's CPU-side expert-weight transpose; narrow_ns is the direct-BF16 path's own host-side f32->bf16 activation narrowing, 0 unless QUERN_GPT_OSS_BF16_NATIVE_GEMM was set):")
    print(f"  upload={upload_ns/1e6:.2f}ms  gemm={gemm_ns/1e6:.2f}ms  convert={convert_ns/1e6:.2f}ms  dtoh(includes device compute)={dtoh_ns/1e6:.2f}ms  prep={prep_ns/1e6:.2f}ms  narrow={narrow_ns/1e6:.2f}ms  (sum={total_ns/1e6:.2f}ms)")
    if total_ns > 0:
        print(f"  share of measured: upload={100*upload_ns/total_ns:.1f}%  gemm={100*gemm_ns/total_ns:.1f}%  convert={100*convert_ns/total_ns:.1f}%  dtoh={100*dtoh_ns/total_ns:.1f}%  prep={100*prep_ns/total_ns:.1f}%  narrow={100*narrow_ns/total_ns:.1f}%")

if "ram_decode_ns" in decode[-1] and "ram_decode_ns" in prefill:
    steady_prev = decode[warmup - 1] if warmup > 0 else prefill
    decode_ns = decode[-1]["ram_decode_ns"] - steady_prev["ram_decode_ns"]
    lock_ns = decode[-1]["ram_lock_ns"] - steady_prev["ram_lock_ns"]
    print("")
    print(f"Host-RAM decode-cache time split over the {m} steady-state steps (decode_ns is BF16->F32 conversion on a miss; lock_ns is every Mutex acquisition on this cache, hit or miss, including the O(n) LRU-eviction scan):")
    print(f"  decode={decode_ns/1e6:.2f}ms  lock={lock_ns/1e6:.2f}ms")

if "cpu_moe_decode_ns" in decode[-1] and "cpu_moe_decode_ns" in prefill:
    steady_prev = decode[warmup - 1] if warmup > 0 else prefill
    cpu_decode_ns = decode[-1]["cpu_moe_decode_ns"] - steady_prev["cpu_moe_decode_ns"]
    cpu_matmul_ns = decode[-1]["cpu_moe_matmul_ns"] - steady_prev["cpu_moe_matmul_ns"]
    cpu_total_ns = cpu_decode_ns + cpu_matmul_ns
    print("")
    print(f"expert_mlp's CPU-only-path time split over the {m} steady-state steps (0/0 on a --gpu run -- this branch is never reached then; decode_ns is tensor_row's own uncached BF16->F32 widen of this expert's whole row, matmul_ns is ops::matmul itself):")
    print(f"  decode={cpu_decode_ns/1e6:.2f}ms  matmul={cpu_matmul_ns/1e6:.2f}ms  (sum={cpu_total_ns/1e6:.2f}ms)")
    if cpu_total_ns > 0:
        print(f"  share: decode={100*cpu_decode_ns/cpu_total_ns:.1f}%  matmul={100*cpu_matmul_ns/cpu_total_ns:.1f}%")
    minflt = decode[-1].get("cpu_moe_decode_minflt", 0) - steady_prev.get("cpu_moe_decode_minflt", 0)
    majflt = decode[-1].get("cpu_moe_decode_majflt", 0) - steady_prev.get("cpu_moe_decode_majflt", 0)
    print(f"  page faults during that decode_ns window: minor(already in page cache)={minflt}  major(real disk read)={majflt} -- RUSAGE_THREAD, this thread only")

if "gpu_cache_hits" in decode[-1] and "gpu_cache_hits" in prefill:
    hits = decode[-1]["gpu_cache_hits"] - prefill["gpu_cache_hits"]
    misses = decode[-1]["gpu_cache_misses"] - prefill["gpu_cache_misses"]
    miss_bytes = decode[-1]["gpu_cache_miss_bytes"] - prefill["gpu_cache_miss_bytes"]
    total = hits + misses
    hit_rate = 100 * hits / total if total else float("nan")
    print("")
    print(f"GPU weight cache over all {n} decode steps (cumulative, not just steady-state): hits={hits} misses={misses} hit_rate={hit_rate:.1f}% miss_bytes={miss_bytes} ({miss_bytes / 1e6:.1f} MB decoded+uploaded on misses)")
else:
    print("No GPU cache stats in the log (not built with --features gpu, or GPU inactive).")

if "gpu_mxfp4_native_kernel_calls" in decode[-1]:
    calls = decode[-1]["gpu_mxfp4_native_kernel_calls"]
    print(f"MXFP4-native kernel calls (cumulative, positive evidence the kernel path ran, not just a fallback warning's absence): {calls}")

if "ram_cache_hits" in decode[-1] and "ram_cache_hits" in prefill:
    hits = decode[-1]["ram_cache_hits"] - prefill["ram_cache_hits"]
    misses = decode[-1]["ram_cache_misses"] - prefill["ram_cache_misses"]
    miss_bytes = decode[-1]["ram_cache_miss_bytes"] - prefill["ram_cache_miss_bytes"]
    total = hits + misses
    hit_rate = 100 * hits / total if total else float("nan")
    print(f"Host-RAM weight cache over all {n} decode steps (cumulative): hits={hits} misses={misses} hit_rate={hit_rate:.1f}% miss_bytes={miss_bytes} ({miss_bytes / 1e6:.1f} MB decoded on misses)")

if "moe_cold_misses" in decode[-1] and "moe_cold_misses" in prefill:
    cold = decode[-1]["moe_cold_misses"] - prefill["moe_cold_misses"]
    cold_bytes = decode[-1]["moe_cold_miss_bytes"] - prefill["moe_cold_miss_bytes"]
    cross = decode[-1]["moe_cross_layout_misses"] - prefill["moe_cross_layout_misses"]
    cross_bytes = decode[-1]["moe_cross_layout_miss_bytes"] - prefill["moe_cross_layout_miss_bytes"]
    evict = decode[-1]["moe_eviction_misses"] - prefill["moe_eviction_misses"]
    evict_bytes = decode[-1]["moe_eviction_miss_bytes"] - prefill["moe_eviction_miss_bytes"]
    total = cold + cross + evict
    print("")
    print(f"MoE GPU-cache-miss classification over all {n} decode steps (cumulative; all zero if QUERN_GPT_OSS_MOE_KEY_DIAG wasn't set for this run -- off by default):")
    if total:
        print(f"  cold={cold} ({100*cold/total:.1f}%, {cold_bytes/1e6:.1f} MB) -- first-ever touch of this expert, any layout")
        print(f"  cross_layout={cross} ({100*cross/total:.1f}%, {cross_bytes/1e6:.1f} MB) -- expert already loaded under the other layout's key")
        print(f"  eviction={evict} ({100*evict/total:.1f}%, {evict_bytes/1e6:.1f} MB) -- this exact key was loaded before, pushed out since")

if "moe_total_picks" in decode[-1]:
    total_picks = decode[-1]["moe_total_picks"]
    reused = decode[-1].get("moe_reused_from_prev_step", 0)
    distinct = decode[-1].get("moe_distinct_experts_touched", 0)
    max_picks = decode[-1].get("moe_max_expert_picks", 0)
    print("")
    print(f"MoE expert-selection locality over all {n} decode steps (all zero if QUERN_GPT_OSS_MOE_KEY_DIAG wasn't set; answers whether a recency/frequency-aware cache policy could help, before touching eviction budget or policy):")
    if total_picks:
        print(f"  reused_from_prev_step={reused}/{total_picks} ({100*reused/total_picks:.1f}%) -- of each step's picks, how many were also picked by that same layer's immediately preceding step")
    print(f"  distinct_(layer,expert)_pairs_touched={distinct}  max_picks_for_a_single_pair={max_picks} -- concentration: how few pairs account for how many picks overall")

# Trace-based cache-policy simulation (issue #134's follow-up to the
# 46.1% step-to-step reuse figure above: that number shows locality
# exists, but not that a different eviction policy than plain LRU would
# actually turn more of it into real hits -- replay the real access
# sequence, in order, under a couple of policies at the *same* byte
# budget the real run used, and compare). Only meaningful for a --gpu
# run with QUERN_GPT_OSS_MOE_KEY_DIAG set -- every record's own
# moe_trace_delta is "" otherwise, so `trace` ends up empty below and
# this whole section is skipped.
trace = []
for rec in records:
    delta = rec.get("moe_trace_delta", "")
    if not delta:
        continue
    for entry in delta.split(";"):
        key, byte_len, hit = entry.rsplit(",", 2)
        trace.append((key, int(byte_len), hit == "1"))

if trace:
    budget = next((rec["gpu_cache_bf16_budget_bytes"] for rec in reversed(records) if rec.get("gpu_cache_bf16_budget_bytes", 0) > 0), 0)
    real_hits = sum(1 for _, _, hit in trace if hit)
    print("")
    print(f"Trace-based cache-policy simulation over all {len(trace)} recorded accesses (real hit_rate={100*real_hits/len(trace):.1f}%, budget={budget/1e6:.1f} MB from the run's own gpu_cache_bf16_budget_bytes):")

    def simulate_lru(trace, budget):
        order = []  # key, most-recently-used at the end
        sizes = {}
        used = 0
        hits = 0
        for key, byte_len, _real_hit in trace:
            if key in sizes:
                hits += 1
                order.remove(key)
                order.append(key)
                continue
            while used + byte_len > budget and order:
                evicted = order.pop(0)
                used -= sizes.pop(evicted)
            if byte_len <= budget:
                sizes[key] = byte_len
                used += byte_len
                order.append(key)
        return hits

    def simulate_lfu(trace, budget):
        freq = {}
        sizes = {}
        last_used = {}
        used = 0
        hits = 0
        clock = 0
        for key, byte_len, _real_hit in trace:
            clock += 1
            if key in sizes:
                hits += 1
                freq[key] += 1
                last_used[key] = clock
                continue
            while used + byte_len > budget and sizes:
                victim = min(sizes, key=lambda k: (freq[k], last_used[k]))
                used -= sizes.pop(victim)
                del freq[victim]
                del last_used[victim]
            if byte_len <= budget:
                sizes[key] = byte_len
                used += byte_len
                freq[key] = 1
                last_used[key] = clock
        return hits

    if budget > 0:
        lru_hits = simulate_lru(trace, budget)
        lfu_hits = simulate_lfu(trace, budget)
        print(f"  simulated LRU: {lru_hits}/{len(trace)} ({100*lru_hits/len(trace):.1f}%) -- sanity check against the real hit_rate above (the real cache evicts across this *and* two other, mostly-idle-for-gpt-oss caches sharing one combined budget, so an exact match isn't guaranteed)")
        print(f"  simulated LFU: {lfu_hits}/{len(trace)} ({100*lfu_hits/len(trace):.1f}%) -- same trace, same budget, frequency+recency eviction instead of pure recency")
        if lfu_hits > lru_hits:
            print(f"  -> LFU beats LRU by {lfu_hits - lru_hits} hits ({100*(lfu_hits-lru_hits)/len(trace):.1f} pp) on this real trace: a smarter policy would help, not just a bigger budget")
        elif lfu_hits < lru_hits:
            print(f"  -> LRU beats LFU by {lru_hits - lfu_hits} hits ({100*(lru_hits-lfu_hits)/len(trace):.1f} pp) on this real trace")
        else:
            print("  -> no difference between the two policies on this real trace")
    else:
        print("  (no nonzero gpu_cache_bf16_budget_bytes found in the log -- skipping the simulation)")

    # Reuse distance (stack distance): for each access after the first
    # to a given key, how many *distinct* other keys were accessed since
    # the previous access to this same key -- 0 means it was the very
    # last thing accessed (perfect temporal locality for this key), a
    # large number means something closer to uniform-random reuse.
    last_seen_at = {}
    distances = []
    distinct_seen = []  # distinct_seen[i] = number of distinct keys seen by access i (exclusive)
    seen_so_far = set()
    for i, (key, _byte_len, _hit) in enumerate(trace):
        distinct_seen.append(len(seen_so_far))
        seen_so_far.add(key)
        if key in last_seen_at:
            prev_i = last_seen_at[key]
            distances.append(distinct_seen[i] - distinct_seen[prev_i])
        last_seen_at[key] = i
    if distances:
        distances.sort()


        def pct(p):
            idx = min(len(distances) - 1, int(p * len(distances)))
            return distances[idx]

        buckets = [(0, 10), (10, 50), (50, 200), (200, None)]
        print(f"  reuse distance (distinct keys seen between two accesses of the same key), over {len(distances)} re-accesses: median={pct(0.5)}  p90={pct(0.9)}  max={distances[-1]}")
        for lo, hi in buckets:
            if hi is None:
                count = sum(1 for d in distances if d >= lo)
                label = f">={lo}"
            else:
                count = sum(1 for d in distances if lo <= d < hi)
                label = f"{lo}-{hi}"
            print(f"    distance {label}: {count} ({100*count/len(distances):.1f}%)")
