"""Recompute the research trail on a CPU. No weights or network access required."""
import csv
import itertools
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def load(name, n):
    with (ROOT / f"{name}.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != n:
        raise ValueError(name)
    return rows


def metric(rows, key):
    values = np.array([float(x[key]) for x in rows])
    if not np.isfinite(values).all():
        raise ValueError(key)
    return values


def interval(values, strata, seed=291, reps=10000):
    """Paired mean. Resample rows inside each exposure stratum."""
    rng = np.random.default_rng(seed)
    sums = np.zeros(reps)
    for level in np.unique(strata):
        v = values[strata == level]
        for a in range(0, reps, 100):
            ix = rng.integers(0, len(v), (min(100, reps - a), len(v)), dtype=np.int32)
            sums[a:a+len(ix)] += v[ix].sum(axis=1)
    return np.percentile(sums / len(values), [2.5, 97.5])


def training():
    for r in load("history/pilot", 4):
        print("pilot", r["arm"], r["peak_lr"], "KL", round(float(r["kl_before"]), 6),
              "->", round(float(r["kl_after"]), 6))
    trace = load("results/kd_steps", 64)
    for arm in ("pure", "mixed"):
        seq = [r for r in trace if r["arm"] == arm]
        if not np.array_equal(metric(seq, "step"), np.arange(1, 33)):
            raise ValueError("step sequence")
        print(arm, "step seconds", round(metric(seq, "seconds").sum(), 3),
              "peak allocated/reserved GiB", metric(seq, "peak_alloc_GiB").max(),
              metric(seq, "peak_reserved_GiB").max())
    rows = load("history/distributions", 999)
    n = metric(rows, "body_tokens")
    a, b = [metric(rows, k) for k in ("pure_kl", "mixed_kl")]
    print("body positions", int(sum(n)), "lower KL, pure", int(sum(a < b)))
    print("token means", np.round([np.average(z, weights=n) for z in (a, b)], 6))
    print("case means", np.round([a.mean(), b.mean()], 6), "mixed - pure interval",
          interval(b - a, metric(rows, "sft_seen")).round(6))
    c = load("history/complex", 137)
    for name, tags in (("single", {"context", "facts", "requests"}),
                       ("fixed", {"fixed"}), ("shortened", {"shortened"}), ("rolling", {"rolling"})):
        subset = [r for r in c if r["task"] in tags]
        print(name, len(subset), "complete/wrong teacher, pure, mixed",
              [tuple(sum(r[k] == grade for r in subset) for grade in ("complete", "wrong"))
               for k in ("teacher", "pure", "mixed")])


def recovery():
    rows = load("history/q3_first", 24)
    print("24-prompt replay, Q3 worse", int(sum(metric(rows, "q3_nll") > metric(rows, "bf16_nll"))))
    steps = load("history/repair_steps", 112)
    print("Q3 LoRA training examples", int(metric(steps, "rows").sum()))
    dev = load("history/repair_dev", 64)
    a, b = metric(dev, "q3"), metric(dev, "repaired")
    print("fixed prefix development, Q3/LoRA", np.round([a.mean(), b.mean()], 6),
          "reduced", int(sum(b < a)))
    small = load("history/repair192", 192)
    print("other sample, 192 usable", [sum(r[k] in "EGP" for r in small)
                                        for k in ("q3", "repaired")])
    for panel, models in (("q3_review", ("bf16", "q3")),
                          ("repair", ("teacher", "bf16", "q3", "repaired"))):
        rows = load("history/" + panel, 1000)
        print(panel, "excellent / good+ / usable / hard / hard or substantial miss / mind / speech")
        for k in models:
            print(k, [sum(r[k] in signs for r in rows)
                      for signs in ("E", "EG", "EGP", "SMF", "SMFB", "M", "S")])
        first, second = models[-2:]
        gains = np.array([int(r[second] in "EG") - int(r[first] in "EG") for r in rows])
        print(second, "minus", first, "good+ pp", round(gains.mean() * 100, 3),
              "audit interval", interval(gains * 100, metric(rows, "sft_seen")).round(2))
    rows = load("history/budget290", 196)
    for size in ("15", "102"):
        a, b = [metric(rows, key + size) for key in ("fixed", "redistributed")]
        print("budget", size, np.round([a.mean(), b.mean()], 6), "fixed - redistributed",
              interval(a - b, metric(rows, "sft_seen")).round(6))


def choose():
    rows = load("history/calibration", 128)
    costs = load("results/ablation", 8)
    base = metric(rows, "q3")
    groups = {}
    for r in costs:
        k = r["group"]
        delta = (base - metric(rows, k)).mean()
        if not math.isclose(delta, float(r["delta"]), abs_tol=1e-8):
            raise ValueError(k)
        groups[k] = (float(r["extra_MiB"]), delta)
    print("calibration positions", int(metric(rows, "body_tokens").sum()))
    plans = []
    for cap in (256, 768, 1536, 4096):
        options = []
        for n in range(len(groups) + 1):
            for subset in itertools.combinations(groups, n):
                size = sum(groups[k][0] for k in subset)
                gain = sum(groups[k][1] for k in subset)
                if size <= cap:
                    options.append((gain, -size, subset))
        gain, negative, plan = max(options)
        if plan not in plans:
            plans.append(plan)
        k = ("tier1", "tier2", "mix")[plans.index(plan)]
        replay = (base - metric(rows, k)).mean()
        print(cap, round(-negative, 3), plan, "additive vs measured", np.round([gain, replay], 6))
    if len(plans) != 3 or len(plans[-1]) != 7:
        raise ValueError("unexpected number of candidates")
    extra = base - metric(rows, "down0")
    print("separate down0 check, 255 MiB", round(extra.mean(), 6),
          interval(extra, metric(rows, "sft_seen")).round(6))
    selected = load("results/replay", 196)
    kept = "q3_nll"
    for stage in ("tier1_nll", "tier2_nll", "mix_nll"):
        gain = metric(selected, kept) - metric(selected, stage)
        if interval(gain, metric(selected, "sft_seen"))[0] > 0:
            kept = stage
    print("selected with independently resampled intervals", kept)


def speed():
    all_times = load("history/paired_time", 224)
    for group in ("diagnostic", "long"):
        subset = [r for r in all_times if r["panel"] == group]
        print(group, "n", len(subset), "hard Q3 / Mix", [sum(r[k] in "SMF" for r in subset)
                                                        for k in ("q3", "mix")])
    regular = [r for r in all_times if r["panel"] in ("selected", "additional")]
    matched = [r for r in regular if r["batch_first"] == "0"
               and abs(int(r["q3_out"]) - int(r["mix_out"])) <= 5]
    for subset in (regular, matched):
        difference = metric(subset, "mix_s") - metric(subset, "q3_s")
        print("timing n", len(subset), "median paired difference in ms",
              round(float(np.median(difference)) * 1000, 2),
              "faster with Mix", int(sum(difference < 0)))
    rows = load("history/resident", 61)
    for group in ("cold", "repeat", "ordinary", "long", "pad"):
        subset = [r for r in rows if r["group"] == group]
        sizes = sorted({r["input"] for r in subset}, key=int) if group == "pad" else [None]
        for size in sizes:
            z = [r for r in subset if not size or r["input"] == size]
            print(group, "n", len(z), "median input / output / first / complete",
                  [round(float(np.median(metric(z, k))), 4) for k in ("input", "output", "first_s", "total_s")])


if __name__ == "__main__":
    training()
    recovery()
    choose()
    speed()
