"""Recompute paired statistics from de-identified measurements. Requires NumPy."""
import csv
import math
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent / "results"


def read(name, count):
    with (BASE / f"{name}.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != count:
        raise ValueError(name)
    return rows


def replay():
    rows = read("replay", 196)
    seen, ref, q, a, b, m, qa, ma = np.array([list(x.values()) for x in rows], float).T
    numerator, denominator = q - m, q - ref
    rng = np.random.default_rng(291)
    draws = np.zeros((10000, 2))
    for level in (0, 1):
        sub = np.stack([numerator, denominator], axis=1)[seen == level]
        for start in range(0, 10000, 80):
            sel = rng.integers(0, len(sub), size=(80, len(sub)), dtype=np.int32)
            draws[start:start + 80] += sub[sel].sum(axis=1)
    ci = np.percentile(100 * draws[:, 0] / draws[:, 1], [2.5, 97.5])
    print("NLL (BF16, Q3, tiers 1, 2, Mix)", [round(float(x.mean()), 5) for x in (ref, q, a, b, m)])
    print(f"NLL gap recovered {100*numerator.mean()/denominator.mean():.2f}% | 95% CI {ci.round(2)}%")
    print(f"Top-1 vs BF16: {qa.mean():.2%} -> {ma.mean():.2%}, improved NLL {(q > m).sum()}/196")
    for prev, new in ((q, a), (a, b), (b, m)):
        rng = np.random.default_rng(290)
        gains = np.zeros(10000)
        for level in (0, 1):
            delta = (prev - new)[seen == level]
            idx = rng.integers(0, len(delta), size=(10000, len(delta)), dtype=np.int32)
            gains += delta[idx].sum(axis=1)
        print("NLL reduction", round(float((prev - new).mean()), 5),
              "95% CI", np.percentile(gains / len(rows), [2.5, 97.5]).round(5))


def paired(kind, first, second, n, seed):
    rows = read(kind, n)
    strata = {}
    for i, r in enumerate(rows):
        key = (int(r.get("additional", "0")), int(r["sft_seen"]))
        strata.setdefault(key, []).append(i)
    rng = np.random.default_rng(seed)
    if kind == "bf16_vs_mix":
        w = np.zeros((12000, n), np.int16)
        for key in sorted(strata):
            pos = strata[key]
            w[:, pos] = rng.multinomial(len(pos), [1 / len(pos)] * len(pos), size=12000)

        def samples(diff):
            return (w @ diff) / n
    else:
        groups = [strata[(0, 1)], strata[(0, 0)]] if n == 300 else list(strata.values())
        draws = np.concatenate([rng.choice(g, (30000 if n == 300 else 12000, len(g)))
                                for g in groups], axis=1).astype(np.int32)

        def samples(diff):
            return diff[draws].mean(axis=1)

    print(f"\n{first} / {second} | n={n} | differences in percentage points")
    for label, positive in (("excellent", "E"), ("good+", "EG"), ("usable", "EGP"), ("hard", "SMF")):
        x, y = (np.array([int(r[k] in positive) for r in rows], dtype=np.int16)
                for k in (first, second))
        diff = y - x
        plus, minus = int((diff > 0).sum()), int((diff < 0).sum())
        z = plus + minus
        p = min(1, 2 * sum(math.comb(z, j) for j in range(min(plus, minus) + 1)) / 2**z)
        ci = np.percentile(samples(diff) * 100, [2.5, 97.5])
        print(f"{label:10} {x.sum():3} -> {y.sum():3} | {diff.mean()*100:+.1f} "
              f"[{ci[0]:+.1f}, {ci[1]:+.1f}] | new {plus}, lost {minus}, exact p={p:.5f}")
        if (n == 300 and label == "excellent") or (n == 200 and label == "good+"):
            for key in (["sft_seen"] if n == 300 else ["additional", "sft_seen"]):
                for level in ("0", "1"):
                    mask = np.array([r[key] == level for r in rows])
                    print(f"    {key}={level}, n={mask.sum()}: {x[mask].sum()} -> {y[mask].sum()}")


def matched():
    rows = read("matched49", 49)
    rng = np.random.default_rng(1049)
    draws = np.concatenate([rng.choice([i for i, r in enumerate(rows) if r["additional"] == s],
                                       (20000, n)) for s, n in (("0", 26), ("1", 23))], axis=1)
    print("\n35B teacher vs deployed Mix291 | original scenarios only | n=49")
    for label, positive in (("good+", "EG"), ("usable", "EGP"), ("hard", "H"), ("excellent", "E"),
                            ("preference", None)):
        if positive is None:
            d = np.array([int(r["preference"]) for r in rows])
            x, y = d < 0, d > 0
        else:
            x, y = [np.array([int(r[k] in positive) for r in rows]) for k in ("teacher", "mix")]
            d = y - x
        win, loss = int((d > 0).sum()), int((d < 0).sum())
        n = win + loss
        p = min(1, 2 * sum(math.comb(n, j) for j in range(min(win, loss) + 1)) / 2**n)
        ci = np.percentile(d[draws].mean(axis=1) * 100, [2.5, 97.5])
        print(f"{label}: {x.sum()}/{y.sum()}, delta {100*d.mean():+.2f} pp "
              f"[{ci[0]:+.2f}, {ci[1]:+.2f}], discordant +{win}/-{loss}, exact p={p:.5f}")


def perf(model):
    all_rows = read("perf_" + model, 224)
    regular = [r for r in all_rows if r["regular"] == "1"]
    if len(regular) != 200:
        raise ValueError(model)
    print(f"\n{model} | regular n=200, peak over 224 requests")
    for key in ["input", "output", "ttft_s", "speech_s", "full_s", "decode_tps"]:
        values = [float(r[key]) for r in regular if r[key]]
        print(key, "median", float(np.median(values)), "n", len(values))
        if key == "full_s":
            print("full_s p95", float(np.percentile(values, 95)))
    for key in ["ws_mib", "private_mib", "card_mib"]:
        print(key, "max", max(float(r[key]) for r in all_rows))


if __name__ == "__main__":
    replay()
    paired("q3_vs_mix", "q3", "mix", 200, 2941239)
    paired("bf16_vs_mix", "bf16", "mix", 200, 2951201)
    paired("teacher_vs_student", "teacher", "pure", 300, 245)
    paired("teacher_vs_student", "teacher", "mixed", 300, 245)
    matched()
    for name in ("q3", "mix"):
        perf(name)
