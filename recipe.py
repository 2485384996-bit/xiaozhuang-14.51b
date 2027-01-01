"""Reference objective and matrix assignment, independent of private training data."""
import csv
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = ({"full6", "shared", "linout", "ab8"}, {"linqkv", "lingate"}, {"down1"})


def group(key):
    if key == "output.weight":
        return "head"
    if key == "token_embd.weight":
        return "embed"
    parts = key.split(".")
    if parts[0] != "blk" or parts[-1] != "weight":
        return "small"
    op, index = parts[2], int(parts[1])
    if op in ("ffn_up_shexp", "ffn_gate_shexp", "ffn_down_shexp"):
        return "shared"
    if op in ("attn_q", "attn_k", "attn_v", "attn_output"):
        return "full6"
    if op in ("ssm_alpha", "ssm_beta"):
        return "ab8"
    if op in ("ffn_up_exps", "ffn_gate_exps", "ffn_down_exps"):
        return op.split("_")[1] + str(int(index >= 20))
    return {"attn_gate": "lingate", "attn_qkv": "linqkv", "ssm_out": "linout"}.get(op, "small")


def precision(key, tier=3):
    if tier not in (0, 1, 2, 3):
        raise ValueError("tier must be 0..3")
    name = group(key)
    if name in ("head", "small"):
        return "Q6_K" if name == "head" else "F32"
    if name not in set().union(*STAGES[:tier]):
        return "Q3_K"
    return {"down1": "Q4_K", "ab8": "Q8_0"}.get(name, "Q6_K")


def target_loss(student, teacher, labels, anchor, mixed=False):
    """Per-sequence contribution to one 4-anchor + 12-replay update.

    Only pass response-position logits, including headings and EOS, and the
    corresponding labels. Uses PyTorch; chunk the time axis for long sequences.
    This compact form illustrates the objective, not the original memory scheduler.
    """
    import torch.nn.functional as F
    if teacher.shape != student.shape or student.ndim != 2 or student.shape[0] != labels.numel():
        raise ValueError("expected aligned [positions, vocabulary] logits")
    if anchor and mixed:
        loss = F.cross_entropy(student.float(), labels)
    else:
        loss = F.kl_div(student.float().log_softmax(-1),
                        teacher.detach().float().log_softmax(-1),
                        log_target=True, reduction="batchmean")
    return loss * (1 / 8 if anchor else 1 / 24)


def table(name):
    with (ROOT / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    dev = table("results/kd_dev.csv")
    for arm in ("pruned", "pure", "mixed"):
        subset = [r for r in dev if r["tuned"] == "0" and r["arm"] == arm]
        if len(subset) != 24:
            raise ValueError(arm)
        print(arm, "KL, CE, top1", [round(st.mean(float(r[k]) for r in subset), 6)
                                     for k in ("kl", "ce", "top1")])
    factors = {"F32": (1, 4), "Q3_K": (256, 110), "Q4_K": (256, 144),
               "Q6_K": (256, 210), "Q8_0": (32, 34)}
    rows = table("tensors.csv")
    for tier in range(4):
        size = 11_001_632
        counts = Counter()
        for row in rows:
            kind = precision(row["name"], tier)
            n, width = factors[kind]
            size += int(row["parameters"]) // n * width
            counts[kind] += 1
            if tier == 3 and kind != row["dtype"]:
                raise ValueError(row["name"])
        if not tier:
            base = size
        print(f"tier {tier}: {size:,} bytes, +{(size-base)/2**20:.2f} MiB", dict(counts))
    if size != 7_297_755_424:
        raise ValueError("wrong byte count")


if __name__ == "__main__":
    main()
