"""Reconstruct Mix291's 40 expert lists. Running the script does not load a model."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "pruning" / "router.json"


def select(body, template, k=96, fraction=0.2):
    """Stable ranking by within-layer frequency, followed by ascending source ID."""
    if len(body) != len(template) or not 0 <= fraction <= 1:
        raise ValueError("incompatible calibration tables")
    layers = []
    for a, b in zip(body, template, strict=True):
        if len(a) != len(b) or not 0 < k <= len(a) or min(a + b) < 0 or min(sum(a), sum(b)) == 0:
            raise ValueError("invalid calibration row")
        sa, sb = sum(a), sum(b)
        scores = [(1 - fraction) * (x / sa) + fraction * (y / sb) for x, y in zip(a, b)]
        ranked = sorted(range(len(a)), key=scores.__getitem__, reverse=True)
        layers.append(sorted(ranked[:k]))
    return layers


def coverage(counts, keep):
    hit = sum(sum(row[i] for i in ids) for row, ids in zip(counts, keep, strict=True))
    return hit / sum(map(sum, counts))


def recipe():
    d = json.loads(DATA.read_bytes())
    layers = select(d["body"], d["template"])
    if layers != d["kept"] or len(layers) != 40:
        raise ValueError("retention lists differ from the training record")
    return layers


def make_student(teacher):
    """Consume a fresh, unsharded PEFT teacher in RAM. No file IO except the map.

    Call once on the full text-only Qwen3_5MoeForCausalLM with DPO224 attached.
    Keep a separate teacher for scoring. This function mutates the passed network.
    The result still needs distillation. This is not a GGUF conversion routine.
    """
    import torch
    layers = recipe()
    cfg = teacher.config
    if (cfg.num_experts, cfg.num_experts_per_tok, cfg.num_hidden_layers, cfg.hidden_size) != (256, 8, 40, 2048):
        raise ValueError("wrong teacher architecture")
    if sum("lora_A." in k for k, _ in teacher.named_parameters()) != 130:
        raise ValueError("expected one complete adapter")
    with torch.no_grad():
        model = teacher.merge_and_unload(safe_merge=True).eval()
        for layer, ids in zip(model.model.layers, layers, strict=True):
            ff = layer.mlp
            for mod, name in ((ff.gate, "weight"), (ff.experts, "gate_up_proj"),
                              (ff.experts, "down_proj")):
                w = getattr(mod, name)
                if w.shape[0] != 256:
                    raise ValueError("expert axis changed")
                keep = torch.tensor(ids, dtype=torch.long, device=w.device)
                setattr(mod, name, torch.nn.Parameter(w.index_select(0, keep)))
            ff.gate.num_experts = ff.experts.num_experts = 96
        model.num_experts = model.config.num_experts = model.model.config.num_experts = 96
        model.config.use_cache = False
        model.requires_grad_(True)
        if sum(p.numel() for p in model.parameters()) != 14_514_844_288:
            raise ValueError("unexpected student shape")
    return model


if __name__ == "__main__":
    x = json.loads(DATA.read_bytes())
    before = select(x["body"], x["template"], fraction=0)
    after = recipe()
    print("replaced slots", sum(len(set(a) - set(b)) for a, b in zip(before, after)))
    for k in ("body", "template", "check"):
        print(k, sum(x[k][0]) // 8, "token positions",
              f"{coverage(x[k], before):.3%} -> {coverage(x[k], after):.3%}")
    worst, layer = min((sum(row[j] for j in ids) / sum(row), i)
                       for i, (row, ids) in enumerate(zip(x["check"], after, strict=True)))
    print("lowest held-out layer", layer, f"{worst:.3%}")
    for width in (60, 96, 100, 128):
        selected = select(x["body"], x["template"], k=width, fraction=0)
        print("body-only", width, f"{coverage(x['check'], selected):.3%}")
    for width in (256, 96):
        print(width, f"{2_427_384_448 + width * 40 * (3 * 2048 * 512 + 2048):,} parameters")
