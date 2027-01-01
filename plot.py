"""Regenerate the two static figures. Reads only the reviewed numerical release tables."""
import csv
import html
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(key):
    with (ROOT / "results" / (key + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot(zh):
    def tr(a, b):
        return a if zh else b

    replay, answers = read("replay"), read("q3_vs_mix")
    nll = [mean(float(r[k + "_nll"]) for r in replay) for k in ("q3", "tier1", "tier2", "mix", "bf16")]
    scores = [sum(r[k] in ("G", "E") for r in answers) for k in ("q3", "mix")]
    sizes = [6479016224, 6735456544, 7030368544, 7297755424]
    if len(replay) != 196 or len(answers) != 200 or scores != [115, 140]:
        raise ValueError("unexpected panel")
    ink, muted, teal, orange, rule = "#132f38", "#43616b", "#007469", "#ad440f", "#c4d3d2"
    body = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="490" viewBox="0 0 1120 490" role="img">',
            '<title>' + tr("量化预算与同题实答", "Quantization budget and matched replies") + '</title>',
            '<rect width="1120" height="490" rx="16" fill="#f5f8f6"/>',
            '<g font-family="Inter,Arial,Microsoft YaHei,PingFang SC,sans-serif">']

    def text(x, y, s, size=17, color=muted, weight=400, align="start"):
        body.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                    f'text-anchor="{align}">{html.escape(str(s))}</text>')

    def line(x1, y1, x2, y2, color=rule, width=1, dashed=False):
        attr = ' stroke-dasharray="6 5"' if dashed else ""
        body.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                    f'stroke="{color}" stroke-width="{width}"{attr}/>')

    text(36, 48, tr("每增加一档精度，损失下降多少？", "How much does each upgrade buy?"), 25, ink, 700)
    text(36, 83, tr("196 题固定前文  ·  平均负对数损失，越低越好",
                    "196 fixed prefixes  ·  mean NLL in nats, lower is better"), 17)
    line(640, 31, 640, 451)
    X = lambda n: round(102 + (n / 2**30 - 6.0) * 568, 2)
    Y = lambda v: round(121 + (1.10 - v) * 765, 2)
    for v in (1.1, 1, .9, .8):
        text(72, Y(v)+6, f"{v:.1f}", 16, muted, 400, "end")
        line(89, Y(v), 596, Y(v))
    baseline = Y(nll[-1])
    line(89, baseline, 596, baseline, muted, 1.5, True)
    text(94, baseline+23, f"BF16  {nll[-1]:.5f}", 16)
    for i in range(1, len(sizes)):
        line(X(sizes[i-1]), Y(nll[i-1]), X(sizes[i]), Y(nll[i]), teal, 3.5)
    for i, n in enumerate(sizes):
        x, y = X(n), Y(nll[i])
        color = orange if i == 0 else teal
        body.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{color}" stroke="#fff" stroke-width="2"/>')
        text(x + (27 if i == 1 else 0), y - (10 if i == 0 else 19),
             f"{nll[i]:.5f}", 17, color, 700, "middle")
        label = ["Q3", tr("第一档", "Tier 1"), tr("第二档", "Tier 2"), "Mix291"][i]
        text(x, 414, label, 17, ink, 700, "middle")
        text(x, 442, f"{n / 2**30:.3f} GiB", 16, muted, 400, "middle")
    text(679, 48, tr("再看完整回答", "On generated replies"), 25, ink, 700)
    text(679, 83, tr("200 道同题盲评  ·  良好及以上", "200 paired prompts  ·  good or better"), 17)
    for j, (label, v) in enumerate(zip(["Q3", "Mix291"], scores)):
        y = 133 + j*98
        color = [orange, teal][j]
        text(679, y, label, 19, ink, 700)
        text(1077, y, f"{v}/200   {v/2:.1f}%", 20, color, 700, "end")
        body.append(f'<rect x="679" y="{y+14}" width="398" height="22" rx="4" fill="#e0e9e6"/>')
        body.append(f'<rect x="679" y="{y+14}" width="{398*v/200}" height="22" rx="4" fill="{color}"/>')
    text(679, 338, tr("+12.5 个百分点", "+12.5 percentage points"), 25, teal, 700)
    text(679, 370, tr("配对 95% 区间   +3.5 至 +21.5 个百分点", "Paired 95% CI   +3.5 to +21.5 pp"), 17)
    text(679, 414, tr("同一 14.51B 学生，两种量化方案。", "Same 14.51B student, two quantizations."), 16)
    text(679, 442, tr("单次 AI 盲评，有 100 题参与过选档。", "One AI judge. 100 prompts reused from selection."), 16)
    body.append("</g></svg>")
    target = "results.zh.svg" if zh else "results.en.svg"
    (ROOT / target).write_text("\n".join(body)+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    plot(True)
    plot(False)
