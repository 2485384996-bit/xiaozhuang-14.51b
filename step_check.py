"""Check the chunked distillation gradients and optimizer on tiny CPU-only tensors."""
import torch
from kd_step import Factor, objective
from recipe import target_loss


def compare(mixed):
    torch.manual_seed(234)
    sizes = [2 + k % 4 for k in range(16)]
    is_anchor = [k % 4 == 0 for k in range(16)]
    n, hidden, vocab = sum(sizes), 12, 47
    inputs = torch.randn(n, hidden)
    student = torch.nn.Linear(hidden, hidden, bias=False)
    head = torch.nn.Linear(hidden, vocab, bias=False)
    reference = torch.randn_like(head.weight)
    teacher = torch.randn(n, hidden)
    labels = torch.randint(0, vocab, (n,))
    roles = torch.repeat_interleave(torch.tensor(is_anchor), torch.tensor(sizes))
    weights = torch.tensor([(1 / 8 if a else 1 / 24) / count
                            for a, count in zip(is_anchor, sizes) for _ in range(count)])
    torch.testing.assert_close(weights.sum(), torch.tensor(1.))
    net = torch.nn.Sequential(student, head)
    opt = Factor(net, cap=128)
    # Compare a single graph with the detached, time-chunked bridge.
    full = head(student(inputs))
    teacher_logits = teacher @ reference.T
    loss = sum(target_loss(x, y, z, a, mixed)
               for x, y, z, a in zip(full.split(sizes), teacher_logits.split(sizes),
                                     labels.split(sizes), is_anchor, strict=True))
    loss.backward()
    expected = [p.grad.clone() for p in net.parameters()]
    net.zero_grad(set_to_none=True)
    stats = objective(student(inputs), head.weight, reference, teacher, labels,
                      roles & mixed, weights, 16, True)
    torch.testing.assert_close((stats[:, 3] * weights).sum(), loss)
    for p, g in zip(net.parameters(), expected, strict=True):
        torch.testing.assert_close(p.grad, g, rtol=1e-4, atol=2e-7)
    grad_norm = opt.step(1e-7)
    if grad_norm <= 0 or any(p.grad is not None for p in net.parameters()):
        raise AssertionError("optimizer check failed")
    label = "mixed" if mixed else "pure"
    print(label, "loss and gradients agree", round(float(loss.detach()), 6))


def low_precision():
    torch.manual_seed(234)
    net = torch.nn.Module()
    for i, dims in enumerate(((9,), (8, 8), (3, 6, 4))):
        net.register_parameter("p" + str(i), torch.nn.Parameter(torch.randn(dims).bfloat16()))
    opt = Factor(net, cap=48)
    for lr in (1e-7, 2e-7):
        for p in net.parameters():
            p.grad = torch.randn_like(p)
        opt.step(lr)
    if not all(p.dtype == torch.bfloat16 and torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("BF16 update failed")
    print("BF16 stochastic writes and FP32 moments completed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    compare(False)
    compare(True)
    low_precision()
