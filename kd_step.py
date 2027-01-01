"""Fixed-LR, no momentum, blocked Adafactor variant. FP32 factors, BF16 stochastic write."""
import math
import torch
import torch.nn.functional as F


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def slabs(t,cap=2**24):
    # Experts retain independent matrices. Only very large 2-D matrices are row tiled.
    n=max(1,cap//math.prod(t.shape[1:]))
    return t.split(n,dim=0)

@torch.no_grad()
def sr_copy(dst,x):
    # Round-to-nearest is biased toward no change for repeated sub-ULP increments.
    # Adding uniform 16 random low bits before truncation gives stochastic BF16 rounding.
    if dst.dtype==torch.bfloat16:
        bits=x.contiguous().view(torch.int32)
        bits.add_(torch.randint(0,65536,bits.shape,dtype=torch.int32,device=x.device)).bitwise_and_(-65536)
        dst.copy_(bits.view(torch.float32))
    else:dst.copy_(x)

class Factor:
    def __init__(self,net,cap=2**24):
        self.ps=[p for p in net.parameters() if p.requires_grad]
        self.state={};self.t=0;self.cap=cap
    @torch.no_grad()
    def step(self,lr):
        self.t+=1
        check(lr>0 and math.isfinite(lr),'invalid lr')
        check(all(p.grad is not None for p in self.ps),'missing gradient on a trainable tensor')
        # BF16 norms may underflow if squared in BF16. Request FP32 reductions.
        norms=torch.stack([torch.linalg.vector_norm(p.grad,dtype=torch.float32) for p in self.ps])
        grad=norms.norm().item()
        check(math.isfinite(grad) and grad>0,'non-finite or zero gradient')
        w=self.t**(-0.8)
        for i,p in enumerate(self.ps):
            for j,(pv,gv) in enumerate(zip(slabs(p,self.cap),slabs(p.grad,self.cap),strict=True)):
                key=(i,j);g=gv.float().clone() if gv.dtype==torch.float32 else gv.float()
                sq=g.square().add_(1e-30)
                if g.ndim>=2:
                    row=sq.mean(-1,keepdim=True);col=sq.mean(-2,keepdim=True)
                    if key not in self.state:self.state[key]=(row,col)
                    else:
                        r,c=self.state[key];r.lerp_(row,w);c.lerp_(col,w);row,col=r,c
                    g.mul_((row/row.mean(-2,keepdim=True)).rsqrt()).mul_(col.rsqrt())
                    dims=(-1,-2)
                else:
                    if key not in self.state:self.state[key]=(sq,)
                    else:self.state[key][0].lerp_(sq,w)
                    g.mul_(self.state[key][0].rsqrt());dims=(-1,)
                del sq
                rms=g.square().mean(dims,keepdim=True).sqrt_().clamp_min_(1.)
                g.div_(rms)
                trial=pv.float().add(g,alpha=-lr)
                sr_copy(pv,trial)
            p.grad=None
        return grad
    def mib(self):
        return sum(t.numel()*t.element_size() for s in self.state.values() for t in s)/2**20


def objective(h,head,ref,teachers,y,hard,w,cut,backward):
    # Detached bridge frees each complete-vocabulary graph before the next time block.
    leaf=h.detach().requires_grad_(backward)
    sums=[]
    for begin in range(0,len(h),cut):
        sl=slice(begin,begin+cut)
        with torch.no_grad():t=F.linear(teachers[sl],ref).float().log_softmax(-1)
        z=F.linear(leaf[sl],head).float().log_softmax(-1)
        ce=-z.gather(1,y[sl,None]).squeeze(1)
        kl=(t.exp()*(t-z)).sum(dim=-1)
        loss=torch.where(hard[sl],ce,kl)
        if backward:(loss*w[sl]).sum().backward()
        with torch.no_grad():
            sums.append(torch.stack((kl,ce,(z.argmax(-1)==t.argmax(-1)).float(),loss),1).detach())
        del t,z,ce,kl,loss
    if backward:h.backward(leaf.grad)
    return torch.cat(sums)

