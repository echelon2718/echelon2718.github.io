"""Independent checks for the bilingual series. Requires only PyTorch."""
import torch
from torch import tensor
from math import sqrt, exp, expm1, log, pi, tanh


def ddpm():
    # An intentionally simple baseline on unit Gaussian data
    x, noise = torch.randn(2, 200000)
    for a in (.01, .5, .99):
        y = sqrt(a)*x + sqrt(1-a)*noise
        guess = sqrt(1-a)*y
        x_hat = (y-sqrt(1-a)*guess)/sqrt(a)
        m = (guess-noise).square().mean()
        n = (x_hat-x).square().mean()
        assert abs(m-a) < .012 and abs(n-(1-a)) < .012
        print(a, round(m.item(), 4), round(n.item(), 4))


def discretediff():
    # Noncommuting transitions: reset and flip
    reset = tensor([[.8,.2],[.8,.2]])
    flip = tensor([[.1,.9],[.9,.1]])
    prior = tensor([1.,0.])
    first, second = prior@reset@flip, prior@flip@reset
    torch.testing.assert_close(first,tensor([.26,.74]))
    print(first.tolist(), second.tolist())
    for beta in (.2, .45, .9):
        Q = tensor([[1-beta,beta],[beta,1-beta]])
        p = prior@torch.linalg.matrix_power(Q,10)
        assert abs(p[0]-(1+(1-2*beta)**10)/2) < 1e-5
        print(beta, round(p[0].item(), 5))


def ddim():
    # Two couplings at equal marginal variances, clean point held fixed
    a,b = .25,.81
    e,z = torch.randn(2, 100000)
    for eta in (0.,.5,1.):
        v = eta**2*(1-b)/(1-a)*(1-a/b)
        late = sqrt(1-a)*e
        early = sqrt(1-b-v)*e + sqrt(v)*z
        corr = torch.corrcoef(torch.stack([late,early]))[0,1]
        assert abs(early.var()-(1-b)) < .005
        print(eta, round(early.var().item(),4), round(corr.item(),4))


def ncsn():
    # Exact scores for two mixtures with very different mixing proportions
    x = tensor([-2., 0., 2.])
    for s in (.2, 2.):
        v = .35**2 + s**2
        for p in (.5, .9):
            log_odds = 4*x/v + log(p/(1-p))
            mean = 4*log_odds.sigmoid()-2
            print(s,p,((mean-x)/v).tolist())


def sde():
    for steps in (4,16,128):
        delta = 3/steps
        for c,noise in [(1.,True),(.5,False),(1.,False)]:
            var = 4.
            for j in range(steps,0,-1):
                var *= (1-c*delta/(1+j*delta))**2
                if noise:
                    var += delta
            print(steps,c,noise,round(var,6))


def dpm_solver():
    # Controlled scale bias in the exact Gaussian noise prediction
    def coeff(l):
        s = 1/sqrt(1+exp(2*l))
        return exp(l)*s, s
    def sd(l):
        a,s = coeff(l)
        return sqrt(.25*a*a+s*s)
    def eps(x,l):
        return coeff(l)[1]*x/sd(l)**2
    target = sd(3)/sd(-3)
    for bias in (0.,.02):
        for n in (8,32,128,512):
            x,h = 1.,6/n
            for i in range(n):
                l = -3+i*h
                a = coeff(l)[0]
                m,r = coeff(l+h/2)
                b,s = coeff(l+h)
                u = m/a*x-r*expm1(h/2)*(1+bias)*eps(x,l)
                x = b/a*x-s*expm1(h)*(1+bias)*eps(u,l+h/2)
            print(bias,2*n,round(abs(x-target),7))


def edm_diff():
    y,z = torch.randn(2,100000)
    y = .5*y
    for s in (.01,.5,5.):
        x = y+s*z
        for d in (.5,1.):
            u = sqrt(d*d+s*s)
            target = (y-(d/u)**2*x)/(s*d/u)
            stats = torch.stack([x/u,target])
            print(s,d,stats.std(1).tolist(), torch.corrcoef(stats)[0,1].item())


def style_tts():
    # The input gradient survives even when model parameters are frozen
    encoder = torch.nn.Linear(3,2,bias=False)
    encoder.requires_grad_(False)
    waveform = torch.tensor([.1,-.2,.3], requires_grad=True)
    error = encoder(waveform).square().sum()
    error.backward()
    assert encoder.weight.grad is None
    assert waveform.grad.abs().sum() > 0
    with torch.no_grad():
        detached = encoder(waveform)
    print(waveform.grad.tolist(), detached.requires_grad)


def canope():
    for rho in (.2,.8):
        eigen = tensor([2-rho,rho])
        p = eigen/eigen.sum()
        rank = torch.exp(-(p*p.log()).sum())
        risk = (1+eigen).pow(-2)
        print(rho,rank.item(),risk.tolist())
    # A bijective permutation of two independent bits
    x = torch.cartesian_prod(torch.arange(2),torch.arange(2))
    z = x.flip(1)
    print((z==x).float().mean().item(),
          (z.flip(1)==x).float().mean().item())


if __name__ == '__main__':
    import sys
    tests = [ddpm,discretediff,ddim,ncsn,sde,dpm_solver,edm_diff,style_tts,canope]
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    if len(sys.argv)>1 and sys.argv[1] not in {test.__name__ for test in tests}:
        raise SystemExit("Choose one of: "+", ".join(t.__name__ for t in tests))
    for test in tests:
        if len(sys.argv)==1 or sys.argv[1]==test.__name__:
            torch.manual_seed(42)
            print(test.__name__)
            test()
