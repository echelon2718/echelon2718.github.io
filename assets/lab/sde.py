"""Variance-exploding diffusion. The clock r is added variance."""
import torch

def reverse(x,rmax,n,ode):
    h = -rmax/n
    for i in range(n,0,-1):
        r = -i*h
        score = -x/(1+r)
        drift = -0.5*score if ode else -score
        x = x+h*drift
        if not ode:
            x = x+(-h)**.5*torch.randn_like(x)
    return x

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(5)
    # Antithetic inputs with exact population second moment
    u = torch.randn(32768,dtype=torch.float64)
    u = torch.cat([u,-u])
    x = 2*u/u.square().mean().sqrt()
    for n in (4,16,128):
        for ode in (True,False):
            y = reverse(x,3.,n,ode)
            print(n,'ODE' if ode else 'SDE', y.var(unbiased=False).item())
            if n==128:
                assert abs(y.var()-1)<.05
