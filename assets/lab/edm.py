"""EDM preconditioning and Heun on a Gaussian with known posterior."""
import torch

def precondition(x,s,net,d=.5):
    c = (s*s+d*d).sqrt()
    skip,out = (d/c)**2, s*d/c
    return skip*x+out*net(x/c,s.log()/4)

def integrate(x,sigmas,denoise,heun=True):
    for s,t in zip(sigmas[:-1],sigmas[1:]):
        slope = (x-denoise(x,s))/s
        y = x+(t-s)*slope
        if heun and t>0:
            slope2 = (y-denoise(y,t))/t
            y = x+(t-s)*(slope+slope2)/2
        x = y
    return x

def grid(n,rho=7.):
    u = torch.linspace(0,1,n,dtype=torch.float64)
    return torch.cat([((1-u)*4**(1/rho)+u*.002**(1/rho))**rho,u[:1]])

def oracle(x,s):
    return precondition(x,s,lambda z,noise:torch.zeros_like(z))

if __name__=='__main__':
    for n in (5,10,20,40):
        levels = grid(n)
        x = (levels[0]**2+.25).sqrt()
        for heun in (False,True):
            y = integrate(x,levels,oracle,heun)
            print(n, 'Heun' if heun else 'Euler',y.item(),abs(y.item()-.5))
    assert abs(y.item()-.5)<.01
