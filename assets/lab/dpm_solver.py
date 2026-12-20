"""DPM-Solver-1 and single-step DPM-Solver-2 (midpoint) in half-log-SNR."""
import torch
from math import exp,expm1,sqrt

def coeff(lam):
    s = 1/sqrt(1+exp(2*lam))
    return exp(lam)*s,s

def step(x,l,h,model,order):
    a,_ = coeff(l)
    b,s = coeff(l+h)
    eps = model(x,l)
    if order==2:
        m,r = coeff(l+h/2)
        u = m/a*x-r*expm1(h/2)*eps
        eps = model(u,l+h/2)
    return b/a*x-s*expm1(h)*eps

def solve(x,model,budget,order):
    assert order in (1,2) and budget%order==0
    n = budget//order
    h = 6/n
    for i in range(n):
        x = step(x,-3+i*h,h,model,order)
    return x

def gaussian(x,l):
    a,s = coeff(l)
    return s*x/(a*a*.25+s*s)

if __name__=='__main__':
    x = torch.tensor(1.,dtype=torch.float64)
    def sd(l):
        a,s = coeff(l)
        return sqrt(a*a*.25+s*s)
    y = sd(3)/sd(-3)
    for budget in (8,16,32,64,128):
        errors = [abs(solve(x,gaussian,budget,o).item()-y) for o in (1,2)]
        print(budget,*errors)
    assert errors[1]<errors[0]
