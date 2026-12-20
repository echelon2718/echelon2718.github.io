"""Noise-conditional score matching on two 1-D Gaussian components."""
import torch
from torch import nn

def exact(x,s):
    v = .35**2 + s**2
    return (2*torch.tanh(2*x/v)-x)/v

def batch(n):
    x = 4*torch.randint(2,(n,1)).float()-2 + .35*torch.randn(n,1)
    s = torch.tensor([.2,.5,1.,2.])[torch.randint(4,(n,1))]
    return x,s

def loss(net,x,s):
    z = torch.randn_like(x)
    noisy = x+s*z
    pred = net(torch.cat([noisy,s.log()],dim=1))
    return (s*pred+z).square().mean()/2

def train():
    torch.manual_seed(12)
    torch.set_num_threads(1)
    net = nn.Sequential(nn.Linear(2,64),nn.SiLU(),nn.Linear(64,64),
                        nn.SiLU(),nn.Linear(64,1))
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    for i in range(3000):
        opt.zero_grad()
        l = loss(net,*batch(256))
        l.backward()
        opt.step()
    return net.eval()

@torch.no_grad()
def langevin(net):
    x = torch.randn(4096,1)*3
    for level in [2.,1.,.5,.2]:
        s = torch.full_like(x,level)
        h = .08*s*s
        for _ in range(60):
            score = net(torch.cat([x,s.log()],dim=1))
            x = x+h*score+(2*h).sqrt()*torch.randn_like(x)
    return x

if __name__=='__main__':
    net = train()
    x,s = batch(16384)
    y = x+s*torch.randn_like(x)
    pred = net(torch.cat([y,s.log()],dim=1)).detach()
    print("sigma-scaled score RMSE", (s*(pred-exact(y,s))).square().mean().sqrt().item())
    draws = langevin(net)
    print("negative fraction", (draws<0).float().mean().item())
    torch.save(net.state_dict(),'ncsn.pt')
