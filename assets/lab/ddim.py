"""DDIM on a frozen flower model, or an oracle-noise consistency test."""
from pathlib import Path
import sys
import torch
from flowers import schedule, SmallUNet, grid, T

def jump(x, eps, a, b, eta, z):
    # a is current cumulative alpha, b is the earlier (cleaner) one.
    clean = (x-(1-a).sqrt()*eps)/a.sqrt()
    var = eta**2*(1-b)/(1-a)*(1-a/b)
    return b.sqrt()*clean + (1-b-var).clamp_min(0).sqrt()*eps + var.sqrt()*z

@torch.no_grad()
def draw(net, initial, n, eta):
    assert 1 <= n <= T and 0 <= eta <= 1
    abar = schedule(initial.device)[1]
    times = torch.linspace(T-1,-1,n+1).round().long().tolist()
    x = initial.clone()
    for i,j in zip(times,times[1:]):
        a,b = abar[i], abar[j] if j>=0 else x.new_tensor(1.)
        t = torch.full((len(x),),i,dtype=torch.long,device=x.device)
        # Reconcile the noise estimate with a clipped clean image.
        clean = ((x-(1-a).sqrt()*net(x,t))/a.sqrt()).clamp(-1,1)
        eps = (x-a.sqrt()*clean)/(1-a).sqrt()
        x = jump(x,eps,a,b,eta,torch.randn_like(x))
    return x

if __name__=='__main__':
    torch.set_num_threads(4)
    torch.manual_seed(77)
    a,b = torch.tensor(.25),torch.tensor(.81)
    x0,e,z = torch.randn(3,4096)
    x = a.sqrt()*x0+(1-a).sqrt()*e
    y = jump(x,e,a,b,0,z)
    target = b.sqrt()*x0+(1-b).sqrt()*e
    print("max error", (y-target).abs().max().item())
    torch.testing.assert_close(y,target,atol=2e-6,rtol=1e-5)
    if len(sys.argv)>1:
        net = SmallUNet().eval()
        net.load_state_dict(torch.load(Path(sys.argv[1]),map_location='cpu',weights_only=True))
        torch.manual_seed(77)
        initial = torch.randn(16,3,32,32)
        for n,eta in [(10,0),(50,0),(50,1)]:
            samples = draw(net,initial,n,eta)
            grid(samples,f'ddim-{n}-{eta}.png')
