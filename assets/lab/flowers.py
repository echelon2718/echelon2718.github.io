"""A compact unconditional DDPM. Use 'python flowers.py --help'."""
import argparse, copy, math, random
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
import numpy as np

T = 100
def schedule(device):
    u = torch.linspace(0, 1, T+1, device=device)
    f = torch.cos((u+.008)/1.008 * math.pi/2).square()
    beta = (1-f[1:]/f[:-1]).clamp(max=.999)
    return beta, (1-beta).cumprod(0)

def block(c, k, stride=1):
    return nn.Sequential(nn.Conv2d(c,k,3,stride,1),nn.GroupNorm(4,k),nn.SiLU(),
                         nn.Conv2d(k,k,3,1,1),nn.GroupNorm(4,k),nn.SiLU())

class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = nn.Embedding(T, 8)
        self.a, self.b, self.c = block(11,16), block(16,32,2), block(32,48,2)
        self.d, self.e = block(80,32), block(48,16)
        self.out = nn.Conv2d(16,3,3,1,1)
    def forward(self,x,t):
        z = self.time(t)[:,:,None,None].expand(-1,-1,*x.shape[2:])
        a = self.a(torch.cat([x,z],1))
        b = self.b(a)
        c = self.c(b)
        d = self.d(torch.cat([F.interpolate(c,scale_factor=2),b],1))
        return self.out(self.e(torch.cat([F.interpolate(d,scale_factor=2),a],1)))

def objective(net,x0,abar):
    t = torch.randint(len(abar),(len(x0),),device=x0.device)
    eps = torch.randn_like(x0)
    a = abar[t,None,None,None]
    xt = a.sqrt()*x0 + (1-a).sqrt()*eps
    return F.mse_loss(net(xt,t),eps)

@torch.no_grad()
def sample(net, beta, abar, x, snapshots=None):
    for i in reversed(range(len(beta))):
        a = abar[i]
        prev = abar[i-1] if i else x.new_tensor(1.)
        t = torch.full((len(x),),i,device=x.device,dtype=torch.long)
        clean = ((x-(1-a).sqrt()*net(x,t))/a.sqrt()).clamp(-1,1)
        mean = (prev.sqrt()*beta[i]*clean +
                (1-beta[i]).sqrt()*(1-prev)*x)/(1-a)
        var = beta[i]*(1-prev)/(1-a)
        x = mean + var.sqrt()*torch.randn_like(x) if i else clean
        if snapshots is not None and i in (75,50,25,0):
            snapshots.append(x.cpu())
    return x

def load(folder,n):
    files = sorted(p for p in Path(folder).rglob('*') if p.suffix.lower() in ('.jpg','.png','.jpeg'))
    random.Random(17).shuffle(files)
    if not files:
        raise ValueError("Provide a folder of RGB images")
    def read(p):
        with Image.open(p) as im:
            im.draft('RGB',(64,64))
            return np.asarray(ImageOps.fit(im.convert('RGB'),(32,32),Image.Resampling.LANCZOS))
    return torch.from_numpy(np.stack([read(p) for p in files[:n]])).permute(0,3,1,2).float()/127.5-1

def grid(x,name):
    pixels = ((x.clamp(-1,1)+1)*127.5).round().byte().permute(0,2,3,1).cpu().numpy()
    Image.fromarray(np.vstack([np.hstack(row) for row in np.array_split(pixels,4)])).save(name)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('folder')
    p.add_argument('--limit',type=int,default=1024)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',default='run')
    args = p.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(4)
    out = Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    data = load(args.folder,args.limit).to(args.device)
    beta, abar = schedule(args.device)
    net = SmallUNet().to(args.device,memory_format=torch.channels_last)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    print('images',len(data),'device',args.device,flush=True)
    losses = []
    for step in range(1,args.steps+1):
        x0 = data[torch.randint(len(data),(args.batch,))]
        if torch.rand(()) < .5:
            x0 = x0.flip(-1)
        opt.zero_grad(set_to_none=True)
        loss = objective(net,x0,abar)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        with torch.no_grad():
            for dst,src in zip(ema.parameters(),net.parameters()):
                dst.lerp_(src,.01)
        losses.append(loss.item())
        if step%100==0 or step==args.steps:
            print(step, np.mean(losses[-100:]),flush=True)
            np.savetxt(out/'loss.csv',losses)
        if step%1000==0 or step==args.steps:
            torch.save(ema.state_dict(),out/'ema.pt')
            with torch.random.fork_rng(devices=[] if args.device=='cpu' else None):
                torch.manual_seed(77)
                x = torch.randn(16,3,32,32,device=args.device)
                track = [x.cpu()]
                grid(sample(ema,beta,abar,x,track),out/f'samples-{step}.png')
                grid(torch.cat([v[:4] for v in track]).reshape(5,4,3,32,32).transpose(0,1).flatten(0,1),out/f'path-{step}.png')
if __name__=='__main__':
    main()
