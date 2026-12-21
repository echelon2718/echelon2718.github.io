"""Finite-step absorbing diffusion on a 4-symbol alphabet. CPU only, no data download."""
import math
import torch
from torch import nn
from torch.nn import functional as F

K, L, T = 4, 6, 12
MASK = K


def forward_noise(clean, t):
    # t: [B, 1], clean: [B, L]. Each site has its own independent coin.
    hidden = torch.rand(clean.shape) < (t / T)
    return clean.masked_fill(hidden, MASK), hidden


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(K+1, 32)
        self.pos = nn.Parameter(.2*torch.randn(1, L, 32))
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(32, 4, 64, dropout=0., batch_first=True)
            for _ in range(2)])
        self.head = nn.Linear(32, K)

    def forward(self, ids):
        # Attention is bidirectional. MASK is a valid observation, not padding.
        h = self.token(ids) + self.pos
        return self.head(self.blocks(h))


def vlb(net, clean):
    t = torch.randint(1, T+1, (len(clean), 1))
    noisy, hidden = forward_noise(clean, t)
    logits = net(noisy)                      # [B,L,K]
    ce = F.cross_entropy(logits.transpose(1, 2), clean, reduction='none')
    return ((T/t) * hidden * ce).mean()      # nats per original site


@torch.no_grad()
def generate(net, count, mode):
    x = torch.full((count,L), MASK, dtype=torch.long)
    order = torch.rand(count,L).argsort(1)
    groups = {'halves':[1,1,1,0,0,0], 'tied':[1,0,1,0,0,1]}
    steps = dict(parallel=1, finite=T, serial=L, halves=2, tied=2)[mode]
    for t in range(steps,0,-1):
        probs = net(x).softmax(-1)
        token = torch.multinomial(probs.reshape(-1,K),1).view_as(x)
        if mode == 'serial':
            reveal = order == (t-1)
        elif mode in groups:
            reveal = torch.tensor(groups[mode]) == t-1
        else:
            reveal = (x == MASK) & (torch.rand(x.shape) < 1/t)
        x = torch.where(reveal, token, x)
    assert (x != MASK).all()
    return x


def evaluate(x):
    valid = (x == x.flip(1)).all(1)
    prefix = x[valid,:3]
    ids = prefix @ torch.tensor([16,4,1])
    freq = torch.bincount(ids, minlength=64).double()
    assert freq.sum()>0
    tv = .5*(freq/freq.sum()-1/64).abs().sum()
    return valid.float().mean().item(), (freq>0).sum().item(), tv.item()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(23)
    digits = torch.arange(K)
    a = torch.cartesian_prod(digits,digits,digits)
    population = torch.cat([a,a.flip(1)],1)
    model = Denoiser()
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    for i in range(1,1201):
        clean = population[torch.randint(64,(64,))]
        opt.zero_grad(set_to_none=True)
        loss = vlb(model,clean)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1)
        opt.step()
        if i%300==0:
            print(i,'batch VLB',loss.item(),flush=True)
    model.eval()
    for mode in ['parallel','finite','serial','halves','tied']:
        torch.manual_seed(81)
        samples = torch.cat([generate(model,256,mode) for _ in range(32)])
        print(mode, evaluate(samples),flush=True)
        print([''.join('ABCD'[i] for i in row) for row in samples[:8].tolist()])
    with torch.no_grad():
        x = torch.tensor([[0, MASK,2, MASK,1,MASK],[MASK]*L])
        print('probe',model(x).softmax(-1).round(decimals=4))

if __name__ == '__main__':
    main()
