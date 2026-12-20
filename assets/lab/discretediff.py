"""Time discretization, telescoping SNR weights and categorical Bayes."""
import torch
torch.set_default_dtype(torch.float64)

def posterior(prior, Q, j):
    w = prior * Q[:,j]
    return w / w.sum()

def run():
    # Indices start at one in the text. Here row zero is the first step.
    beta = torch.tensor([.1,.2,.3])
    a = (1-beta).cumprod(0)
    snr = a/(1-a)
    weights = (snr[:-1]-snr[1:])/2
    assert torch.allclose(weights.sum(),(snr[0]-snr[-1])/2)
    print("abar, SNR, weights:",a,snr,weights)
    Q = torch.tensor([[.8,.2],[.2,.8]])
    prior = Q[0]
    print("two steps:",prior@Q)
    post = posterior(prior,Q,1)
    assert torch.allclose(post,torch.tensor([.5,.5]))
    print("previous state given B:",post)
    torch.manual_seed(17)
    x = torch.ones(100000)
    for b in beta:
        x = (1-b).sqrt()*x + b.sqrt()*torch.randn_like(x)
    print("observed mean and variance",x.mean().item(),x.var().item())
    assert abs(x.var()-(1-a[-1])) < .012
if __name__ == '__main__':
    run()
