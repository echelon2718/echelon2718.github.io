"""Small differentiable duration example. No waveform generator."""
import torch

def align(logits, frames, width=1.5):
    # q: [phoneme, duration threshold]; the time axis is fixed in this test.
    q = logits.sigmoid()
    d = q.sum(-1)
    start = d.cumsum(0)-d
    n = torch.arange(1,frames+1,device=q.device)
    k = torch.arange(1,q.size(1)+1,device=q.device)
    offset = n[:,None,None]-start[None,:,None]-k
    kernel = torch.exp(-.5*(offset/width)**2)
    scores = (kernel*q[None,:,:]).sum(-1)
    return d,scores.softmax(-1)

def test():
    logits = (3*(torch.tensor([4.5,8.5,5.5])[:,None]-torch.arange(1,13))).requires_grad_()
    d,A = align(logits,17)
    values = torch.tensor([0.,1.,-.5])
    contour = A@values
    loss = (contour[5]-.2)**2
    loss.backward()
    torch.testing.assert_close(A.sum(1),torch.ones(17))
    assert logits.grad.abs().sum()>0
    print("duration",d.detach().tolist(),"gradient L1",logits.grad.abs().sum().item())
    return A.detach()
if __name__=='__main__':
    test()
