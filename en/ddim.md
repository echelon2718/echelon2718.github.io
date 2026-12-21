---
title: DDIM — Can we skip denoising steps?
description: We use one DDPM checkpoint to compare three sampling settings and trace what changes when we remove fresh noise.
date: '2026-12-20'
lang: en
math: true
last_modified_at: '2026-12-21'
toc: true
permalink: /en/posts/ddim/
layout: post
is_translation: true
---

[Bahasa Indonesia](/posts/ddim/)　·　[Series index](/en/posts/welcome/)

**03 / 09**　Denoising Diffusion Implicit Models

During DDPM training we can construct the image at step 80 by drawing one noise sample and mixing it with the original. We can skip the preceding 79 steps. Why visit all of them when generating an image?

## A photograph leaves the movie undetermined

Imagine a hundred albums. Album $$t$$ holds photographs at a particular noise level. If we lose the sequence labels, we can still measure the distribution within each album. We cannot tell which photograph in album 79 went with a given photograph in album 80.

DDIM [[1]](https://arxiv.org/abs/2010.02502) exploits this freedom. Different joint distributions over paths can preserve the marginals $$q(x_t\mid x_0)$$ used in training. The simplest construction reuses a single noise vector across all times. Each frame has the right distribution, with different correlations from the DDPM forward chain [[2]](https://arxiv.org/abs/2006.11239).

![Left, coefficients on a cosine schedule. On the right, each point weights the same clean image and noise. The arrow connects two chosen times.](/assets/img/notes/arc.png)
_Left, coefficients on a cosine schedule. On the right, each point weights the same clean image and noise. The arrow connects two chosen times._

## Constructing two identical collections of photographs

Hold a clean image fixed. Subtract its signal contribution from each photograph, then divide by the noise standard deviation for that time. Call the standardized residual $$r_t$$. In every album we want $$r_t$$ to be standard Gaussian.

$$r_t=\frac{x_t-\sqrt{\bar\alpha_t}x_0}{\sqrt{1-\bar\alpha_t}}.$$

Choose two noisy times $$s<t$$ and draw $$z$$ independently of $$r_t$$. Let us define a rule for pairing photographs across albums.

$$r_s=\rho r_t+\sqrt{1-\rho^2}\,z,\qquad 0\le\rho\le1.$$

This sum of independent Gaussians stays Gaussian. It has mean zero, variance one and per-component covariance exactly $$\rho$$ with $$r_t$$. We can therefore change the correlation anywhere in this range without altering the statistics of either album. Restore the earlier photograph’s scale and mean.

$$x_s=\sqrt{\bar\alpha_s}x_0+\sqrt{1-\bar\alpha_s}\rho r_t+\sqrt{(1-\bar\alpha_s)(1-\rho^2)}z.$$

Start at the terminal marginal and repeat this construction toward the beginning. Each step preserves the desired marginal by induction. When $$\rho=1$$, a single noise draw links all the photographs. Observing $$x_t$$ alone still leaves $$x_s$$ uncertain because the formula also requires $$x_0$$. This dependence on the original image appears explicitly in the non-Markov construction of DDIM [1, Eqs. 6–8].

A single-time regression loss samples only the pair $$(x_0,x_t)$$. The two pairing schemes give the same expected loss under identical time weighting. A loss comparing predictions along a trajectory would carry additional information and require separate analysis.

## Deriving one jump

Move from $$t$$ to $$s<t$$. Write $$a=\bar\alpha_t$$ and $$b=\bar\alpha_s$$, so $$b>a$$. First estimate the clean image. Then reserve part of the noise variance for a fresh independent draw.

$$\hat x_0=\frac{x_t-\sqrt{1-a}\,\hat\epsilon}{\sqrt a},\qquad v=\eta^2\frac{1-b}{1-a}\left(1-\frac{a}{b}\right).$$

$$x_s=\sqrt b\,\hat x_0+\sqrt{1-b-v}\,\hat\epsilon+\sqrt v\,z.$$

Where does $$1-a/b$$ come from? Combining all intermediate steps preserves a fraction $$a/b$$ of the signal power. Its complement is the effective beta. Put that beta into the DDPM posterior variance and scale by $$\eta^2$$. In the ideal construction, the two squared noise coefficients sum to $$1-b$$. Network prediction errors can still shift the realized distribution.

~~~python
def jump(x, eps, a, b, eta, z):
    # a is current cumulative alpha, b is the earlier (cleaner) one.
    clean = (x-(1-a).sqrt()*eps)/a.sqrt()
    var = eta**2*(1-b)/(1-a)*(1-a/b)
    return b.sqrt()*clean + (1-b-var).clamp_min(0).sqrt()*eps + var.sqrt()*z
~~~

Take $$a=0.25$$, $$b=0.81$$, $$x_0=0.8$$ and $$\epsilon=-0.5$$. The jump starts near −0.033. With exact noise and $$\eta=0$$, we arrive at $$0.9(0.8)-0.5\sqrt{0.19}\approx0.502$$. The code checks this identity on 4,096 random pairs. Maximum absolute error was about $$4.77\times10^{-7}$$ in float32.

## A test that histograms alone would miss

In the construction above $$v=(1-b)(1-\rho^2)$$. For DDIM this gives

$$\rho=\sqrt{1-\eta^2\frac{1-a/b}{1-a}}.$$

Slide $$\eta$$ from 0 to 1. Do the two photographs become independent? With $$a=0.25$$ and $$b=0.81$$ their final correlation is still around 0.28. The DDPM process itself retains some old noise.

<div class="note-lab" data-topic="ddim"></div>

~~~python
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
~~~

Over 100,000 pairs the earlier variances measured 0.1914, 0.1907 and 0.1900. Correlation moved from 1 through 0.8777 to 0.2783. Testing both statistics can distinguish code that always draws fresh noise from code that mixes it correctly.

## Separating two decisions

Run the script after the DDPM exercise. Keep flowers.py in the same directory. With no argument the script runs just the algebra check.

~~~bash
python ddim.py run/ema.pt
~~~

![Corresponding positions in all three panels start from the same noise. NFE counts network evaluations per trajectory.](/assets/img/notes/jumps.png)
_Corresponding positions in all three panels start from the same noise. NFE counts network evaluations per trajectory._

Compare the first two panels. We changed the number of evaluations from 10 to 50 without injecting new noise. Now compare the second and third panels. The budget is fixed, but $$\eta$$ moves from zero to one. This restores the DDPM posterior variance for each selected pair. With large jumps the result need not equal running the full original chain.

**Does deterministic mean every flower looks the same?** Change the initial seed. Determinism applies once the starting point, evaluation-mode model, time grid and arithmetic are fixed. The initial draw still supplies diversity. Test consistency twice with exactly the same starting tensor before changing the seed.

## Can we run the deterministic process backwards?

For $$\eta=0$$ divide the jump equation by $$\sqrt b$$. Use coordinates $$y_t=x_t/\sqrt a$$ and $$u_t=\sqrt{(1-a)/a}$$. Two long terms collapse into one Euler step.

$$y_s=y_t+(u_s-u_t)\epsilon_\theta(x_t,t).$$

Try reversing direction from $$s$$ to $$t$$. We can evaluate the model at $$s$$ because that is the image we now have. The round trip leaves an error of

$$y'_t-y_t=(u_t-u_s)\big[\epsilon_\theta(x_s,s)-\epsilon_\theta(x_t,t)\big].$$

Suppose the step length is 0.4 and the prediction shifts from 0.5 to 0.8. We return with a discrepancy of 0.12 despite drawing no noise. An exact inverse would require solving an implicit equation for the starting point or storing the original prediction.

### Two details that affect the flower experiment

~~~python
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
~~~

Index −1 marks clean data. Python indexing with that value would return the schedule’s noisiest entry. We explicitly set $$b=1$$ instead. Both noise terms then vanish.

Second, after clipping clean pixels to [−1, 1] we recompute noise to preserve the decomposition of $$x_t$$. Clipping can permanently change a trajectory. To isolate this effect, measure round-trip error with and without clipping on the same grid and record the fraction of pixels hitting a boundary.

## Run the experiment

[Download diagnostics.py](/assets/lab/diagnostics.py) for the additional check above. It requires only PyTorch.

~~~bash
python diagnostics.py ddim
~~~

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read ddim.py](/assets/lab/ddim.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python ddim.py results/ema.pt
~~~

This command uses the included weights. Replace results with run to use your own trained weights.

## References

1. Song, Meng & Ermon (2021). [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502).
2. Ho, Jain & Abbeel (2020). [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).

[← Discrete-Time Diffusion](/en/posts/discretediff/)　·　[NCSN →](/en/posts/ncsn/)
