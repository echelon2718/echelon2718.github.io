---
title: DDIM — Can we skip denoising steps?
description: We use one DDPM checkpoint to compare three sampling settings and trace what changes when we remove fresh noise.
date: '2026-12-20'
lang: en
math: true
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

## Separating two decisions

Run the script after the DDPM exercise. Keep flowers.py in the same directory. With no argument the script runs just the algebra check.

~~~bash
python ddim.py run/ema.pt
~~~

![Corresponding positions in all three panels start from the same noise. NFE counts network evaluations per trajectory.](/assets/img/notes/jumps.png)
_Corresponding positions in all three panels start from the same noise. NFE counts network evaluations per trajectory._

Compare the first two panels. We changed the number of evaluations from 10 to 50 without injecting new noise. Now compare the second and third panels. The budget is fixed, but $$\eta$$ moves from zero to one. This restores the DDPM posterior variance for each selected pair. With large jumps the result need not equal running the full original chain.

**Does deterministic mean every flower looks the same?** Change the initial seed. Determinism applies once the starting point, evaluation-mode model, time grid and arithmetic are fixed. The initial draw still supplies diversity. Test consistency twice with exactly the same starting tensor before changing the seed.

## Run the experiment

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
