---
title: Discrete-Time Diffusion — What exactly is discrete in a diffusion model?
description: Three small transitions separate the time index, pixel values and training weights.
date: '2026-12-20'
lang: en
math: true
toc: true
permalink: /en/posts/discretediff/
layout: post
is_translation: true
---

[Bahasa Indonesia](/posts/discretediff/)　·　[Series index](/en/posts/welcome/)

**02 / 09**　Discrete-Time Diffusion Models

When we add noise to a flower photograph a hundred times, what did we divide into a hundred parts? Have we also limited the intensity of each pixel to a hundred possible values? Let us work through three steps by hand.

## One clock, two kinds of state

In DDPM [[1]](https://arxiv.org/abs/2006.11239), time moves from 0 to 1, 2 and so on up to $$T$$. The original image may be stored as 8-bit integers. After normalization and Gaussian corruption we model each coordinate as real-valued. Discrete time and continuous states coexist.

Fix one pixel at $$x_0=1$$ and choose $$\beta=(0.1,0.2,0.3)$$. Each step multiplies the previous signal by $$\sqrt{1-\beta_t}$$. The surviving signal power therefore follows a product.

$$\bar\alpha_3=(0.9)(0.8)(0.7)=0.504.$$

With the starting pixel fixed, its conditional mean becomes $$\sqrt{0.504}\approx0.710$$ and the variance is 0.496. Adding the three betas would give 0.6. The difference arises because later steps attenuate earlier noise too. Across 100,000 simulations the accompanying code gives a mean of 0.712 and a variance of 0.494.

![Left, squared signal coefficient and noise variance. Right, probabilities of two symbols starting from A.](/assets/img/notes/time.png)
_Left, squared signal coefficient and noise variance. Right, probabilities of two symbols starting from A._

## Why do two steps have different weights?

For a unit-variance signal define the signal-to-noise ratio (SNR). Our three levels give 9.00, 2.57 and 1.02. A difference of one time index hides quite different changes.

$$r_t=\frac{\bar\alpha_t}{1-\bar\alpha_t}.$$

Consider one KL term for $$t\ge2$$ in the variational bound [1,2]. Use the same posterior variance for both Gaussians and predict the clean image. Their means differ by the clean-image error multiplied by the coefficient of $$x_0$$ in the DDPM posterior mean. Writing $$a=\bar\alpha_t$$ and $$b=\bar\alpha_{t-1}$$, the squared coefficient divided by twice the variance gives

$$w_t=\frac{b\beta_t}{2(1-a)(1-b)}=\frac{r_{t-1}-r_t}{2}.$$

The last equality uses $$b\beta_t=b-a$$. Our weights are 3.214 and 0.778. For identical clean-image errors, the first contribution is over four times larger. Switching to noise prediction introduces a factor of $$1/r_t$$ in the squared clean-image error. This is why a discussion of loss weighting must specify the prediction target.

> SNR is infinite at $$t=0$$. The bound treats initial reconstruction and terminal prior matching separately. Our three steps leave substantial signal, so initializing generation from a standard normal would introduce a mismatch.

## What changes if our data are letters?

Suppose only A and B are valid. Keep a symbol with probability 0.8 or flip it with probability 0.2. Each matrix row denotes the starting symbol. Matrix multiplication replaces Gaussian composition [[3]](https://arxiv.org/abs/2107.03006).

$$Q=\begin{pmatrix}0.8&0.2\\0.2&0.8\end{pmatrix},\qquad (1,0)Q^2=(0.68,0.32).$$

Starting from A and arriving at B in two steps leaves two paths. A → A → B has weight 0.16. A → B → B also has weight 0.16. Once normalized, the middle symbol has exactly a 0.5 probability of being A.

~~~python
def posterior(prior, Q, j):
    w = prior * Q[:,j]
    return w / w.sum()
~~~

The argument j selects the column of the final observation. The function requires positive observation probability. At generation time we do not know the starting symbol, so we need a model to estimate the reverse distribution.

**Try it.** Change only the second step’s flip probability to 0.4. Keeping the prior at (0.8, 0.2) gives weights 0.32 and 0.12. The posterior probability of A rises to 8/11.

## Run the experiment

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read discretediff.py](/assets/lab/discretediff.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python discretediff.py
~~~

## References

1. Ho, Jain & Abbeel (2020). [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
2. Kingma et al. (2021). [Variational Diffusion Models](https://arxiv.org/abs/2107.00630).
3. Austin et al. (2021). [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006).

[← DDPM](/en/posts/ddpm/)　·　[DDIM →](/en/posts/ddim/)
