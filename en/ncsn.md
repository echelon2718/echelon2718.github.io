---
title: NCSN — Which way should a sample move?
description: We estimate a log-density gradient without observing the data density, then check the network against a two-cluster example.
date: '2026-12-20'
lang: en
math: true
toc: true
permalink: /en/posts/ncsn/
layout: post
is_translation: true
---

[Bahasa Indonesia](/posts/ncsn/)　·　[Series index](/en/posts/welcome/)

**04 / 09**　Noise Conditional Score Networks

Imagine two piles of sand on a table. An ant stands exactly in the valley between them. If it can sense only the local slope beneath its feet, which way should it walk?

For symmetric piles the slope at the midpoint is zero. It is also zero at a peak. We would hardly want our model to visit both locations equally often. This example shows why a local direction alone is insufficient for sampling.

## What does a score measure?

In *score matching* [[1]](https://jmlr.org/papers/v6/hyvarinen05a.html) we learn the derivative of log density with respect to the **input**. If we know the density only up to a normalizing constant $$Z$$, differentiating with respect to the input removes it.

$$s(x)=\nabla_x\log p(x)=\nabla_x\log\tilde p(x),\qquad p(x)=\tilde p(x)/Z.$$

For a one-dimensional Gaussian with mean $$m$$ and variance $$v$$ the score is $$(m-x)/v$$. At $$x>m$$ it is negative. Narrower distributions exert stronger corrections for the same distance. In a Gaussian mixture, component directions are weighted by posterior membership probabilities.

![Two Gaussians have centers −2 and 2 and initial standard deviation 0.35. At high noise their peaks merge. The midpoint score stays zero throughout.](/assets/img/notes/score.png)
_Two Gaussians have centers −2 and 2 and initial standard deviation 0.35. At high noise their peaks merge. The midpoint score stays zero throughout._

## The label we already know

How can we use the score as a training target if we do not know $$p(x)$$? Draw a clean example $$x$$ and construct $$y=x+\sigma z$$ with $$z\sim\mathcal N(0,I)$$. We know the conditional distribution of this operation exactly [[2]](https://doi.org/10.1162/NECO_a_00142).

$$\nabla_y\log q_\sigma(y\mid x)=-\frac{y-x}{\sigma^2}=-\frac z\sigma.$$

The network sees $$y$$ and $$\sigma$$. Under squared error its optimal answer averages labels over possible sources $$x$$. Moving the derivative through the Gaussian convolution gives

$$\frac{\int p(x)\nabla_y q_\sigma(y\mid x)\,dx}{p_\sigma(y)}=\nabla_y\log p_\sigma(y).$$

Predicting a conditional label therefore recovers the marginal score of the noisy data. Multiply by $$\sigma^2$$ and rearrange to obtain the optimal clean estimate $$y+\sigma^2s(y,\sigma)$$. We will reuse this identity in EDM.

~~~python
def loss(net,x,s):
    z = torch.randn_like(x)
    noisy = x+s*z
    pred = net(torch.cat([noisy,s.log()],dim=1))
    return (s*pred+z).square().mean()/2
~~~

Multiplying by $$\sigma$$ inside the square applies a weight of $$\sigma^2$$. This offsets the growing target scale as noise decreases. The network receives log noise level as its second feature. One network learns several noise levels, hence the name *Noise Conditional Score Network* (NCSN) [[3]](https://arxiv.org/abs/1907.05600).

## Check directions before sampling

Here we have an answer key. For $$v=0.35^2+\sigma^2$$ the ratio of component densities gives a posterior weight difference of $$\tanh(2y/v)$$. The exact score is

$$s^*(y,\sigma)=\frac{2\tanh(2y/v)-y}{v}.$$

![Dashed curves come from two 64-unit hidden layers after 3,000 updates. Errors can remain large in sparsely observed regions.](/assets/img/notes/fit.png)
_Dashed curves come from two 64-unit hidden layers after 3,000 updates. Errors can remain large in sparsely observed regions._

Root mean squared error for the difference in scores scaled by $$\sigma$$ was 0.092 on 16,384 fresh examples. This weights errors by test-sample frequency. Inspect the valley in the left panel before inferring accuracy everywhere.

~~~python
def langevin(net):
    x = torch.randn(4096,1)*3
    for level in [2.,1.,.5,.2]:
        s = torch.full_like(x,level)
        h = .08*s*s
        for _ in range(60):
            score = net(torch.cat([x,s.log()],dim=1))
            x = x+h*score+(2*h).sqrt()*torch.randn_like(x)
    return x
~~~

Move along the score and inject noise with standard deviation $$\sqrt{2h}$$. Start at high noise to make transitions between groups easier, then anneal. In one run 49.34% of 4,096 endpoints were negative. Try removing the random term. Left and right proportions can stay near half even as diversity **within** each component disappears. Check the variances too.

## Run the experiment

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read ncsn.py](/assets/lab/ncsn.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python ncsn.py
~~~

## References

1. Hyvärinen (2005). [Estimation of Non-Normalized Statistical Models by Score Matching](https://jmlr.org/papers/v6/hyvarinen05a.html).
2. Vincent (2011). [A Connection Between Score Matching and Denoising Autoencoders](https://doi.org/10.1162/NECO_a_00142).
3. Song & Ermon (2019). [Generative Modeling by Estimating Gradients of the Data Distribution](https://arxiv.org/abs/1907.05600).

[← DDIM](/en/posts/ddim/)　·　[Score SDE →](/en/posts/sde/)
