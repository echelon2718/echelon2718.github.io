---
title: NCSN — Which way should a sample move?
description: We estimate a log-density gradient without observing the data density, then check the network against a two-cluster example.
date: '2026-12-20'
lang: en
math: true
last_modified_at: '2026-12-21'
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

## Can we train without score labels?

Write the objective we wish to minimize. Work in one dimension so the derivatives stay visible. For a prediction $$s_\theta$$ the squared error expands into two terms containing parameters and a constant.

$$\begin{aligned}J&=\frac12\int p(x)\left(s_\theta(x)-\frac{p'(x)}{p(x)}\right)^2\,dx\\&=\frac12\mathbb E_p[s_\theta^2]-\int s_\theta(x)p'(x)\,dx+C.\end{aligned}$$

The middle term contains the unknown density derivative. Integrate by parts. If $$p(x)s_\theta(x)$$ vanishes at both ends of the domain, the boundary term disappears and the derivative moves to the network.

$$J-C=\mathbb E_p\left[\tfrac12s_\theta(x)^2+s_\theta'(x)\right].$$

This is the idea behind [Hyvärinen’s method](https://jmlr.org/papers/v6/hyvarinen05a.html). Try $$s_\theta(x)=-kx$$ on data with zero mean and variance 4. The objective becomes $$2k^2-k$$. It reaches its minimum at $$k=1/4$$. For Gaussian data this recovers the exact score using only sample averages.

In multiple dimensions the last derivative becomes the divergence, a sum over the Jacobian diagonal. A 256 × 256 RGB image has 196,608 such entries. Evaluating them individually with automatic differentiation is costly. There is a deeper issue too. If every observation lies exactly on a curve in two dimensions, an ordinary density on the plane is unavailable. What happens if we blur the curve slightly?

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

## Where does the relative size of the two groups live?

Move 40% of the total mass from left to right without moving either center. Let $$p$$ be the probability of choosing the right component and $$R$$ the event that a point came from it. Comparing two Gaussian likelihoods of equal variance gives

$$\log\frac{P(R\mid y)}{1-P(R\mid y)}=\log\frac{p}{1-p}+\frac{(y+2)^2-(y-2)^2}{2v}=\log\frac{p}{1-p}+\frac{4y}{v}.$$

The conditional mean of the centers is $$4P(R\mid y)-2$$. Subtract $$y$$ and divide by $$v$$ to recover the score. Equal membership probabilities require zero log odds, so $$y_*=-v\log(p/(1-p))/4$$. This is a classification boundary. The score there vanishes only when $$y_*=0$$.

<div class="note-lab" data-topic="ncsn"></div>

Move the cursor near −2 and then to 0. Near the left peak the lines nearly coincide even though the chance of choosing that component fell from one half to one tenth. In the valley the curves separate sharply, yet very few training examples land there.

~~~python
def ncsn():
    # Exact scores for two mixtures with very different mixing proportions
    x = tensor([-2., 0., 2.])
    for s in (.2, 2.):
        v = .35**2 + s**2
        for p in (.5, .9):
            log_odds = 4*x/v + log(p/(1-p))
            mean = 4*log_odds.sigmoid()-2
            print(s,p,((mean-x)/v).tolist())
~~~

At noise 0.2 the midpoint values are 0 and 9.846. Raising the noise to 2 gives predictions of 0.122 and 0.547 even at the left center. High noise makes information about proportions accessible in frequently visited regions. Rounding to zero at the peaks under small noise is a numerical precision effect. Gaussians still have tails.

## Why don’t 60 iterations guarantee correct samples?

To dissect the sampler above, replace the mixture by a single centered Gaussian of variance $$v$$. Use its exact score.

$$X_{k+1}=(1-h/v)X_k+\sqrt{2h}\,Z_k,\qquad V_{k+1}=(1-h/v)^2V_k+2h.$$

For the influence of initialization to shrink we need $$\lvert 1-h/v\rvert < 1$$. Under this condition substitute $$V_{k+1}=V_k$$.

$$V_\infty=\frac{2h}{1-(1-h/v)^2}=\frac{v}{1-h/(2v)}.$$

At $$h=v$$ one step erases the initialization and produces twice the target variance. More iterations cannot fix it. At $$h=0.01v$$ stationary bias is only about 0.5%, yet after 60 iterations the initial mean still carries a weight of $$0.99^{60}\approx0.55$$.

For the mixture experiment, measure three quantities separately. Count switches along each path, the final proportion on the right and within-component variance. Repeat with half the step size and twice the iterations to preserve total integration time. Remember that the final noise level is still 0.2. Even an ideal sampler there targets components of variance $$0.35^2+0.2^2$$.

## Run the experiment

[Download diagnostics.py](/assets/lab/diagnostics.py) for the additional check above. It requires only PyTorch.

~~~bash
python diagnostics.py ncsn
~~~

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
