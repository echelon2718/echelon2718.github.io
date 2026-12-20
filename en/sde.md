---
title: Score SDE — How can different paths produce the same distribution?
description: Reverse Brownian motion, locate the factor of one half in the probability flow ODE and measure finite-step error.
date: '2026-12-20'
lang: en
math: true
toc: true
permalink: /en/posts/sde/
layout: post
is_translation: true
---

[Bahasa Indonesia](/posts/sde/)　·　[Series index](/en/posts/welcome/)

**05 / 09**　Score-Based Generative Modeling via SDEs

Study the two panels below. On the left a path may cross other paths repeatedly. On the right the points retain their order. Could we distinguish the processes if we erased the connecting lines and kept only a histogram at each time?

![Sixteen illustrative paths move from variance 4 toward 1. Dashed orange lines show one theoretical standard deviation on either side of the mean.](/assets/img/notes/paths.png)
_Sixteen illustrative paths move from variance 4 toward 1. Dashed orange lines show one theoretical standard deviation on either side of the mean._

## What happens as the steps shrink?

Consider a forward interval of length $$h$$. Add independent Gaussian increments of standard deviation $$h$$ a total of $$1/h$$ times and the accumulated variance is just $$h$$. Randomness vanishes as $$h$$ approaches zero. To keep unit variance we need standard deviation $$\sqrt h$$ at each step. This is the scaling of Brownian increments.

A stochastic differential equation (SDE) combines two effects. Drift $$f$$ moves the state systematically. Our scalar diffusion coefficient $$g$$ depends only on time and controls the strength of random perturbations [[1]](https://arxiv.org/abs/2011.13456).

$$dX=f(X,t)\,dt+g(t)\,dW_t.$$

For example, choose $$f=-\beta(t)X/2$$ and $$g=\sqrt{\beta(t)}$$. An Euler step recovers the small-step DDPM update because $$\sqrt{1-\beta h}\approx1-\beta h/2$$. Another choice keeps the signal intact and accumulates variance. We use this second case below.

## Going backwards with and without noise

Write $$s_t=\nabla_x\log p_t(x)$$. Under the regularity conditions of time reversal [1,2], the reverse SDE has the following drift with $$dt<0$$. Reverse Brownian increments have variance equal to the absolute time step.

$$dX=(f-g^2s_t)\,dt+g\,d\bar W_t.$$

Simply deleting the noise leaves too much inward drift. To find the correction, write the forward Fokker–Planck equation for the density. Since $$p_t s_t=\nabla p_t$$, two terms combine into one divergence.

$$\partial_t p_t=-\nabla\cdot(fp_t)+\tfrac12g^2\Delta p_t=-\nabla\cdot[(f-\tfrac12g^2s_t)p_t].$$

The right side is the continuity equation of a deterministic flow. The *probability flow ordinary differential equation* (ODE) therefore uses velocity $$f-g^2s_t/2$$. Matching marginals requires the exact score, matching boundary distributions and exact integration. The coupling between initial and final points can differ.

## An example we can solve on paper

Start with $$X_0\sim\mathcal N(0,1)$$. Use added variance $$r$$ as the clock, with $$f=0$$ and $$g=1$$. Then $$X_r\sim\mathcal N(0,1+r)$$ and the score is $$-x/(1+r)$$. Separate variables in the ODE and integrate from 3 to 0.

$$\frac{dx}{dr}=\frac{x}{2(1+r)},\qquad x_r=x_3\sqrt{\frac{1+r}{4}}.$$

A point starting at 2 reaches 1. Halving the standard deviation takes the variance from 4 to 1. Without the half factor that point would finish at 0.5 and the final variance would be only 0.25.

~~~python
def reverse(x,rmax,n,ode):
    h = -rmax/n
    for i in range(n,0,-1):
        r = -i*h
        score = -x/(1+r)
        drift = -0.5*score if ode else -score
        x = x+h*drift
        if not ode:
            x = x+(-h)**.5*torch.randn_like(x)
    return x
~~~

The code runs Euler and Euler–Maruyama with negative steps. With 4 steps final variances were 1.147 for the ODE and 1.424 for the SDE. With 128 steps they were 1.004 and 1.019. The SDE also has Monte Carlo variation. Measure it by varying the seed while holding step count fixed.

**Check your reasoning.** Why do we negate the negative step before taking a square root only in the stochastic term? Drift follows the direction of time. Increment variance is positive for any interval of positive length.

## Run the experiment

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read sde.py](/assets/lab/sde.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python sde.py
~~~

## References

1. Song et al. (2021). [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456).
2. Anderson (1982). [Reverse-time diffusion equation models](https://www.sciencedirect.com/science/article/pii/0304414982900515).

[← NCSN](/en/posts/ncsn/)　·　[DPM-Solver →](/en/posts/dpm_solver/)
