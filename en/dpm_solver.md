---
title: DPM-Solver — Which part of sampling actually needs an approximation?
description: DPM-Solver separates known dynamics from network predictions. We calculate when an extra evaluation pays off.
date: '2026-12-20'
lang: en
math: true
toc: true
permalink: /en/posts/dpm_solver/
layout: post
is_translation: true
---

[Bahasa Indonesia](/posts/dpm_solver/)　·　[Series index](/en/posts/welcome/)

**06 / 09**　Diffusion Probabilistic Model Solver

Suppose we can call the U-Net only eight times. Should we take eight steps with one prediction each, or four steps with two predictions? We might start by checking the quality of a midpoint prediction. First, though, which part of each step can we compute exactly?

## Changing the time coordinate

Here we use $$x_t=\alpha_t x_0+\sigma_t\epsilon$$. The symbol $$\alpha_t$$ denotes signal **amplitude**, corresponding to $$\sqrt{\bar\alpha_t}$$ in DDPM. DPM-Solver [[1]](https://arxiv.org/abs/2206.00927) uses half the log signal-to-noise power ratio as its clock.

$$\lambda_t=\log(\alpha_t/\sigma_t),\qquad f(t)=\frac{d\log\alpha_t}{dt}.$$

During denoising, physical time decreases as $$\lambda$$ increases. For a linear Gaussian perturbation, the variance obeys $$g^2=d\sigma^2/dt-2f\sigma^2$$. Replacing the score by $$-\epsilon_\theta/\sigma$$ in the probability flow ODE [[2]](https://arxiv.org/abs/2011.13456) gives

$$\frac{dx}{dt}=f(t)x+\frac{g^2(t)}{2\sigma_t}\epsilon_\theta(x,t).$$

Divide the state by signal amplitude. The quotient rule cancels the $$fx$$ term. Since $$d\lambda/dt=-g^2/(2\sigma^2)$$, the result simplifies.

$$\frac{d(x/\alpha)}{d\lambda}=-e^{-\lambda}\epsilon_\theta(x_\lambda,\lambda).$$

Integrate from starting point $$s$$ to destination $$t$$ with $$h=\lambda_t-\lambda_s>0$$. The integral evaluates the noise prediction along the trajectory.

$$x_t=\frac{\alpha_t}{\alpha_s}x_s-\alpha_t\int_{\lambda_s}^{\lambda_t}e^{-u}\epsilon_\theta(x_u,u)\,du.$$

## One prediction or two?

Hold the initial noise prediction constant. We can integrate the exponential exactly to obtain DPM-Solver-1.

$$x_t^{(1)}=\frac{\alpha_t}{\alpha_s}x_s-\sigma_t(e^h-1)\epsilon_\theta(x_s,s).$$

Now substitute the clean estimate into deterministic DDIM. The noise coefficient becomes $$\sigma_t-\alpha_t\sigma_s/\alpha_s$$, exactly $$-\sigma_t(e^h-1)$$. We have recovered the DDIM update [[3]](https://arxiv.org/abs/2010.02502) from the integral.

For the second-order midpoint variant we use the first formula to advance by $$h/2$$, reevaluate the model and take the full step **from the original point** with that estimate. For smooth trajectories this recovers the first derivative contribution to the required order.

~~~python
def step(x,l,h,model,order):
    a,_ = coeff(l)
    b,s = coeff(l+h)
    eps = model(x,l)
    if order==2:
        m,r = coeff(l+h/2)
        u = m/a*x-r*expm1(h/2)*eps
        eps = model(u,l+h/2)
    return b/a*x-s*expm1(h)*eps
~~~

The function expm1 computes $$e^h-1$$ accurately for small $$h$$. Our coeff function assumes $$\alpha^2+\sigma^2=1$$. If a model accepts training indices, map $$\lambda$$ back to model time. Passing $$\lambda$$ directly is appropriate only when the model expects it.

## Measuring error without training a model

Choose zero-mean Gaussian data of variance 0.25. At every time its variance is $$V=0.25\alpha^2+\sigma^2$$, so the optimal noise estimate is $$\sigma x/V$$. This one-dimensional deterministic flow preserves standardized position. Starting at $$x_s=1$$, the exact answer is $$\sqrt{V_t/V_s}$$.

![Uniform grid from −3 to 3 in λ. Both axes on the right are logarithmic. Cost is measured in model evaluations.](/assets/img/notes/solver.png)
_Uniform grid from −3 to 3 in λ. Both axes on the right are logarithmic. Cost is measured in model evaluations._

At 8 evaluations the first-order absolute error is 0.0851 and the second-order error is 0.0901. First order narrowly wins. At 32 evaluations the errors become 0.0228 and 0.00465. At 64 the second-order error falls to 0.00113. Once intervals are small enough, halving the step nearly quarters the second-order error.

**Try it.** Change the data variance in both gaussian and the reference function sd. Does the crossover move? This test isolates numerical error on one ODE. Image models also involve prediction errors and real network latency.

## Run the experiment

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read dpm_solver.py](/assets/lab/dpm_solver.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python dpm_solver.py
~~~

## References

1. Lu et al. (2022). [DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps](https://arxiv.org/abs/2206.00927).
2. Song et al. (2021). [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456).
3. Song, Meng & Ermon (2021). [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502).

[← Score SDE](/en/posts/sde/)　·　[EDM →](/en/posts/edm_diff/)
