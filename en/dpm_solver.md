---
title: DPM-Solver — Which part of sampling actually needs an approximation?
description: DPM-Solver separates known dynamics from network predictions. We calculate when an extra evaluation pays off.
date: '2026-12-20'
lang: en
math: true
last_modified_at: '2026-12-21'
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

## Which part needs an approximation?

Suppose the network returned the number 2 everywhere along the path. In ordinary time the right-hand side of the differential equation would still change as the signal and noise coefficients changed. In our last integral all of that variation is known analytically. We only have to approximate changes in the network’s answer.

Write $$E(u)=\epsilon_\theta(x_{\lambda_s+u},\lambda_s+u)$$. The derivative of $$E$$ includes variation through both the input and the clock. Comparing predictions at different times on a fixed image would miss one contribution.

$$E'(0)=\partial_\lambda\epsilon_\theta+J_x\epsilon_\theta\frac{dx}{d\lambda}\bigg|_{\lambda_s}.$$

A Taylor expansion along the solution gives $$E(u)=E(0)+uE'(0)+O(u^2)$$. Substitute this into the integral and use $$\alpha_t e^{-\lambda_t}=\sigma_t$$. We can compute both resulting coefficients without the model.

$$\begin{aligned}M_0&=\int_0^h e^{h-u}\,du=e^h-1,\\ M_1&=\int_0^h ue^{h-u}\,du=e^h-1-h.\end{aligned}$$

To check signs take $$h=1$$ and $$E(u)=u$$. The initial prediction is zero. The integral contributes $$-\sigma_t(e-2)$$ to the endpoint. A method returning zero here has missed the change along the path.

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

### How can one more prediction raise the order?

Multiply the midpoint prediction by $$M_0$$. It assigns the first derivative a coefficient of $$hM_0/2$$. Compare that with $$M_1$$.

$$\frac h2M_0=\frac{h^2}2+\frac{h^3}4+O(h^4),\qquad M_1=\frac{h^2}2+\frac{h^3}6+O(h^4).$$

They agree through second order. We only have an approximate midpoint state from a first-order step, but its local error is $$O(h^2)$$. If the network is Lipschitz in the state, the resulting prediction error is also $$O(h^2)$$. Multiplication by $$M_0=O(h)$$ puts that contribution at third order.

Over a fixed interval the step count is inversely proportional to $$h$$. Under suitable stability and smoothness assumptions [1], accumulating third-order local errors gives second-order global error. On a very coarse grid the constants in front of those errors can still decide the winner.

## Measuring error without training a model

Choose zero-mean Gaussian data of variance 0.25. At every time its variance is $$V=0.25\alpha^2+\sigma^2$$, so the optimal noise estimate is $$\sigma x/V$$. This one-dimensional deterministic flow preserves standardized position. Starting at $$x_s=1$$, the exact answer is $$\sqrt{V_t/V_s}$$.

![Uniform grid from −3 to 3 in λ. Both axes on the right are logarithmic. Cost is measured in model evaluations.](/assets/img/notes/solver.png)
_Uniform grid from −3 to 3 in λ. Both axes on the right are logarithmic. Cost is measured in model evaluations._

At 8 evaluations the first-order absolute error is 0.0851 and the second-order error is 0.0901. First order narrowly wins. At 32 evaluations the errors become 0.0228 and 0.00465. At 64 the second-order error falls to 0.00113. Once intervals are small enough, halving the step nearly quarters the second-order error.

**Try it.** Change the data variance in both gaussian and the reference function sd. Does the crossover move? This test isolates numerical error on one ODE. Image models also involve prediction errors and real network latency.

## What if every prediction is 2% too large?

Replace $$\epsilon^*$$ with $$1.02\epsilon^*$$ in every evaluation. Keep the exact solution of the original system as the target. Before moving the control, predict whether the error will keep falling as we add evaluations.

<div class="note-lab" data-topic="dpm_solver"></div>

~~~python
def dpm_solver():
    # Controlled scale bias in the exact Gaussian noise prediction
    def coeff(l):
        s = 1/sqrt(1+exp(2*l))
        return exp(l)*s, s
    def sd(l):
        a,s = coeff(l)
        return sqrt(.25*a*a+s*s)
    def eps(x,l):
        return coeff(l)[1]*x/sd(l)**2
    target = sd(3)/sd(-3)
    for bias in (0.,.02):
        for n in (8,32,128,512):
            x,h = 1.,6/n
            for i in range(n):
                l = -3+i*h
                a = coeff(l)[0]
                m,r = coeff(l+h/2)
                b,s = coeff(l+h)
                u = m/a*x-r*expm1(h/2)*(1+bias)*eps(x,l)
                x = b/a*x-s*expm1(h)*(1+bias)*eps(u,l+h/2)
            print(bias,2*n,round(abs(x-target),7))
~~~

At 16 evaluations the biased solver lands closer to the target, with error 0.01066 versus 0.01973. At 64 evaluations it gets 0.03438 versus 0.00113. By 1,024 evaluations the biased model’s error approaches 0.03572. How could a more accurate solve land farther away?

Call the numerical result $$\hat x_N$$, the exact solution with the biased network $$x_\theta$$ and the ideal endpoint $$x^*$$. Add and subtract the same quantity.

$$\hat x_N-x^*=(\hat x_N-x_\theta)+(x_\theta-x^*).$$

These signed errors can cancel. Refining the grid drives only the first term to zero for a convergent solver. To measure it on a real model, construct a high-resolution reference trajectory using identical weights, conditioning and initial state. Double the resolution again to check the reference itself has stabilized.

### What changes under guidance?

Under the convention $$\epsilon_g=\epsilon_u+w(\epsilon_c-\epsilon_u)$$, setting $$w=1$$ gives the conditional prediction. For $$w>1$$ the difference is amplified, including any error in that difference. [DPM-Solver++](https://arxiv.org/abs/2211.01095) formulates the integral using clean-data predictions and studies stability at high guidance.

When comparing costs, report effective batch size and latency too. Two branches can share a single call by doubling the batch. Python call counts may agree while memory and compute differ.

## Run the experiment

[Download diagnostics.py](/assets/lab/diagnostics.py) for the additional check above. It requires only PyTorch.

~~~bash
python diagnostics.py dpm_solver
~~~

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
