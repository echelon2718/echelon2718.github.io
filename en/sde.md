---
title: Score SDE — How can different paths produce the same distribution?
description: Reverse Brownian motion, locate the factor of one half in the probability flow ODE and measure finite-step error.
date: '2026-12-20'
lang: en
math: true
last_modified_at: '2026-12-21'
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

## Connecting two forward processes through exact solutions

How do we make a training example at time 0.7 without simulating a Brownian path all the way there? For the first process write $$B(t)=\int_0^t\beta(u)\,du$$. Multiply the state by the integrating factor $$e^{B(t)/2}$$. Its derivative cancels the drift.

$$e^{B(t)/2}X_t=X_0+\int_0^t e^{B(u)/2}\sqrt{\beta(u)}\,dW_u.$$

The integral on the right is a limit of sums of independent Gaussian increments with deterministic weights. Its variance is the integral of the squared weights, $$\int_0^t e^{B(u)}\beta(u)\,du=e^{B(t)}-1$$. Divide through by the integrating factor.

$$X_t\mid X_0\sim\mathcal N\left(e^{-B(t)/2}X_0,(1-e^{-B(t)})I\right).$$

We recover the DDPM quantity $$\bar\alpha_t=e^{-B(t)}$$. The name *variance preserving* (VP) means an identity initial covariance stays identity. With initial variance 4 and $$e^{-B(t)}=0.25$$, the marginal variance actually becomes $$4(0.25)+0.75=1.75$$.

The second process, *variance exploding* (VE), has zero drift. If $$g(t)^2=d\sigma(t)^2/dt$$, the added variance is $$\sigma(t)^2-\sigma(0)^2$$. Dropping the initial term changes the kernel when $$\sigma(0)>0$$. Below we choose a clock that measures this added variance directly.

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

## Checking the sign with Bayes’ rule

Hide the reverse SDE formula for a moment. We will predict the previous state directly from the joint distribution. Write $$V=1+r$$ and take $$0<h\le r$$. Going forward, the current state equals the previous one plus independent noise of variance $$h$$. Their covariance must equal the previous variance, $$V-h$$.

$$\begin{pmatrix}X_{r-h}\\ X_r\end{pmatrix}\sim\mathcal N\left(0,\begin{pmatrix}V-h&V-h\\V-h&V\end{pmatrix}\right).$$

Gaussian regression gives a coefficient of $$(V-h)/V$$. Subtract the variance explained by regression from the earlier variance to get the residual variance.

$$X_{r-h}\mid X_r=x\sim\mathcal N\left(x-\frac{h}{V}x,\ h-\frac{h^2}{V}\right).$$

Plug in $$r=3$$, $$h=1$$ and $$x=2$$. The previous mean is 1.5. Euler–Maruyama moves the point to the correct mean but injects variance 1 where only 0.75 is needed. Taking smaller steps suppresses the extra variance because it is quadratic in $$h$$.

## Separating sampling fluctuations from discretization error

Let $$U_j$$ denote the algorithm’s actual variance on the grid $$r_j=jh$$. The drift coefficient uses the target variance $$1+jh$$ because we supply the exact score. These variances can differ as soon as the first step finishes.

$$U_{j-1}=\left(1-\frac{ch}{1+jh}\right)^2U_j+bh.$$

Choose $$(c,b)=(1,1)$$ for the SDE, $$(1/2,0)$$ for the ODE and $$(1,0)$$ for the noise-deletion experiment. We can run this equation without a single random draw.

<div class="note-lab" data-topic="sde"></div>

~~~python
def sde():
    for steps in (4,16,128):
        delta = 3/steps
        for c,noise in [(1.,True),(.5,False),(1.,False)]:
            var = 4.
            for j in range(steps,0,-1):
                var *= (1-c*delta/(1+j*delta))**2
                if noise:
                    var += delta
            print(steps,c,noise,round(var,6))
~~~

With four steps the expected SDE result is 1.4359. The gap from 1.424 above comes from finite sampling. The gap from the target of 1 survives even with infinitely many samples. Notice also why deleting noise stays at 0.25. The factors $$(1+(j-1)h)/(1+jh)$$ telescope when multiplied.

### Density along an ODE path

For a deterministic flow with velocity $$v$$, expand the product derivative in the continuity equation. Following a particle adds $$v\cdot\nabla\log p$$ to the partial time derivative.

$$\frac{d}{dr}\log p_r(x_r)=-\nabla\cdot v(x_r,r)=-\frac1{2(1+r)}.$$

Integrating from 3 to 0 increases log density by $$\log 2$$. Check this by comparing Gaussian density at 2 with standard deviation 2 against density at 1 with standard deviation 1. The standardized positions agree, yet the second density doubles. This links volume compression to likelihood evaluation in the probability flow ODE [1].

## Run the experiment

[Download diagnostics.py](/assets/lab/diagnostics.py) for the additional check above. It requires only PyTorch.

~~~bash
python diagnostics.py sde
~~~

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read sde.py](/assets/lab/sde.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python sde.py
~~~

## References

1. Song et al. (2021). [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456).
2. Anderson (1982). [Reverse-time diffusion equation models](https://www.sciencedirect.com/science/article/pii/0304414982900515).

[← NCSN](/en/posts/ncsn/)　·　[DPM-Solver →](/en/posts/dpm_solver/)
