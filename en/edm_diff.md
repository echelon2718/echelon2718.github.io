---
title: EDM — What should a network learn when noise is almost zero?
description: EDM separates input scale, residual targets, training noise and sampling grids. We derive each scaling coefficient.
date: '2026-12-20'
lang: en
math: true
toc: true
permalink: /en/posts/edm_diff/
layout: post
is_translation: true
---

[Bahasa Indonesia](/posts/edm_diff/)　·　[Series index](/en/posts/welcome/)

**07 / 09**　Elucidated Diffusion Models

Take two copies of a flower photograph. Add a little noise to the first and a hundred times as much to the second. If both enter the same network, does it make sense to give the network exactly the same job in each case?

On the first photograph we can retain nearly every pixel. On the second, copying the input would pass through most of the noise. Karras et al. [[1]](https://arxiv.org/abs/2206.00364) formalize this decision through *preconditioning*. We can derive it from a small regression problem.

## How much of the input should we copy?

Let $$y$$ be a centered data coordinate of variance $$d^2$$, where $$d=\sigma_{\rm data}$$. We observe $$x=y+\sigma z$$ with independent standard normal noise. If our only allowed prediction is $$cx$$, its mean squared error is

$$R(c)=(1-c)^2d^2+c^2\sigma^2.$$

Setting its derivative to zero gives $$c_{\rm skip}=d^2/(d^2+\sigma^2)$$. This argument requires only second moments. For more complex image distributions, the network can exploit spatial structure missed by the linear prediction.

Define $$u=\sqrt{d^2+\sigma^2}$$. The input standard deviation is $$u$$ and the optimal linear residual has standard deviation $$\sqrt{R(c_{\rm skip})}=\sigma d/u$$. Normalizing each by its own scale gives the network an input and target with variance near one.

$$D_\theta(x,\sigma)=\frac{d^2}{u^2}x+\frac{\sigma d}{u}F_\theta\left(\frac{x}{u},\frac{\log\sigma}{4}\right).$$

Logarithmic noise conditioning is an EDM design choice. The other three amplitude coefficients follow from the variance calculation. At $$d=\sigma=0.5$$, half the input passes through, the output multiplier is about 0.354 and the network input multiplier is about 1.414.

~~~python
def precondition(x,s,net,d=.5):
    c = (s*s+d*d).sqrt()
    skip,out = (d/c)**2, s*d/c
    return skip*x+out*net(x/c,s.log()/4)
~~~

![Left, coefficients as noise changes. Right, two ways to allocate the same ten positive noise levels.](/assets/img/notes/edm.png)
_Left, coefficients as noise changes. Right, two ways to allocate the same ten positive noise levels._

## Two noise distributions that are easy to confuse

During training EDM draws log noise from a normal distribution. One image configuration in the paper uses mean −1.2 and standard deviation 1.2. The weight $$\lambda=1/c_{\rm out}^2$$ makes squared denoiser error equal to squared normalized residual error. For a batch, store sigma as B × 1 × 1 × 1 to avoid broadcasting along image width.

At sampling time we instead choose a sequence of points to visit. With $$v_i=i/(N-1)$$, the following schedule spaces points uniformly in the $$\rho$$-th root coordinate. Append zero as the final destination.

$$\sigma_i=\left[(1-v_i)\sigma_{\max}^{1/\rho}+v_i\sigma_{\min}^{1/\rho}\right]^\rho.$$

## Why is the last step special?

Substitute added variance $$r=\sigma^2$$ into the probability flow ODE [[2]](https://arxiv.org/abs/2011.13456). The denoiser–score identity gives $$s=(D-x)/\sigma^2$$. The chain rule yields $$dx/d\sigma=-\sigma s=(x-D)/\sigma$$. Heun takes a tentative Euler step, evaluates the slope there and averages the two slopes.

~~~python
def integrate(x,sigmas,denoise,heun=True):
    for s,t in zip(sigmas[:-1],sigmas[1:]):
        slope = (x-denoise(x,s))/s
        y = x+(t-s)*slope
        if heun and t>0:
            slope2 = (y-denoise(y,t))/t
            y = x+(t-s)*(slope+slope2)/2
        x = y
    return x
~~~

When the destination is zero the second evaluation would divide by zero. We use Euler on the last interval. The program tests Gaussian data with $$d=0.5$$. Linear regression is already optimal, so we can replace the residual network with zero and know the exact answer.

Start one standard deviation from the center at $$\sigma=4$$. The target is 0.5. With 10 positive levels Euler gives 0.4206 and Heun 0.5298. Heun needs 19 evaluations, though. With 20 evaluations Euler reaches 0.4607. That second comparison is closer in cost.

**Try it.** Set rho to one and measure the error again. This experiment uses deterministic sampling. EDM’s optional *churn* injects extra noise over a selected range and needs its own evaluation.

## Run the experiment

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read edm.py](/assets/lab/edm.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python edm.py
~~~

## References

1. Karras et al. (2022). [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364).
2. Song et al. (2021). [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456).

[← DPM-Solver](/en/posts/dpm_solver/)　·　[StyleTTS 2 →](/en/posts/style_tts/)
