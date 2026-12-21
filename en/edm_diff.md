---
title: EDM — What should a network learn when noise is almost zero?
description: EDM separates input scale, residual targets, training noise and sampling grids. We derive each scaling coefficient.
date: '2026-12-20'
lang: en
math: true
last_modified_at: '2026-12-21'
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

## If the residual is uncorrelated with the input, what is left to learn?

Call the unnormalized residual $$r=y-c_{\rm skip}x$$. We can check the coefficient choice without a network or optimizer. Take its covariance with the input.

$$\mathbb E[rx]=\mathbb E[yx]-c_{\rm skip}\mathbb E[x^2]=d^2-\frac{d^2}{d^2+\sigma^2}(d^2+\sigma^2)=0.$$

If the data are Gaussian too, the residual and input form a jointly Gaussian pair. Zero covariance then implies independence. In that case the optimal residual network returns zero for every input. All denoising comes from the skip path.

Now change the clean distribution to two points, $$y\in\{-d,d\}$$ with equal probability. The variance stays the same. Divide the likelihoods of the two alternatives after observing $$x$$.

$$\frac{p(d\mid x)}{p(-d\mid x)}=\exp(2dx/\sigma^2),\qquad \mathbb E[y\mid x]=d\tanh(dx/\sigma^2).$$

At $$d=\sigma=0.5$$ and $$x=2$$ the skip path returns 1. The largest possible clean value is just 0.5. The posterior mean is about 0.4997. The network must learn a correction of about −0.5003 before division by the output coefficient. Zero covariance still holds. We have found a nonlinear dependency that linear regression misses.

<div class="note-lab" data-topic="edm_diff"></div>

The horizontal coordinate is $$\log_{10}\sigma$$. Move from −3 to 1. At low noise the skip path approaches the identity and the correction scale approaches $$\sigma$$. At high noise the skip path approaches zero and the correction scale approaches $$d$$. The two curves show coefficients and need not sum to one.

### Choosing the wrong data scale

~~~python
def edm_diff():
    y,z = torch.randn(2,100000)
    y = .5*y
    for s in (.01,.5,5.):
        x = y+s*z
        for d in (.5,1.):
            u = sqrt(d*d+s*s)
            target = (y-(d/u)**2*x)/(s*d/u)
            stats = torch.stack([x/u,target])
            print(s,d,stats.std(1).tolist(), torch.corrcoef(stats)[0,1].item())
~~~

At $$\sigma=0.5$$ with the correct data scale of 0.5, the two measured standard deviations are about 1.001 and 1.003. Tell the model that the scale is 1 and they change to 0.633 and 0.923. Input–target correlation becomes −0.511. The learned function must now undo some excessive copying.

If you switch from pixels to autoencoder latents, measure the features after all preprocessing used in training. Plot per-channel standard deviations. One global value can hide channels ten times larger than others.

## Two noise distributions that are easy to confuse

During training EDM draws log noise from a normal distribution. One image configuration in the paper uses mean −1.2 and standard deviation 1.2. The weight $$\lambda=1/c_{\rm out}^2$$ makes squared denoiser error equal to squared normalized residual error. For a batch, store sigma as B × 1 × 1 × 1 to avoid broadcasting along image width.

At sampling time we instead choose a sequence of points to visit. With $$v_i=i/(N-1)$$, the following schedule spaces points uniformly in the $$\rho$$-th root coordinate. Append zero as the final destination.

$$\sigma_i=\left[(1-v_i)\sigma_{\max}^{1/\rho}+v_i\sigma_{\min}^{1/\rho}\right]^\rho.$$

### What does the optimizer see at low noise?

Write the network target for one example as $$F^*=(y-c_{\rm skip}x)/c_{\rm out}$$. This parameterization satisfies the identity

$$\underbrace{\left(\frac1{\sigma^2}+\frac1{d^2}\right)}_{\lambda(\sigma)}\|D_\theta-y\|^2=\|F_\theta-F^*\|^2.$$

The weight on the left diverges as noise approaches zero. But denoiser error carries a factor $$c_{\rm out}^2$$ that shrinks at the same rate for a fixed normalized residual. Applying that weight once more to an **already normalized** network loss changes the objective.

Under the training distribution above the median noise is $$e^{-1.2}\approx0.301$$. About 68% of draws lie between $$e^{-2.4}$$ and 1. This follows from the normal distribution on log noise. Compare that with the median of ten positive points from the code below. It is set by the grid endpoints and $$\rho$$.

~~~python
def grid(n,rho=7.):
    u = torch.linspace(0,1,n,dtype=torch.float64)
    return torch.cat([((1-u)*4**(1/rho)+u*.002**(1/rho))**rho,u[:1]])
~~~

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

## Where does the trajectory bend most?

For Gaussian data we know that a point starting at standardized position $$k$$ follows $$x(\sigma)=k\sqrt{d^2+\sigma^2}$$. Differentiate twice.

$$x'(\sigma)=\frac{k\sigma}{\sqrt{d^2+\sigma^2}},\qquad x''(\sigma)=\frac{kd^2}{(d^2+\sigma^2)^{3/2}}.$$

At the high-noise end the slope is nearly constant. Near zero the magnitude of the second derivative approaches $$\lvert k\rvert/d$$. Euler’s local error contains the factor $$x''(\sigma)\Delta\sigma^2/2$$. This gives a concrete reason to try smaller intervals near the clean end. The best $$\rho$$ still depends on the denoiser and evaluation budget.

[Algorithm 2 of EDM](https://arxiv.org/abs/2206.00364) also tests *churn*. If we deliberately back up from $$\sigma$$ to $$\hat\sigma>\sigma$$ before denoising, then with unit noise multiplier we add independent noise of standard deviation $$\sqrt{\hat\sigma^2-\sigma^2}$$. Moving from 3 to 5 requires 4. This follows from addition of variances. Our deterministic sampler keeps the Euler–Heun comparison free of this additional randomness.

## Run the experiment

[Download diagnostics.py](/assets/lab/diagnostics.py) for the additional check above. It requires only PyTorch.

~~~bash
python diagnostics.py edm_diff
~~~

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read edm.py](/assets/lab/edm.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python edm.py
~~~

## References

1. Karras et al. (2022). [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364).
2. Song et al. (2021). [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456).

[← DPM-Solver](/en/posts/dpm_solver/)　·　[StyleTTS 2 →](/en/posts/style_tts/)
