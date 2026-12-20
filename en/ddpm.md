---
title: DDPM — How does predicting noise teach a model to draw flowers?
description: We start with one pixel, derive the DDPM update and train a small U-Net on photographs of flowers.
date: '2026-12-20'
lang: en
math: true
toc: true
permalink: /en/posts/ddpm/
layout: post
is_translation: true
---

[Bahasa Indonesia](/posts/ddpm/)　·　[Series index](/en/posts/welcome/)

**01 / 09**　Denoising Diffusion Probabilistic Models

Suppose I give you 196,608 random numbers and ask you to arrange them into a 256 × 256 RGB image. What are the odds that you get a sunflower? Now take a real photograph of a sunflower and shuffle its pixels. Every color we need is still there. Where did the flower go?

We destroyed the relationships between pixels. A yellow pixel on a petal tells us something about the color next to it. Shuffling preserves the histogram and removes that clue. A generative model needs to capture such regularities to draw plausible new samples.

![Four trajectories from our trained model. Read each row from left to right. Patches of color become coherent even where individual petals remain hard to distinguish.](/assets/img/notes/reverse.png)
_Four trajectories from our trained model. Read each row from left to right. Patches of color become coherent even where individual petals remain hard to distinguish._

## Why corrupt an image on purpose?

Let $$x_0$$ denote a clean image drawn from $$p_{\rm data}$$. Giving that distribution a name does little to tell us how to sample it. We do know how to sample a standard normal. Could we connect the two distributions with a sequence of small changes? This is the diffusion idea introduced by Sohl-Dickstein et al. [[1]](https://proceedings.mlr.press/v37/sohl-dickstein15.html) and developed by Ho et al. in DDPM [[2]](https://arxiv.org/abs/2006.11239).

> For a continuous variable, the density at a point can exceed one. Integrating it over a region gives a probability. We speak of *likelihood* when we hold the observation fixed and treat the same expression as a function of model parameters.

At step $$t$$, draw independent noise $$z_t\sim\mathcal N(0,I)$$. Set $$0<\beta_t<1$$ and $$\alpha_t=1-\beta_t$$.

$$x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}z_t.$$

Why the square roots? If both independent terms have unit variance, the variance after scaling and adding is $$\alpha_t+\beta_t=1$$. Real image variance may differ. With a long enough schedule the contribution from the original image shrinks and the noise variance approaches one.

## A hundred steps in one operation

Substitute the first step into the second.

$$x_2=\sqrt{\alpha_2\alpha_1}x_0+\sqrt{\alpha_2\beta_1}z_1+\sqrt{\beta_2}z_2.$$

The last two terms are independent Gaussians with total variance $$\alpha_2(1-\alpha_1)+1-\alpha_2=1-\alpha_2\alpha_1$$. Repeating this argument gives $$\bar\alpha_t=\prod_{i=1}^t\alpha_i$$. For a chosen time, a single sample $$\epsilon\sim\mathcal N(0,I)$$ suffices.

$$x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon.$$

For a pixel of 0.8, $$\bar\alpha_t=0.36$$ and noise of −0.5, the observation becomes $$0.6(0.8)+0.8(-0.5)=0.08$$. That 0.08 alone cannot tell us whether the original pixel was bright. Nearby pixels narrow the possibilities.

## How do we reverse a random process?

During training we know $$x_0$$. Bayes’ rule lets us work backwards one step. Write $$a=\bar\alpha_t$$ and $$b=\bar\alpha_{t-1}$$. Multiply the forward transition likelihood by the previous marginal.

$$q(x_{t-1}\mid x_t,x_0)\propto q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0).$$

Both are Gaussian in the unknown variable. The quadratic coefficient in the exponent gives precision $$\alpha_t/\beta_t+1/(1-b)$$. Invert it for the posterior variance. Multiplying the linear coefficient by that variance gives the mean.

$$\tilde\beta_t=\beta_t\frac{1-b}{1-a},\qquad \tilde\mu_t=\frac{\sqrt b\,\beta_t x_0+\sqrt{\alpha_t}(1-b)x_t}{1-a}.$$

At generation time we lack $$x_0$$. Notice that if we knew the noise, we could solve the forward equation for $$x_0$$. We train a network to estimate that noise.

$$\hat x_0=\frac{x_t-\sqrt{1-a}\,\epsilon_\theta(x_t,t)}{\sqrt a}.$$

For two Gaussians of equal variance, the model-dependent part of their Kullback–Leibler (KL) divergence is proportional to the squared distance between their means. Substitution turns it into a time-weighted squared noise error. DDPM’s *simple loss* [2, Eq. 14] drops that weight for uniformly sampled training steps. The full variational bound treats the final reconstruction term separately.

~~~python
def objective(net,x0,abar):
    t = torch.randint(len(abar),(len(x0),),device=x0.device)
    eps = torch.randn_like(x0)
    a = abar[t,None,None,None]
    xt = a.sqrt()*x0 + (1-a).sqrt()*eps
    return F.mse_loss(net(xt,t),eps)
~~~

Images have shape **B × 3 × 32 × 32**. Adding three singleton dimensions lets PyTorch broadcast one coefficient across every channel and pixel of an image. Python index 0 denotes the first noisy step. Squared error is minimized by the conditional mean $$\mathbb E[\epsilon\mid x_t,t]$$. This explains why training works even when many clean images could produce the same noisy observation.

## From photographs to new samples

Download [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) [[4]](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) and extract 102flowers.tgz. Shuffle the file list with seed 17 and take the first 1,024 images without labels. This demonstration uses a subset and does not evaluate the official splits.

~~~bash
python flowers.py jpg --limit 1024 --steps 3000 --batch 16 --device cpu
~~~

Our small U-Net appends eight channels of time embeddings to the three RGB channels. Resolution falls from 32 to 16 to 8. On the way back up, skip connections concatenate encoder features at matching resolutions to recover spatial detail. We use a 100-step cosine schedule [[3]](https://arxiv.org/abs/2102.09672), AdamW at 0.001 and an exponential moving average (EMA) of the weights with decay 0.99.

~~~python
def sample(net, beta, abar, x, snapshots=None):
    for i in reversed(range(len(beta))):
        a = abar[i]
        prev = abar[i-1] if i else x.new_tensor(1.)
        t = torch.full((len(x),),i,device=x.device,dtype=torch.long)
        clean = ((x-(1-a).sqrt()*net(x,t))/a.sqrt()).clamp(-1,1)
        mean = (prev.sqrt()*beta[i]*clean +
                (1-beta[i]).sqrt()*(1-prev)*x)/(1-a)
        var = beta[i]*(1-prev)/(1-a)
        x = mean + var.sqrt()*torch.randn_like(x) if i else clean
        if snapshots is not None and i in (75,50,25,0):
            snapshots.append(x.cpu())
    return x
~~~

At each step we clip the clean estimate to the normalization range [−1, 1], substitute it into the posterior mean and add noise with the corresponding variance. The last step returns the clean estimate. Adding noise again here would corrupt the output.

![CPU run with PyTorch 2.8. The green line averages 100 updates. The right panel shows the entire generated batch for seed 77.](/assets/img/notes/loss.png)
_CPU run with PyTorch 2.8. The green line averages 100 updates. The right panel shows the entire generated batch for seed 77._

Mean squared error (MSE) fell from 0.469 over the first 100 updates to 0.115 over the last 100. Look at the right panel. Some color patterns are recognizable, but identifying a flower species is still difficult. MSE measures how well the network predicts noise across a mixture of difficulties. It cannot tell us whether an image looks realistic or reproduces a training example.

**Try it.** Compare the three sample files produced by the program. The initial noise is held fixed across checkpoints. To investigate memorization, inspect the nearest training neighbors of each sample and compare distances with those for deliberately held-out photographs.

## Run the experiment

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read flowers.py](/assets/lab/flowers.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python flowers.py jpg --device cpu
~~~

Put the jpg dataset folder next to flowers.py. The results directory contains samples and weights from the run above.

## References

1. Sohl-Dickstein et al. (2015). [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://proceedings.mlr.press/v37/sohl-dickstein15.html).
2. Ho, Jain & Abbeel (2020). [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
3. Nichol & Dhariwal (2021). [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672).
4. Nilsback & Zisserman (2008). [Automated Flower Classification over a Large Number of Classes · Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/).

[Index](/en/posts/welcome/)　·　[Discrete-Time Diffusion →](/en/posts/discretediff/)
