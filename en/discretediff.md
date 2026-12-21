---
title: Discrete diffusion — From Gaussian noise to masked tokens
description: From Gaussian chains to D3PM and masked diffusion. Derive the loss, train a Transformer and predict when parallel sampling fails.
date: '2026-12-20'
lang: en
math: true
last_modified_at: '2026-12-21'
toc: true
permalink: /en/posts/discretediff/
layout: post
is_translation: true
---

[Bahasa Indonesia](/posts/discretediff/)　·　[Series index](/en/posts/welcome/)

**02 / 09**　DDPM · D3PM · Masked diffusion · CTMC

**Jump to**　[D3PM](#the-d3pm-posterior-in-three-lines) · [PyTorch experiment](#a-complete-experiment-with-64-strings) · [Five samplers](#what-a-loss-curve-cannot-tell-you) · [Continuous time](#replacing-probabilities-with-rates)

When we add noise to a flower photograph a hundred times, what did we divide into a hundred parts? Have we also limited the intensity of each pixel to a hundred possible values? Let us work through three steps by hand.

A second problem interests me even more. Take the six letters **ABCCBA**. A model can almost always recover the final A when we show it the first A. Hide every letter and the same model produces just **1.50%** valid sequences in one call. Arrange six calls differently and it reaches **99.40%**. All the weights stay fixed.

We will predict the first figure before inspecting the training run. To understand the second, separate three decisions. When can the process change? Which states can it visit? When two positions change simultaneously, can the decision at one position inform the other?

## One clock, two kinds of state

In DDPM [[1]](https://arxiv.org/abs/2006.11239), time moves from 0 to 1, 2 and so on up to $$T$$. The original image may be stored as 8-bit integers. After normalization and Gaussian corruption we model each coordinate as real-valued. Discrete time and continuous states coexist.

Fix one pixel at $$x_0=1$$ and choose $$\beta=(0.1,0.2,0.3)$$. Each step multiplies the previous signal by $$\sqrt{1-\beta_t}$$. The surviving signal power therefore follows a product.

$$\bar\alpha_3=(0.9)(0.8)(0.7)=0.504.$$

With the starting pixel fixed, its conditional mean becomes $$\sqrt{0.504}\approx0.710$$ and the variance is 0.496. Adding the three betas would give 0.6. The difference arises because later steps attenuate earlier noise too. Across 100,000 simulations the accompanying code gives a mean of 0.712 and a variance of 0.494.

![Left, squared signal coefficient and noise variance. Right, probabilities of two symbols starting from A.](/assets/img/notes/time.png)
_Left, squared signal coefficient and noise variance. Right, probabilities of two symbols starting from A._

## Writing down the probability of an entire path

Suppose I save the four images from our experiment. How likely was that recording? Answering requires distinguishing the distribution of a frame from the distribution of a sequence of frames. We choose a Markov process. Given the current state, the simulator can generate the next step without reopening any earlier files.

$$q(x_{1:T}\mid x_0)=\prod_{t=1}^{T}q(x_t\mid x_{t-1}).$$

Each factor may have different parameters. The Markov property specifies conditional dependence. In a Gaussian DDPM we can start at any time $$s$$ and jump to $$t>s$$. Dividing cumulative products leaves precisely the factors between the two times.

$$r_{t|s}=\prod_{i=s+1}^t(1-\beta_i)=\frac{\bar\alpha_t}{\bar\alpha_s},\qquad q(x_t\mid x_s)=\mathcal N(\sqrt{r_{t|s}}x_s,(1-r_{t|s})I).$$

In our example the jump from 1 to 3 uses $$0.504/0.9=0.56$$. Using 0.504 here would attenuate the first step twice. This kind of bug survives shape checks.

There is a second subtlety. We could construct images at times 1 and 3 directly from the clean image with independent noise. Both marginals are correct. But conditional on a fixed clean image, fluctuations in the first frame no longer influence the third. The original Markov chain transmits some of those fluctuations. Conditional covariance distinguishes the two.

$$\operatorname{Cov}(x_s,x_t\mid x_0)=\sqrt{r_{t|s}}(1-\bar\alpha_s)I.$$

The original chain gives about 0.0748 per coordinate and independent draws give zero. For training on a single time this may be immaterial. When testing an algorithm that relies on pairs of states it can determine whether the test is valid. We will pick up this distinction in DDIM.

## Why may the training posterior see the answer?

Generation requires $$p_\theta(x_{t-1}\mid x_t)$$. During training we compute $$q(x_{t-1}\mid x_t,x_0)$$. Surely a simulator given the clean image has an easier job?

Yes. The advantage gives us a training target. Fix $$x_t$$ and average over every plausible $$x_0$$. Write $$u=x_{t-1}$$, $$q_0=q(u\mid x_t,x_0)$$ and $$\bar q=q(u\mid x_t)$$. Insert $$\bar q$$ into the log ratio inside the Kullback–Leibler (KL) divergence.

$$\log\frac{q_0(u)}{p_\theta(u\mid x_t)}=\log\frac{q_0(u)}{\bar q(u)}+\log\frac{\bar q(u)}{p_\theta(u\mid x_t)}.$$

After averaging, the first term is independent of network parameters. In the second term, averaging $$q_0$$ over the distribution of $$x_0$$ conditional on $$x_t$$ gives $$\bar q$$. The remaining optimization is exactly the KL between the reverse distribution accessible at generation and our model. Restricting the model to a single Gaussian limits us to its best approximation in that family.

## Why do two steps have different weights?

For a unit-variance signal define the signal-to-noise ratio (SNR). Our three levels give 9.00, 2.57 and 1.02. A difference of one time index hides quite different changes.

$$r_t=\frac{\bar\alpha_t}{1-\bar\alpha_t}.$$

Consider one KL term for $$t\ge2$$ in the variational bound [1,2]. Use the same posterior variance for both Gaussians and predict the clean image. Their means differ by the clean-image error multiplied by the coefficient of $$x_0$$ in the DDPM posterior mean. Writing $$a=\bar\alpha_t$$ and $$b=\bar\alpha_{t-1}$$, the squared coefficient divided by twice the variance gives

$$w_t=\frac{b\beta_t}{2(1-a)(1-b)}=\frac{r_{t-1}-r_t}{2}.$$

The last equality uses $$b\beta_t=b-a$$. Our weights are 3.214 and 0.778. For identical clean-image errors, the first contribution is over four times larger. Switching to noise prediction introduces a factor of $$1/r_t$$ in the squared clean-image error. This is why a discussion of loss weighting must specify the prediction target.

> SNR is infinite at $$t=0$$. The bound treats initial reconstruction and terminal prior matching separately. Our three steps leave substantial signal, so initializing generation from a standard normal would introduce a mismatch.

## Increasing the number of steps without changing the problem

Take a transition with $$\beta=0.36$$. We want two equally strong substeps. Could we use 0.18 and 0.18? That would retain $$0.82^2=0.6724$$ of the signal power. Our target was 0.64. Preserving it requires $$1-\beta'=\sqrt{0.64}=0.8$$, so each beta is actually 0.2.

More generally, choose a decreasing continuous signal-power curve $$A(u)$$ with $$A(0)=1$$. Derive the transitions from adjacent ratios on any grid.

$$\beta_i=1-\frac{A(u_i)}{A(u_{i-1})}.$$

We can now compare 100- and 1,000-step grids with matching marginals at shared times. For a cosine schedule [4], implementations often cap the last beta to avoid division by zero. The terminal signal may therefore be tiny yet positive. [Lin et al.](https://arxiv.org/abs/2305.08891) investigate the consequences of a mismatched endpoint for generation.

Recall the SNR weights. Splitting an interval preserves their sum because the middle SNR cancels. Prediction errors at the two points usually differ. Equal total weight therefore does not imply equal discrete losses. In the continuous limit, under suitable assumptions, we can change the integration variable to SNR as in Kingma et al. [2].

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

## From two letters to a vocabulary of size K

We used A and B so we could write out every path. What happens with 50,000 tokens? Adding a Gaussian number to a token ID assumes the distance between IDs 102 and 103 means something. Renumbering the vocabulary changes none of the sentences it represents. We need transitions defined directly between categories.

Represent category $$i$$ with a one-hot row vector $$e_i$$. Let $$Q_t[i,j]$$ be the probability of moving from $$i$$ to $$j$$ at step $$t$$. Each row is nonnegative and sums to one. After two steps we sum over every possible intermediate symbol. That operation is precisely matrix multiplication.

$$\bar Q_t=Q_1Q_2\cdots Q_t,\quad \bar Q_0=I,\qquad q(x_t=j\mid x_0=i)=(e_i\bar Q_t)_j.$$

Order matters. Imagine that the first transition ignores its input and returns A with probability 0.8. The second flips the letter with probability 0.9. The final probability of A is $$0.8(0.1)+0.2(0.9)=0.26$$. Reverse their order and it becomes 0.8 because the final operation discards all history.

### A large corruption rate can preserve information

Return to the two-letter example. Let $$u_t=P(x_t=A\mid x_0=A)$$ and let each step flip the letter with probability $$\beta$$. We reach A either by keeping A or switching from B. Thus $$u_t=(1-\beta)u_{t-1}+\beta(1-u_{t-1})$$. Subtract one half from each side.

$$u_t-\tfrac12=(1-2\beta)(u_{t-1}-\tfrac12),\qquad u_t=\tfrac12[1+(1-2\beta)^t].$$

<div class="note-lab" data-topic="discretediff"></div>

Move the slider to 0.5. One step removes every clue about the starting letter. Now move it to one. Every symbol changes, yet knowing the parity of time recovers the original letter perfectly. We need to distinguish **how often a token changes** from **how much information remains**.

~~~python
def discretediff():
    # Noncommuting transitions: reset and flip
    reset = tensor([[.8,.2],[.8,.2]])
    flip = tensor([[.1,.9],[.9,.1]])
    prior = tensor([1.,0.])
    first, second = prior@reset@flip, prior@flip@reset
    torch.testing.assert_close(first,tensor([.26,.74]))
    print(first.tolist(), second.tolist())
    for beta in (.2, .45, .9):
        Q = tensor([[1-beta,beta],[beta,1-beta]])
        p = prior@torch.linalg.matrix_power(Q,10)
        assert abs(p[0]-(1+(1-2*beta)**10)/2) < 1e-5
        print(beta, round(p[0].item(), 5))
~~~

## Three kernels and their consequences

### Uniform replacement

In multinomial diffusion [5], define $$U=\mathbf1\mathbf1^\top/K$$. With probability $$\beta_t$$ redraw a symbol uniformly, allowing the same symbol to return. Otherwise retain the current symbol.

$$Q_t=(1-\beta_t)I+\beta_t U.$$

Once a redraw occurs, the symbol is uniform and each later transition preserves that uniformity. Algebraically, $$U^2=U$$. Writing $$a_t=\prod_{i=1}^t(1-\beta_i)$$ gives

$$\bar Q_t=a_t I+(1-a_t)U,\qquad P(x_t=x_0\mid x_0)=a_t+(1-a_t)/K.$$

With four symbols and $$a_t=0.6$$, the probability of observing the original letter is 0.7. Some apparently intact letters were redrawn. In a binary alphabet the effective flip probability for one step is $$\beta_t/2$$. This is why the preceding slider and the redraw parameter have different meanings.

### Erasure with a special symbol

Add a symbol M that never occurs in clean data. Define a matrix $$R$$ whose every row points to M. Once a token enters M it remains there for every later forward step. This is an *absorbing state*.

$$Q_t=(1-\beta_t)I+\beta_t R,\qquad \bar Q_t=a_t I+(1-a_t)R.$$

The algebra looks similar because $$R^2=R$$. But if a letter remains visible, we now know it is genuine. Given the string A[M]C[M]B[M], we only need to infer positions 2, 4 and 6. M tells us **where** information was lost.

![Example masking trajectory at six positions](/assets/img/notes/mask-chain.svg)

*One possible trajectory. Read downward for the forward process and upward for the inference problem the sampler must solve.*

### When the categories have structure

For an 8-bit pixel, moving from intensity 127 to 128 is often more plausible than jumping to 0. D3PM [3] studies transitions that can favor nearby values. Text vocabularies can instead use an embedding-neighborhood graph. Semantic proximity may fail to preserve a critical detail. “Win” and “lose” often occur in similar contexts.

There is a computational cost. At 50,000 symbols a single dense float32 matrix takes 10 decimal GB. Uniform and masking kernels need one coin per position to decide whether corruption occurs and no dense matrix. For a structured kernel also check whether your proposed terminal distribution is reachable from every initial state. Two disconnected components may retain group identity indefinitely.

## The D3PM posterior in three lines

We know the starting token $$i$$ and endpoint $$j$$. The hypothesis is an intermediate token $$k$$. For each candidate, multiply the probability of reaching it by the likelihood that it produces our observation. Divide by the total observation probability.

$$q(x_{t-1}=k,x_t=j\mid x_0=i)=\bar Q_{t-1}[i,k]Q_t[k,j].$$

$$q(x_t=j\mid x_0=i)=\sum_k\bar Q_{t-1}[i,k]Q_t[k,j].$$

$$q(x_{t-1}=k\mid x_t=j,x_0=i)=\frac{\bar Q_{t-1}[i,k]Q_t[k,j]}{\bar Q_t[i,j]}.$$

We need a **row** of the cumulative matrix and a **column** of the final transition. Symmetric transitions can hide a transpose bug. In the earlier asymmetric example, observing A gives posterior probability $$0.08/0.26\approx0.3077$$ that the preceding state was A. Check it with the posterior function above.

At generation, $$i$$ is unknown. One valid parameterization predicts $$\pi_\theta(i\mid x_t)$$ and mixes the separately normalized posteriors for compatible clean candidates.

$$p_\theta(k\mid x_t)=\sum_i\pi_\theta(i\mid x_t)\,q(k\mid x_t,i).$$

Take care with D3PM Eq. 4. The authors use a proportional construction based on joint probabilities, normalizing after summation. In general this changes the effective weights to be proportional to $$\pi_\theta(i\mid x_t)\bar Q_t[i,j]$$. For an observed M under token-independent masking, the second factor is identical for all clean candidates. Both constructions then agree.

## From survival probabilities to revealing a mask

Suppose we jump back from $$t$$ to $$s<t$$ and observe M. The token was either missing already at $$s$$ or was visible then and disappeared later. Because erasure events are nested, their probability difference gives us what we need [6,7].

$$P(x_s=M\mid x_t=M)=\frac{1-a_s}{1-a_t},\qquad r_{s,t}=P(x_s=x_0\mid x_t=M)=\frac{a_s-a_t}{1-a_t}.$$

Choose linear survival $$a_t=1-t/T$$. Each position effectively chooses a deletion time uniformly from 1 through $$T$$. If a position is already hidden at step 8, deletion occurred at one of the first eight steps. Moving one step backwards therefore reveals it with probability 1/8. Jumping straight to step 4 reveals it with probability 4/8.

Keep three probabilities separate. At $$T=12,t=8$$ the marginal probability of being hidden is $$8/12$$. The **forward** probability of erasing a survivor from step 7 is $$1/(12-8+1)=1/5$$. The **reverse** probability of revealing a hidden token at step 8 is $$1/8$$. Each conditions on a different event.

## Why does training reduce to weighted cross-entropy?

For a visible position we copy the token and both reverse distributions agree. Their KL is zero. For a hidden position the answer-aware posterior assigns mass $$1-r$$ to M and $$r$$ to the clean token $$c$$. The model places $$1-r$$ on M and distributes the remainder according to $$\pi_\theta$$. We exclude M from the clean vocabulary.

$$D_{\rm KL}(q\Vert p_\theta)=(1-r)\log 1+r\log\frac{r}{r\pi_\theta(c\mid x_t)}=-r\log \pi_\theta(c\mid x_t).$$

At the first step $$r=1$$ and the reconstruction term takes the same form. At the other endpoint every site is M, so KL against the all-mask prior vanishes. Sum over all times and positions, dividing by length $$L$$ to express loss in nats per original position.

$$\mathcal L=\frac1L\sum_{t=1}^T\mathbb E_q\sum_{i=1}^L\frac{\mathbf1[x_t^i=M]}{t}\left[-\log\pi_\theta(x_0^i\mid x_t)\right].$$

If we sample one time uniformly per example, multiply its contribution by $$T$$. Why not divide by the number of sampled masks? That count is random and sometimes zero. Changing the denominator changes how examples are weighted. Here are the full loss and input construction functions.

~~~python
def forward_noise(clean, t):
    # t: [B, 1], clean: [B, L]. Each site has its own independent coin.
    hidden = torch.rand(clean.shape) < (t / T)
    return clean.masked_fill(hidden, MASK), hidden
~~~

~~~python
def vlb(net, clean):
    t = torch.randint(1, T+1, (len(clean), 1))
    noisy, hidden = forward_noise(clean, t)
    logits = net(noisy)                      # [B,L,K]
    ce = F.cross_entropy(logits.transpose(1, 2), clean, reduction='none')
    return ((T/t) * hidden * ce).mean()      # nats per original site
~~~

Replace the model with a uniform distribution over four letters to test the weighting. At one site the mask indicator has expectation $$t/T$$. Multiplying by $$T/t$$ cancels it, leaving expected loss $$\log 4$$ at every time. If loss grows linearly with time, inspect the implementation.

## A complete experiment with 64 strings

We can return to the opening puzzle. Draw three letters $$U,V,W$$ independently and uniformly from A, B, C, D. Form the sequence $$UVWWVU$$. Exactly $$4^3=64$$ of the $$4^6=4096$$ strings are valid. Every individual position is uniform. All the structure lies in pairwise dependencies.

~~~python
class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(K+1, 32)
        self.pos = nn.Parameter(.2*torch.randn(1, L, 32))
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(32, 4, 64, dropout=0., batch_first=True)
            for _ in range(2)])
        self.head = nn.Linear(32, K)

    def forward(self, ids):
        # Attention is bidirectional. MASK is a valid observation, not padding.
        h = self.token(ids) + self.pos
        return self.head(self.blocks(h))
~~~

We use two Transformer blocks with four attention heads each. Position embeddings let the model distinguish the second position from the fifth. Attention runs in both directions. The mask symbol stays in context and is distinct from padding. The input width is 32 and the four output logits cover only valid letters.

Why give the network no time input? The probability of a particular mask pattern depends on time, but is identical for every compatible clean string. That factor cancels in Bayes’ rule. The network can predict letter posteriors from context. The sampler still needs time to decide when to reveal positions. If deletion depends on token identity this cancellation deserves another look.

[Download masked_palindrome.py](/assets/lab/masked_palindrome.py). Run **python masked_palindrome.py** with PyTorch installed. The script constructs all examples, trains with AdamW for 1,200 updates at batch size 64 and evaluates five samplers on identical weights. We intentionally train on the full population. The experiment asks whether a sampler can express the learned dependencies.

### Reading the network before running the sampler

Feed in A · C · B · with dots indicating masks. The visible partners require positions 2, 4 and 6 to be B, C and A. In our CPU run with seed 23 the network assigned 0.9972, 0.9979 and 0.9977 to these answers. With all positions hidden the four probabilities at position one were approximately 0.271, 0.241, 0.220 and 0.269.

A good predictor should be uncertain when both letters of a pair are missing. Forcing near-certainty in that situation would reduce diversity. Our remaining problem is to make two uncertain decisions agree.

~~~python
@torch.no_grad()
def generate(net, count, mode):
    x = torch.full((count,L), MASK, dtype=torch.long)
    order = torch.rand(count,L).argsort(1)
    groups = {'halves':[1,1,1,0,0,0], 'tied':[1,0,1,0,0,1]}
    steps = dict(parallel=1, finite=T, serial=L, halves=2, tied=2)[mode]
    for t in range(steps,0,-1):
        probs = net(x).softmax(-1)
        token = torch.multinomial(probs.reshape(-1,K),1).view_as(x)
        if mode == 'serial':
            reveal = order == (t-1)
        elif mode in groups:
            reveal = torch.tensor(groups[mode]) == t-1
        else:
            reveal = (x == MASK) & (torch.rand(x.shape) < 1/t)
        x = torch.where(reveal, token, x)
    assert (x != MASK).all()
    return x
~~~

### Three baseline reveal policies

**Parallel.** Sample all positions independently from predictions on the fully masked input. Under uniform marginals, each pair agrees with probability 1/4. All three agree with probability $$(1/4)^3=1.5625\%$$. Even a perfect marginal predictor faces this limitation.

**Twelve-step diffusion.** Each position chooses its own reveal time. A pair has 12 possible times for its first letter and 12 for its second. Only 12 of the 144 combinations coincide. With distinct times, the later letter can copy its partner. With a tie both must guess independently.

$$P(\text{pair correct})=1-\frac1T+\frac1{4T}=1-\frac{3}{4T}.$$

The three pairs are independent under this ideal model, so we cube the result. At 12 steps the analytical prediction is **82.40%**.

![Palindrome validity as the number of steps increases](/assets/img/notes/sampling-collisions.svg)

*The curve is exact for the ideal predictor with independent reveal times. The orange dots are measurements from the trained model.*

**Serial.** Draw a random permutation of the six positions and reveal one position per call. No two decisions occur simultaneously. A perfect conditional predictor therefore generates only valid strings. This alternative policy uses exactly six calls. Merely setting $$T=6$$ on the finite sampler still allows collisions.

## What a loss curve cannot tell you

Each row uses 8,192 draws with evaluation seed 81. NFE counts network evaluations per trajectory. The final column measures total variation distance (TV) between the empirical distribution **among valid strings** and the uniform law over 64 possibilities. TV is zero when the distributions coincide.

| Sampler | NFE | Valid | Coverage | TV |
|:--|--:|--:|--:|--:|
| Parallel | 1 | 1.50% | 53/64 | 0.2993 |
| Finite | 12 | 81.74% | 64/64 | 0.0727 |
| Serial | 6 | 99.40% | 64/64 | 0.0817 |
| Halves | 2 | 99.34% | 64/64 | 0.0757 |
| Tied | 2 | 6.41% | 64/64 | 0.1724 |

Two observations stand out. Finite sampling lands close to the collision prediction. Serial generation produces valid strings more often yet has slightly higher conditional TV. Avoid ranking diversity on that basis alone. The parallel run produced just 123 valid examples, making frequency estimates much noisier. We also have only one training seed.

**How did six evaluations beat twelve?** With a finite grid some steps reveal nothing while others expose both members of a pair at once. The script still calls the model on the whole batch at every step. For much longer sequences one call per token can become expensive. Dependency structure and batching determine the actual cost.

### Could two steps suffice?

For this known palindrome rule, yes. Reveal positions 1, 2, 3 together. They are independent. Reveal 4, 5, 6 only after the network can see the first three decisions. Compare this with revealing 1, 3, 6 followed by 2, 4, 5. The first group collides at 1 and 6. The second collides at 2 and 5. Ideal validity falls to 1/16.

I ran both partitions on the same weights. *Halves* produced **99.34%** valid palindromes. *Tied* managed only **6.41%**, close to the predicted 6.25%. Both spend two evaluations and reveal three letters per evaluation. Holding both quantities fixed lets us isolate what happens when dependent decisions share a step.

## How low can the loss go?

Guess the loss of a perfect network. Pick a position and condition on its being masked at time $$t$$. If its partner is visible, the answer is certain. If the partner is hidden, all four letters are equally likely. The two cases have entropy zero and $$\log 4$$ respectively. The partner is hidden with probability $$t/T$$ because each position gets an independent draw.

We still have to include the probability that the chosen position is masked and the weight in the vlb function. Those factors cancel. Average over time.

$$\mathcal L^*=\frac1T\sum_{t=1}^T\underbrace{\frac{T}{t}\frac{t}{T}}_{1}\frac{t}{T}\log 4=\frac{T+1}{2T}\log 4.$$

At 12 steps we get 0.751 nats per position. The data entropy is only $$\log(64)/6=0.693$$ nats. The difference, $$\log(4)/(2T)$$, has an explanation independent of network capacity. When two partners must be filled in the same step, the factorized model pays for the uncertainty of the same letter twice. One batch can score below 0.751. The bound concerns the expectation over the population, times and mask patterns.

### What carries over to language models?

An autoregressive model can use the chain rule to generate letters left to right. The first three letters each need two random bits. The last three simply copy them. A masked model can sample the same distribution in a different order if it conditions each decision on every previous decision and its predictions are exact. Grouping several decisions into one step requires an additional assumption about conditional independence.

In natural text we rarely know where such pairs lie. Two tokens can each have high marginal entropy and be safe to reveal together if independent. Another pair with identical marginal entropies may require sequential sampling. **How can we select a group if the model reports only per-position marginals?** To test an idea, scramble the three pairs with a fixed permutation, retrain, and see whether your selection rule can recover a good two-step schedule without seeing the permutation.

## What if time is continuous but tokens stay discrete?

We started with images in discrete time and continuous values. Now try the converse. Start a stopwatch and wait for A to turn into B. You can check the watch at 0.31 or 0.314159 seconds. At every instant the letter is still A or B. You have just pictured a *continuous-time Markov chain* (CTMC). [Campbell et al.](https://arxiv.org/abs/2205.14987) use this framework for discrete denoising.

### Replacing probabilities with rates

Suppose over a short interval $$h$$ the probability of moving from A to B is $$2h+o(h)$$ and the reverse probability is $$h+o(h)$$. A rate of two per second makes sense even though a probability of two is impossible. A rate measures probability change per unit time near zero.

Keeping our row-vector convention, collect the rates into a generator $$G$$. Each row sums to zero so probability leaving one category enters others in equal total amount.

$$G=\begin{pmatrix}-2&2\\1&-1\end{pmatrix},\qquad Q(h)=I+hG+o(h).$$

For a whole second the naive substitution $$I+G$$ gives a probability of −1 in the first entry. We must subdivide time. For constant rates the limit of the transition products is the matrix exponential.

$$Q(t)=\lim_{n\to\infty}(I+tG/n)^n=\exp(tG).$$

We can also solve this without matrices. Start at A and write $$u(t)=P(X_t=A)$$. Inflow from B per second is $$1-u$$ while outflow to B is $$2u$$. Thus $$u'=1-3u$$. Subtract the equilibrium value $$1/3$$ and integrate.

$$u(t)=\tfrac13+\tfrac23 e^{-3t}.$$

After one second the probability of being at A is about 0.3665. The probability of **never having left** A is only $$e^{-2}\approx0.1353$$ by the exponential waiting-time law. The difference comes from paths that left and returned. This is the continuous-time version of apparently intact tokens under uniform replacement.

### Where does the score live on a discrete space?

Suppose we now observe category $$i$$. What is the probability we came from $$j\ne i$$? Bayes gives the following identity for $$p_t(i)>0$$.

$$P(X_{t-h}=j\mid X_t=i)=\frac{p_{t-h}(j)Q(h)[j,i]}{p_t(i)}.$$

Divide by $$h$$ and take the limit from the right. The reverse rate for a jump from $$i$$ to $$j$$ is

$$G^{\rm rev}_t[i,j]=G[j,i]\frac{p_t(j)}{p_t(i)},\qquad j\ne i.$$

There is no subtraction of token IDs or differentiation with respect to them. We can compare probability mass at neighboring states. [Lou, Meng and Ermon](https://arxiv.org/abs/2310.16834) learn such ratios with *score entropy*. For sequences a state is the whole string and a neighbor might differ at one token. The ratio may depend on the entire context.

~~~python
import torch
G = torch.tensor([[-2., 2.], [1., -1.]], dtype=torch.float64)
p = torch.matrix_exp(G)[0]  # start at A, t = 1
rev = G.T * p[None, :] / p[:, None]
rev.fill_diagonal_(0.)
rev -= torch.diag(rev.sum(1))
torch.testing.assert_close(p @ rev, -(p @ G))
print(p, rev)
~~~

The last check is instructive. The vector $$pG$$ is the forward marginal derivative. If the reverse clock runs at the same speed its derivative must change sign. This check can catch a missing matrix transpose. At equilibrium both derivatives vanish, so test away from equilibrium as we did here.

### Back to our six letters

Under continuous masking with independent uniform deletion times on the unit interval, two deletion times coincide with probability zero. But if an implementation rounds them into 12 bins and predicts each bin in parallel, each pair again has a collision probability of 1/12. Choosing a continuous-time model still leaves us with an important decision about how to run its sampler on a computer.

## Run the experiment

[Download diagnostics.py](/assets/lab/diagnostics.py) for the additional check above. It requires only PyTorch.

~~~bash
python diagnostics.py discretediff
~~~

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read discretediff.py](/assets/lab/discretediff.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python discretediff.py
~~~

## References

1. Ho, Jain & Abbeel (2020). [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
2. Kingma et al. (2021). [Variational Diffusion Models](https://arxiv.org/abs/2107.00630).
3. Austin et al. (2021). [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006).
4. Nichol & Dhariwal (2021). [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672).
5. Hoogeboom et al. (2021). [Argmax Flows and Multinomial Diffusion](https://arxiv.org/abs/2102.05379).
6. Sahoo et al. (2024). [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524).
7. Shi et al. (2024). [Simplified and Generalized Masked Diffusion for Discrete Data](https://arxiv.org/abs/2406.04329).
8. Campbell et al. (2022). [A Continuous Time Framework for Discrete Denoising Models](https://arxiv.org/abs/2205.14987).
9. Lou, Meng & Ermon (2024). [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://arxiv.org/abs/2310.16834).

[← DDPM](/en/posts/ddpm/)　·　[DDIM →](/en/posts/ddim/)
