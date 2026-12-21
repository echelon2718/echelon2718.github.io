---
title: Isotropic Yet Undecodable — Why rank is not enough
description: Two representations have nearly identical effective rank. Why is one so much easier to use for recovering ordered text?
date: '2026-12-20'
lang: en
math: true
last_modified_at: '2026-12-21'
toc: true
permalink: /en/posts/canope/
layout: post
is_translation: true
---

[Bahasa Indonesia](/posts/canope/)　·　[Series index](/en/posts/welcome/)

**09 / 09**　Isotropic Yet Undecodable

Suppose you have to find “Rina borrowed Dita’s book” among 40,000 sentences. After finding it, you must read it aloud without looking at the search result. What information would you need to retain for each task?

If just one candidate contains both names, remembering “Rina” and “Dita” may suffice to select it. Yet “Dita borrowed Rina’s book” contains the same two names. We still need to know who borrowed whose book.

This question motivated our paper **Isotropic Yet Undecodable — The Sequential Content-Sufficiency Gap in Latent-Predictive Text Representations** [[1]](https://arxiv.org/abs/2610.07906). We asked how much target information available in the input survives encoding, and how much a particular readout can access.

**Kevin Putra Santoso, Naufal Zafran Fadil, Firania Putri Harsanti, Raden Venantius Hari Ginardi, Ganesh Neelakanta Iyer**

[arXiv · 2610.07906](https://arxiv.org/abs/2610.07906)  ·  [PDF · v1](https://arxiv.org/pdf/2610.07906v1)  ·  [BibTeX](/assets/lab/canope.bib)

## When a prediction fails, where was information lost?

Let $$C$$ be canonical text, $$X$$ a corrupted input, $$Z$$ an ordered representation and $$S$$ side information such as target length. Assume the encoder receives no target information beyond $$X,S$$. The decoder receives only $$Z,S$$, with no target-prefix leakage. Natural logarithms give information in nats.

$$\Delta_{\rm info}=I(C;X\mid Z,S)=H(C\mid Z,S)-H(C\mid X,S).$$

Conditional entropy measures remaining uncertainty. If corruption erases a name without clues, the correct text may already be ambiguous before encoding. Subtracting the second term avoids charging this ambiguity to the representation.

Now choose a probabilistic decoder $$q$$. Add and subtract the log of the true posterior $$p(C\mid Z,S)$$ inside the expected log loss. This yields the decomposition in §3.1 [[1]](https://arxiv.org/abs/2610.07906).

$$\mathbb E[-\log q(C\mid Z,S)]=H(C\mid X,S)+\Delta_{\rm info}+\mathbb E D_{\rm KL}(p\Vert q).$$

The three terms are input ambiguity, information lost in encoding and decoder mismatch to the available posterior. All are nonnegative. Small population log loss therefore bounds the gap from above in the same units. A large loss may reflect a limited decoder even if all information survived. The direction of this implication matters.

At fixed length $$\ell$$, a factorized decoder gives $$\Delta_{\rm info}\le\ell\mathcal L_{\rm tok}$$ when token loss is averaged over positions and population. Substituting retrieval accuracy for log loss in this inequality is invalid.

## Shouldn’t agreement and isotropy prevent collapse?

Take two views $$X^{(v)}=(C,U,N_v)$$. They contain the same text, a shared standard Gaussian vector $$U$$ independent of that text and view-specific noise $$N_v$$. Build an encoder that copies only $$U$$.

![Construction from Theorem 2 [1]. The input contains C, but the encoder forwards only U.](/assets/img/notes/canvas.png)
_Construction from Theorem 2 [1]. The input contains C, but the encoder forwards only U._

Each input reveals $$C$$ directly. The two representations agree exactly and the flattened canvas is jointly standard Gaussian, yet $$I(C;Z)=0$$ by independence. All variation across examples can come from a task-irrelevant source.

~~~python
def views(n,d):
    c = torch.randint(0,2,(n,1)).float()
    u = torch.randn(n,d)
    def view():
        return torch.cat([c,u,torch.randn(n,1)],1)
    def encode(x):
        return x[:,1:-1]
    return c,encode(view()),encode(view())
~~~

The binary demonstration gives zero MSE between views. Sample covariance eigenvalues range from about 0.969 to 1.045. A linear probe scores 49.11% on 10,000 test examples. Independence follows from the probabilistic construction. A single poor probe could not establish it.

**Limit of the construction.** If the clean view contains only $$C$$ and a deterministic anchor $$A(C)$$ must be matched exactly, then $$Z=A(C)$$. For discrete targets, $$I(C;Z)=H(A(C))$$. A nonconstant anchor retains some information yet can map two sentences to the same code. The Gaussian counterexample does not describe every training mechanism.

## Did we lose the content or look in the wrong place?

Take two independent fair bits. Let $$C=(C_1,C_2)$$ and let the encoder simply swap them to produce $$Z=(C_2,C_1)$$. For simplicity set $$X=C$$ and hold length fixed.

| C | Z |
|:--:|:--:|
| 00 | 00 |
| 01 | 10 |
| 10 | 01 |
| 11 | 11 |

Cover the second bit of every pair in $$Z$$. When the first representation bit is zero, the first target bit is equally often zero and one. The same holds when the first representation bit is one. Even an unlimited local predictor can achieve only 50% accuracy.

Uncover the whole representation and swap the positions back. Accuracy rises to 100%. With full access $$H(C\mid Z)=0$$. With local access $$H(C_1\mid Z_1)+H(C_2\mid Z_2)=2\log 2$$. The complete sequence has lost no information.

### Unpacking the local loss

Suppress fixed side information and add and subtract $$\sum_i H(C_i\mid Z)$$. This gives a simplified version of Eq. 26 in our appendix.

$$\begin{aligned}\sum_i H(C_i\mid Z_i)={}&H(C\mid Z)\\&+\left[\sum_i H(C_i\mid Z)-H(C\mid Z)\right]\\&+\sum_i I(C_i;Z_{-i}\mid Z_i).\end{aligned}$$

The first term measures ambiguity after seeing the whole representation. The second measures remaining dependence among answers. For example, if both targets copy a single random bit and $$Z$$ is empty, one bit describes the pair. Separate predictions cost two bits. The third term measures information accessible by looking at other positions. The swap example puts the entire cost into this third term.

### What can a linear head see?

For logits $$Wz+b$$ adding the same constant to all classes leaves softmax unchanged. Take the final class as a reference. Log probability ratios against that class are

$$\log\frac{q_i(z)}{q_K(z)}=(w_i-w_K)^\top z+b_i-b_K.$$

Stack the row differences into a matrix $$A$$. Two inputs give exactly the same predictive distribution if and only if their difference lies in the kernel of $$A$$ for finite logits [1, Proposition 4]. With width 512 and 257 classes this matrix has rank at most 256. At least 256 dimensions of variation are invisible to this fixed head.

This is a statement about the input space of the head. It does not establish that the encoder uses all those directions or that any particular direction holds linguistic information. To test that possibility, project features onto the row space and kernel separately, train readouts under matched budgets and evaluate on unseen text.

## How does CANOPE test the question?

CANOPE (*Canonicalization-Oriented Predictive Embedding*) consumes UTF-8 bytes. Four encoder blocks produce features at $$N$$ input positions. A resampler constructs $$M$$ position-aware queries. Two noncausal decoder blocks access the queries and encoder features. Each canvas row predicts one of 256 bytes or PAD in parallel.

In *controlled length* (CL) we supply the correct target length. Under recoverable level-3 corruption, agreement with pooled regularization (CL-LP) yields 0.520% Recall@1. Byte supervision at the same regularization location (CL-GP) reaches 99.985%. Recall@1 measures how often the correct target ranks first in a gallery of 40,000 candidates.

Now set the CL-GP canvas length to the corrupted input length. Recall@1 remains 97.475%, yet exact reconstruction falls from 98.97% to 0.09% [1, Tables 9–10]. Identity matching can survive a severe impairment in reproducing the exact sequence.

## Two nearly identical ranks

In *parametrized length* (PL) we test natural severity-3 corruption. PL0 trains the backbone through agreement with a detached anchor. Token loss trains only the prediction head. In PL2 byte supervision reaches the backbone alongside geometric regularization and auxiliary objectives. Several training choices differ, so this comparison evaluates complete recipes.

![Table 8 [1]. Rank is computed after pooling with oracle length. The other panels separate retrieval with true and predicted lengths.](/assets/img/notes/rank.png)
_Table 8 [1]. Rank is computed after pooling with oracle length. The other panels separate retrieval with true and predicted lengths._

We compare cosine similarity at 16 interpolated relative positions. With correct length, PL0 and PL2 achieve 13.46% and 98.80%. With predicted length, the figures are 6.31% and 98.80%. Pooled ranks of 15.76 and 15.82 miss that contrast. Token ranks are 15.76 and 33.04. The word **pooled** matters because aggregation can remove the structure we care about.

~~~python
def order_test():
    x = torch.eye(2)
    y = x.flip(0)
    cos = torch.nn.functional.cosine_similarity
    return cos(x.mean(0),y.mean(0),dim=0),cos(x,y,dim=1).mean()
~~~

Swapping two orthogonal unit vectors gives cosine one after averaging and zero when compared by position. This is a minimal example of what pooling can hide. On natural corruption even PL2 achieves only 12.64% exact match with oracle length [1, Table 1].

## When can higher effective rank increase error?

We can isolate geometry without training a Transformer. Take $$G\sim\mathcal N(0,I)$$ and a target $$Y=\theta^\top G+\epsilon$$ with conditionally zero-mean noise given $$G$$ and variance $$\sigma^2$$. Set $$Z=\Sigma^{1/2}G$$ with strictly positive eigenvalues. As long as the transformation is invertible we can recover $$G$$.

Now restrict the readout to ridge regression with penalty $$\mu\|w\|^2$$. In the eigenbasis the prediction places coefficient $$\sqrt{\lambda_i}w_i$$ on $$G_i$$. Differentiate the quadratic objective in each direction.

$$\begin{aligned}0&=2\sqrt{\lambda_i}(\sqrt{\lambda_i}w_i-\theta_i)+2\mu w_i,\\ w_i^*&=\frac{\sqrt{\lambda_i}\theta_i}{\lambda_i+\mu}.\end{aligned}$$

Put the fitted coefficients back into prediction error without the penalty and subtract the irreducible noise.

$$R_\mu=\mathbb E[(Y-w^{*\top}Z)^2]-\sigma^2=\sum_i\frac{\mu^2\theta_i^2}{(\lambda_i+\mu)^2}.$$

Fix $$\mu=1$$ and use spectrum $$(2-\rho,\rho)$$ to keep total variance equal to two. We compute effective rank from the entropy of variance fractions $$p_i=\lambda_i/2$$ as $$\exp(-\sum_i p_i\log p_i)$$. Move $$\rho$$ toward one.

<div class="note-lab" data-topic="canope"></div>

~~~python
def canope():
    for rho in (.2,.8):
        eigen = tensor([2-rho,rho])
        p = eigen/eigen.sum()
        rank = torch.exp(-(p*p.log()).sum())
        risk = (1+eigen).pow(-2)
        print(rho,rank.item(),risk.tolist())
    # A bijective permutation of two independent bits
    x = torch.cartesian_prod(torch.arange(2),torch.arange(2))
    z = x.flip(1)
    print((z==x).float().mean().item(),
          (z.flip(1)==x).float().mean().item())
~~~

Moving $$\rho$$ from 0.2 to 0.8 raises rank from 1.384 to 1.960. Risk for the first target rises from 0.1276 to 0.2066. For the second it falls from 0.6944 to 0.3086. A low-amplitude direction requires a larger coefficient to express the same function. Ridge makes that more expensive.

If target direction is unknown and we seek to minimize worst-case risk for a unit-norm target, follow the higher curve. The maximum across targets is minimized when both variances match. Letting the penalty tend to zero for a fixed positive spectrum drives both risks to zero as well. Target direction and readout constraints shape the interpretation of geometry [1, §4.2].

## Does the difference carry over to speech?

We froze the backbones, used predicted lengths and trained MatchaTTS [[2]](https://arxiv.org/abs/2309.03199) directly on the canvases without decoded text. Across 3,930 LJSpeech validation utterances with corrupted input, Whisper large-v3 transcripts gave word error rates (WER) of 99.22% for PL0 and 21.54% for PL2. The end-to-end phoneme baseline remained stronger at 10.93% [1, Table 5]. Lower WER means fewer word edits relative to the reference.

These experiments use one training seed with paired bootstrap resampling. They do not quantify variation across retraining runs. WER also depends on the speech recognizer. Our conclusions concern information accessible through the tested readouts and conditions.

**For your next experiment**, start with the downstream task. If a model must speak an instruction, test sentence identity, exact order and spoken errors separately. Also record who told the model how long the right answer should be.

## Run the experiment

[Download diagnostics.py](/assets/lab/diagnostics.py) for the additional check above. It requires only PyTorch.

~~~bash
python diagnostics.py canope
~~~

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read canope.py](/assets/lab/canope.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python canope.py
~~~

## References

1. Santoso et al. (2026). [Isotropic Yet Undecodable: The Sequential Content-Sufficiency Gap in Latent-Predictive Text Representations](https://arxiv.org/abs/2610.07906).
2. Mehta et al. (2024). [Matcha-TTS: A fast TTS architecture with conditional flow matching](https://arxiv.org/abs/2309.03199).

[← StyleTTS 2](/en/posts/style_tts/)　·　[Index](/en/posts/welcome/)
