---
title: Isotropic Yet Undecodable — Why rank is not enough
description: Two representations have nearly identical effective rank. Why is one so much easier to use for recovering ordered text?
date: '2026-12-20'
lang: en
math: true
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

## Does the difference carry over to speech?

We froze the backbones, used predicted lengths and trained MatchaTTS [[2]](https://arxiv.org/abs/2309.03199) directly on the canvases without decoded text. Across 3,930 LJSpeech validation utterances with corrupted input, Whisper large-v3 transcripts gave word error rates (WER) of 99.22% for PL0 and 21.54% for PL2. The end-to-end phoneme baseline remained stronger at 10.93% [1, Table 5]. Lower WER means fewer word edits relative to the reference.

These experiments use one training seed with paired bootstrap resampling. They do not quantify variation across retraining runs. WER also depends on the speech recognizer. Our conclusions concern information accessible through the tested readouts and conditions.

**For your next experiment**, start with the downstream task. If a model must speak an instruction, test sentence identity, exact order and spoken errors separately. Also record who told the model how long the right answer should be.

## Run the experiment

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read canope.py](/assets/lab/canope.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python canope.py
~~~

## References

1. Santoso et al. (2026). [Isotropic Yet Undecodable: The Sequential Content-Sufficiency Gap in Latent-Predictive Text Representations](https://arxiv.org/abs/2610.07906).
2. Mehta et al. (2024). [Matcha-TTS: A fast TTS architecture with conditional flow matching](https://arxiv.org/abs/2309.03199).

[← StyleTTS 2](/en/posts/style_tts/)　·　[Index](/en/posts/welcome/)
