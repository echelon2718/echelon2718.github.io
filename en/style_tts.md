---
title: StyleTTS 2 — How does StyleTTS 2 decide how a sentence should sound?
description: A sentence has many possible readings. We follow phonemes into audio and test how gradients reach the duration predictor.
date: '2026-12-20'
lang: en
math: true
last_modified_at: '2026-12-21'
toc: true
permalink: /en/posts/style_tts/
layout: post
is_translation: true
---

[Bahasa Indonesia](/posts/style_tts/)　·　[Series index](/en/posts/welcome/)

**08 / 09**　StyleTTS 2

Read “I never said she took the money” twice. First stress **I**. Now stress **took**. The first reading might dispute who made the claim. The second might question the action being described.

The text-to-speech (TTS) system receives exactly the same words. Text specifies only part of the delivery. Even one studio session may contain several equally valid readings. How do we train a model when one input has many plausible answers?

## Where does diffusion happen?

In StyleTTS 2 [[1]](https://arxiv.org/abs/2306.07691), let $$t$$ be phonemes, $$s$$ style and $$x$$ the waveform. The probability of a spoken rendition averages possible audio over styles compatible with the text.

$$p(x\mid t)=\int p(x\mid t,s)\,p(s\mid t)\,ds.$$

During training two encoders extract acoustic and prosodic styles from recordings. At inference a diffusion model can sample their joint vector conditioned on text. In the multispeaker setting a reference audio embedding further conditions the distribution. Sampling in style space avoids denoising every waveform sample directly.

![Simplified inference flow. Prosodic style conditions duration and contour prediction. Acoustic style also goes directly to the decoder.](/assets/img/notes/tts.png)
_Simplified inference flow. Prosodic style conditions duration and contour prediction. Acoustic style also goes directly to the decoder._

An acoustic text encoder supplies phoneme features to the decoder. A BERT-based prosodic encoder provides context to style diffusion and prediction modules. Predictors estimate durations, fundamental frequency $$F_0$$ associated with pitch, and energy. Once phoneme features are stretched to frame length, the decoder produces a waveform. The style pathways have different architectural roles, which does not guarantee information is perfectly disentangled.

The style denoiser uses EDM [[2]](https://arxiv.org/abs/2206.00364). Given an encoded style $$s_0$$ and Gaussian noise $$\xi$$, the model estimates clean style from $$s_0+\sigma\xi$$. Section 3.2.2 uses data scale 0.2, three Transformer layers and three steps of ancestral DPM-2 in the described setting. That step count refers to style sampling.

## Why not just use the average style?

Imagine two readings of a sentence. In one, the speaker lengthens the first word and raises its pitch. In the other, the emphasis moves to the final word. Let a two-dimensional vector record the strength of emphasis on each. The observations are always $$(1,0)$$ or $$(0,1)$$ with equal probability.

Squared regression from text alone returns $$(0.5,0.5)$$. This answer is optimal for that metric despite never occurring in the data. Sampling both coordinates independently also fails. Half the time we would stress both words or neither. Preserving their relationship calls for a joint distribution.

### Doesn’t the denoiser use squared error too?

Yes. The distinction is in the conditioning information. Given a noisy observation $$u=s_0+\sigma\xi$$ and the two styles above, take a ratio of Gaussian likelihoods.

$$\log\frac{P(s_0=(1,0)\mid u,t)}{P(s_0=(0,1)\mid u,t)}=\frac{u_1-u_2}{\sigma^2}.$$

Take $$u=(0.8,0.2)$$. At $$\sigma=2$$ the first style has probability only 0.537. At $$\sigma=0.25$$ it exceeds 0.9999. A conditional mean can change sharply along a trajectory. Different initial draws take us to different regions of space and the denoiser provides a local correction.

In the actual system two recording encoders provide targets. During training a recording supplies an example of a style compatible with the text. At single-speaker inference, text can condition style without a recording of the target sentence. In the multispeaker model a voice reference supplies additional conditioning $$c$$ so the model samples from $$p(s\mid t,c)$$. The two-coordinate example is only a way to understand the objective.

## How do three phonemes become 17 frames?

Suppose /m/, /a/ and /s/ need 4, 8 and 5 frames respectively. We could repeat the /m/ feature four times, then move on. If the predictor changes the first duration from 4.1 to 4.2, however, both round to four. That small change cannot affect the audio through this route.

StyleTTS 2 predicts the probability that phoneme $$i$$ lasts at least $$k$$ frames. For an integer duration bounded by $$L$$, its expectation is the sum of these probabilities.

$$q_{ik}=P(D_i\ge k),\qquad \hat d_i=\sum_{k=1}^L q_{ik}.$$

Why? A duration of three answers yes to “at least one?”, “at least two?” and “at least three?”. The rest are zero. Summing indicators returns the duration for each example. Taking expectations on both sides gives the equation. These probabilities need not sum to one.

~~~python
def align(logits, frames, width=1.5):
    # q: [phoneme, duration threshold]; the time axis is fixed in this test.
    q = logits.sigmoid()
    d = q.sum(-1)
    start = d.cumsum(0)-d
    n = torch.arange(1,frames+1,device=q.device)
    k = torch.arange(1,q.size(1)+1,device=q.device)
    offset = n[:,None,None]-start[None,:,None]-k
    kernel = torch.exp(-.5*(offset/width)**2)
    scores = (kernel*q[None,:,:]).sum(-1)
    return d,scores.softmax(-1)
~~~

This code illustrates the mechanism in §3.2.4. Sum the preceding durations to get a continuous start location, shift each phoneme profile, then smooth it with a Gaussian kernel. Softmax across phonemes assigns each frame a mixture of phonemes. Multiplying the 17 × 3 matrix by features of shape 3 × D yields 17 × D.

![Left, integer repetition. On the right a boundary frame can receive contributions from both phonemes. Darker means larger weight.](/assets/img/notes/align.png)
_Left, integer repetition. On the right a boundary frame can receive contributions from both phonemes. Darker means larger weight._

We hold the frame count fixed with 12 thresholds per phoneme. The paper uses 50. Compute the error of one feature at frame six and run backward. The sum of absolute logit gradients is about 0.046. This tests the gradient path through alignment. The small example does not synthesize audio or reproduce full StyleTTS 2 training.

## Tracing a gradient from frame six

Move the vowel onset from 4 to 7. This illustration smooths hard duration indicators of lengths 4, 8 and 5 with a Gaussian kernel. We move only the vowel profile to study one partial derivative. The align function recomputes all boundaries from cumulative durations.

<div class="note-lab" data-topic="style_tts"></div>

Let $$a_i$$ be the onset of phoneme $$i$$ and $$r_{ni}$$ its pre-softmax score at frame $$n$$. For kernel width $$w$$,

$$r_{ni}=\sum_k q_{ik}\exp\left[-\frac{(n-a_i-k)^2}{2w^2}\right].$$

Each term contributes its own value times $$(n-a_i-k)/w^2$$ to the derivative with respect to onset. If the kernel center precedes the observed frame, moving it right increases its contribution. Once it crosses the frame the sign reverses.

There is a second route. The duration of /m/ affects both the start of /a/ and the start of /s/. An error near the end of the word can signal the first phoneme’s duration predictor. The test below inspects the gradient path using one scalar feature per phoneme.

~~~python
def test():
    logits = (3*(torch.tensor([4.5,8.5,5.5])[:,None]-torch.arange(1,13))).requires_grad_()
    d,A = align(logits,17)
    values = torch.tensor([0.,1.,-.5])
    contour = A@values
    loss = (contour[5]-.2)**2
    loss.backward()
    torch.testing.assert_close(A.sum(1),torch.ones(17))
    assert logits.grad.abs().sum()>0
    print("duration",d.detach().tolist(),"gradient L1",logits.grad.abs().sum().item())
    return A.detach()
~~~

## Why freeze WavLM?

During joint training WavLM [[3]](https://arxiv.org/abs/2110.13900) processes real and synthesized audio at 16 kHz. A convolutional head learns to discriminate their features. WavLM’s weights are frozen. During generator updates we still need derivatives with respect to the **audio input**. Wrapping this entire pathway in no_grad would cut the signal intended for the generator.

The adversarial loss compares feature distributions, allowing extra text without matched recordings. Duration, reconstruction and contour losses help keep speech tied to the text. A very natural voice can still say the wrong word.

### What exactly is frozen?

Suppose audio features are $$h=W x$$ with loss $$L=h^\top h$$. The input gradient is $$2W^\top W x$$. We need no update to $$W$$ to perform this multiplication. Three fictitious audio samples suffice to demonstrate the distinction.

~~~python
def style_tts():
    # The input gradient survives even when model parameters are frozen
    encoder = torch.nn.Linear(3,2,bias=False)
    encoder.requires_grad_(False)
    waveform = torch.tensor([.1,-.2,.3], requires_grad=True)
    error = encoder(waveform).square().sum()
    error.backward()
    assert encoder.weight.grad is None
    assert waveform.grad.abs().sum() > 0
    with torch.no_grad():
        detached = encoder(waveform)
    print(waveform.grad.tolist(), detached.requires_grad)
~~~

In the first path the input receives gradients and the weights do not. The second path returns a tensor with requires_grad set to False. A loss on that branch therefore cannot correct the generator through this input.

### The limits of an ideal discriminator

Under the logistic objective in Eqs. 5–6 [1], let $$p_r$$ and $$p_g$$ be real and generated speech feature densities. Maximizing $$p_r\log D+p_g\log(1-D)$$ pointwise gives $$D^*=p_r/(p_r+p_g)$$ wherever their sum is positive. Equal densities yield one half everywhere on their support.

Now shuffle the audio–text pairings within a batch. The marginal distribution of audio stays exactly the same. An audio-only discriminator has no way to know the spoken sentences have been exchanged. This explains both why unpaired text can be used and why we still need to evaluate content accuracy.

## Reading the listening test

In Table 1 [[1]](https://arxiv.org/abs/2306.07691), comparative naturalness against human recordings was +0.28 on LJSpeech (p = 0.021) and −0.02 on VCTK (p = 0.628). The second number does not establish equivalence. Dataset, speakers and protocol constrain the interpretation.

**Listening exercise.** Open the [official demonstrations](https://styletts2.github.io/). For samples with matching text, listen once for timing and emphasis, then replay while reading the transcript. Record naturalness and word errors separately. The authors provide inference notebooks for full synthesis [[4]](https://github.com/yl4579/StyleTTS2).

### Reading the ablations one component at a time

Table 5 [1] uses the full system as the comparator on out-of-distribution text. Negative values mean listeners favored the full system on average for naturalness.

| Component removed or replaced | CMOS-N |
|:--|--:|
| Style diffusion | −0.46 |
| Prosodic style encoder | −0.35 |
| SLM adversarial training | −0.32 |
| Differentiable upsampler | −0.21 |
| OOD text | −0.15 |

In the first row the authors replace text-dependent style with styles encoded from random recordings. Summing the five numbers would not estimate the effect of removing everything. For instance, the upsampler’s effect depends on the gradient signal available to pass through it.

## Run the experiment

[Download diagnostics.py](/assets/lab/diagnostics.py) for the additional check above. It requires only PyTorch.

~~~bash
python diagnostics.py style_tts
~~~

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read style_tts.py](/assets/lab/style_tts.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python style_tts.py
~~~

## References

1. Li et al. (2023). [StyleTTS 2: Towards Human-Level Text-to-Speech through Style Diffusion and Adversarial Training with Large Speech Language Models](https://arxiv.org/abs/2306.07691).
2. Karras et al. (2022). [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364).
3. Chen et al. (2022). [WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing](https://arxiv.org/abs/2110.13900).
4. Li et al. [StyleTTS 2 · Training and inference notebooks](https://github.com/yl4579/StyleTTS2).

[← EDM](/en/posts/edm_diff/)　·　[CANOPE →](/en/posts/canope/)
