---
title: StyleTTS 2 — How does StyleTTS 2 decide how a sentence should sound?
description: A sentence has many possible readings. We follow phonemes into audio and test how gradients reach the duration predictor.
date: '2026-12-20'
lang: en
math: true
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

## Why freeze WavLM?

During joint training WavLM [[3]](https://arxiv.org/abs/2110.13900) processes real and synthesized audio at 16 kHz. A convolutional head learns to discriminate their features. WavLM’s weights are frozen. During generator updates we still need derivatives with respect to the **audio input**. Wrapping this entire pathway in no_grad would cut the signal intended for the generator.

The adversarial loss compares feature distributions, allowing extra text without matched recordings. Duration, reconstruction and contour losses help keep speech tied to the text. A very natural voice can still say the wrong word.

## Reading the listening test

In Table 1 [[1]](https://arxiv.org/abs/2306.07691), comparative naturalness against human recordings was +0.28 on LJSpeech (p = 0.021) and −0.02 on VCTK (p = 0.628). The second number does not establish equivalence. Dataset, speakers and protocol constrain the interpretation.

**Listening exercise.** Open the [official demonstrations](https://styletts2.github.io/). For samples with matching text, listen once for timing and emphasis, then replay while reading the transcript. Record naturalness and word errors separately. The authors provide inference notebooks for full synthesis [[4]](https://github.com/yl4579/StyleTTS2).

## Run the experiment

[Download the PyTorch experiments](/assets/lab/experiments.zip) or [read style_tts.py](/assets/lab/style_tts.py). Unzip, use Python 3.12 and run the following commands inside the extracted directory.

~~~bash
python -m pip install -r requirements.txt
python style_tts.py
~~~

## References

1. Li et al. (2023). [StyleTTS 2: Towards Human-Level Text-to-Speech through Style Diffusion and Adversarial Training with Large Speech Language Models](https://arxiv.org/abs/2306.07691).
2. Karras et al. (2022). [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364).
3. Chen et al. (2022). [WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing](https://arxiv.org/abs/2110.13900).
4. Li et al.. [StyleTTS 2 · Training and inference notebooks](https://github.com/yl4579/StyleTTS2).

[← EDM](/en/posts/edm_diff/)　·　[CANOPE →](/en/posts/canope/)
