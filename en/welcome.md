---
title: Generative models and research notes
description: From flower pixels to speech style. Eight tutorials and a research note with runnable PyTorch experiments.
date: '2026-12-20'
lang: en
permalink: /en/posts/welcome/
toc: true
layout: post
is_translation: true
---

[Bahasa Indonesia](/posts/welcome/)

New to diffusion? Start with a flower photograph. If you know noise prediction already, the fourth article connects it to scores. Each article poses a question you can test in code.

[PyTorch · ZIP](/assets/lab/experiments.zip)　·　[Isotropic Yet Undecodable · PDF](https://arxiv.org/pdf/2610.07906v1)

## From images to noise

**01　[DDPM](/en/posts/ddpm/)**<br>
How does predicting noise teach a model to draw flowers?

**02　[Discrete diffusion](/en/posts/discretediff/)**<br>
Why does the same Transformer generate 99.34% valid palindromes under one two-step schedule and just 6.41% under another?

**03　[DDIM](/en/posts/ddim/)**<br>
Can we skip denoising steps?

## Scores and numerical integration

**04　[NCSN](/en/posts/ncsn/)**<br>
Which way should a sample move?

**05　[Score SDE](/en/posts/sde/)**<br>
How can different paths produce the same distribution?

**06　[DPM-Solver](/en/posts/dpm_solver/)**<br>
Which part of sampling actually needs an approximation?

**07　[EDM](/en/posts/edm_diff/)**<br>
What should a network learn when noise is almost zero?

## Speech and text representations

**08　[StyleTTS 2](/en/posts/style_tts/)**<br>
How does StyleTTS 2 decide how a sentence should sound?

**09　[CANOPE](/en/posts/canope/)**<br>
Isotropic Yet Undecodable
