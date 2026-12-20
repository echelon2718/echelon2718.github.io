---
title: DPM-Solver — Bagian mana dari proses sampling yang perlu kita aproksimasi?
description: DPM-Solver memisahkan dinamika yang sudah diketahui dari prediksi jaringan. Kita akan menghitung kapan satu evaluasi tambahan layak dibayar.
date: '2025-08-23'
lang: id-ID
math: true
toc: true
permalink: /posts/dpm_solver/
categories:
- Research
- AI
tags:
- Diffusion
- Generative AI
last_modified_at: '2026-12-20'
---

[English](/en/posts/dpm_solver/)　·　[Daftar isi](/posts/welcome/)

**06 / 09**　Diffusion Probabilistic Model Solver

Misalkan kita hanya boleh memanggil U-Net delapan kali. Apakah lebih baik melangkah delapan kali dengan satu prediksi per langkah, atau empat kali dengan dua prediksi? Saya semula akan memeriksa seberapa baik prediksi di tengah interval. Ada pertanyaan yang perlu kita jawab lebih dulu. Bagian mana yang sebenarnya sudah bisa dihitung persis?

## Mengganti koordinat waktu

Kali ini kita gunakan $$x_t=\alpha_t x_0+\sigma_t\epsilon$$. Simbol $$\alpha_t$$ di artikel ini adalah **amplitudo** sinyal, setara dengan $$\sqrt{\bar\alpha_t}$$ pada DDPM. DPM-Solver [[1]](https://arxiv.org/abs/2206.00927) memakai setengah log rasio daya sinyal terhadap noise sebagai jam.

$$\lambda_t=\log(\alpha_t/\sigma_t),\qquad f(t)=\frac{d\log\alpha_t}{dt}.$$

Selama denoising, waktu fisik berkurang dan $$\lambda$$ bertambah. Untuk gangguan Gaussian linear, variansnya memenuhi $$g^2=d\sigma^2/dt-2f\sigma^2$$. Dengan mengganti score menjadi $$-\epsilon_\theta/\sigma$$ pada probability flow ODE [[2]](https://arxiv.org/abs/2011.13456), kita memperoleh

$$\frac{dx}{dt}=f(t)x+\frac{g^2(t)}{2\sigma_t}\epsilon_\theta(x,t).$$

Bagilah keadaan dengan amplitudo sinyal. Aturan turunan hasil bagi menghilangkan suku $$fx$$. Karena $$d\lambda/dt=-g^2/(2\sigma^2)$$, kita mendapatkan bentuk yang sederhana.

$$\frac{d(x/\alpha)}{d\lambda}=-e^{-\lambda}\epsilon_\theta(x_\lambda,\lambda).$$

Kita integralkan dari titik awal $$s$$ ke tujuan $$t$$ dengan $$h=\lambda_t-\lambda_s>0$$. Fungsi di dalam integral mengevaluasi prediksi noise sepanjang lintasan.

$$x_t=\frac{\alpha_t}{\alpha_s}x_s-\alpha_t\int_{\lambda_s}^{\lambda_t}e^{-u}\epsilon_\theta(x_u,u)\,du.$$

## Satu prediksi atau dua?

Tahan prediksi noise di awal interval tetap. Kita bisa mengintegralkan eksponensial secara eksak dan memperoleh DPM-Solver-1.

$$x_t^{(1)}=\frac{\alpha_t}{\alpha_s}x_s-\sigma_t(e^h-1)\epsilon_\theta(x_s,s).$$

Sekarang substitusikan estimasi citra bersih pada DDIM deterministik. Koefisien noise menjadi $$\sigma_t-\alpha_t\sigma_s/\alpha_s$$, persis sama dengan $$-\sigma_t(e^h-1)$$. Jadi kita baru saja menemukan kembali update DDIM [[3]](https://arxiv.org/abs/2010.02502) melalui integral.

Pada versi orde dua titik tengah, kita gunakan rumus pertama untuk maju sejauh $$h/2$$, evaluasi ulang model, lalu hitung langkah penuh **dari titik awal** dengan estimasi baru tersebut. Untuk lintasan mulus, estimasi ini memulihkan kontribusi turunan pertama hingga orde yang dibutuhkan.

~~~python
def step(x,l,h,model,order):
    a,_ = coeff(l)
    b,s = coeff(l+h)
    eps = model(x,l)
    if order==2:
        m,r = coeff(l+h/2)
        u = m/a*x-r*expm1(h/2)*eps
        eps = model(u,l+h/2)
    return b/a*x-s*expm1(h)*eps
~~~

Fungsi expm1 menghitung $$e^h-1$$ secara stabil saat $$h$$ kecil. Fungsi coeff pada program memakai $$\alpha^2+\sigma^2=1$$. Jika model menerima indeks training, petakan kembali nilai $$\lambda$$ ke waktu model. Memberikan $$\lambda$$ langsung hanya tepat jika antarmuka model memang mengharapkannya.

## Mengukur error tanpa melatih model

Pilih data Gaussian berpusat nol dengan varians 0,25. Pada setiap waktu variansnya $$V=0.25\alpha^2+\sigma^2$$, sehingga prediksi noise optimal adalah $$\sigma x/V$$. Aliran deterministik satu dimensi ini mempertahankan posisi relatif terhadap simpangan baku. Untuk $$x_s=1$$, jawaban eksaknya adalah $$\sqrt{V_t/V_s}$$.

![Grid seragam dari −3 ke 3 dalam koordinat λ. Panel kanan memakai skala logaritmik pada kedua sumbu. Biaya dihitung dalam evaluasi model.](/assets/img/notes/solver.png)
_Grid seragam dari −3 ke 3 dalam koordinat λ. Panel kanan memakai skala logaritmik pada kedua sumbu. Biaya dihitung dalam evaluasi model._

Dengan 8 evaluasi, error absolut orde satu 0,0851 dan orde dua 0,0901. Justru orde satu sedikit unggul. Pada 32 evaluasi, angkanya berubah menjadi 0,0228 dan 0,00465. Pada 64 evaluasi, error orde dua turun lagi menjadi 0,00113. Ketika interval sudah cukup kecil, membagi dua ukuran langkah hampir membagi empat error orde dua.

**Coba sendiri.** Ubah varians data di fungsi gaussian dan fungsi referensi sd secara bersamaan. Periksa apakah titik peralihan ikut bergeser. Hasil ini mengisolasi error numerik pada satu ODE. Pada model gambar kita juga menghadapi error prediksi dan biaya jaringan yang sesungguhnya.

## Jalankan eksperimen

[Unduh paket PyTorch](/assets/lab/experiments.zip) atau [baca dpm_solver.py](/assets/lab/dpm_solver.py). Ekstrak ZIP, gunakan Python 3.12 dan jalankan perintah ini dari direktori hasil ekstraksi.

~~~bash
python -m pip install -r requirements.txt
python dpm_solver.py
~~~

## Referensi

1. Lu et al. (2022). [DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps](https://arxiv.org/abs/2206.00927).
2. Song et al. (2021). [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456).
3. Song, Meng & Ermon (2021). [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502).

[← Score SDE](/posts/sde/)　·　[EDM →](/posts/edm_diff/)
