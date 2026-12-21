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
last_modified_at: '2026-12-21'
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

## Bagian mana yang memerlukan aproksimasi?

Andaikan jaringan mengembalikan angka konstan 2 sepanjang lintasan. Dalam koordinat waktu biasa, ruas kanan persamaan diferensial tetap berubah karena koefisien sinyal dan noise berubah. Dalam integral terakhir tadi, seluruh perubahan itu sudah kita ketahui secara analitis. Kita hanya perlu mengaproksimasi perubahan jawaban jaringan.

Tulis $$E(u)=\epsilon_\theta(x_{\lambda_s+u},\lambda_s+u)$$. Turunan $$E$$ melibatkan perubahan input dan perubahan waktu. Jadi membandingkan dua prediksi pada gambar yang sama dan waktu berbeda akan melewatkan satu bagian.

$$E'(0)=\partial_\lambda\epsilon_\theta+J_x\epsilon_\theta\frac{dx}{d\lambda}\bigg|_{\lambda_s}.$$

Ekspansi Taylor di sepanjang solusi memberi $$E(u)=E(0)+uE'(0)+O(u^2)$$. Substitusikan ke integral dan pakai $$\alpha_t e^{-\lambda_t}=\sigma_t$$. Dua koefisien yang muncul dapat dihitung tanpa model.

$$\begin{aligned}M_0&=\int_0^h e^{h-u}\,du=e^h-1,\\ M_1&=\int_0^h ue^{h-u}\,du=e^h-1-h.\end{aligned}$$

Untuk memeriksa tanda, ambil $$h=1$$ dan $$E(u)=u$$. Prediksi awal nol. Kontribusi integral pada keadaan akhir adalah $$-\sigma_t(e-2)$$. Jika kode menghasilkan nol, berarti ia belum melihat perubahan sepanjang lintasan.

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

### Mengapa satu prediksi tambahan bisa menaikkan orde?

Kalikan prediksi titik tengah dengan $$M_0$$. Ia memberi koefisien $$hM_0/2$$ untuk turunan pertama. Bandingkan dengan $$M_1$$.

$$\frac h2M_0=\frac{h^2}2+\frac{h^3}4+O(h^4),\qquad M_1=\frac{h^2}2+\frac{h^3}6+O(h^4).$$

Keduanya cocok sampai orde dua. Kita memang hanya memiliki perkiraan keadaan di tengah dari langkah orde satu. Namun galat lokal perkiraan itu $$O(h^2)$$. Jika jaringan Lipschitz terhadap keadaan, kesalahan prediksinya juga $$O(h^2)$$. Kalikan dengan $$M_0=O(h)$$ dan kontribusinya baru muncul pada orde tiga.

Pada interval tetap, jumlah langkah berbanding terbalik dengan $$h$$. Dengan asumsi stabilitas dan kehalusan yang sesuai [1], akumulasi galat lokal orde tiga menghasilkan galat global orde dua. Pada grid sangat kasar, konstanta di depan suku galat masih menentukan pemenangnya.

## Mengukur error tanpa melatih model

Pilih data Gaussian berpusat nol dengan varians 0,25. Pada setiap waktu variansnya $$V=0.25\alpha^2+\sigma^2$$, sehingga prediksi noise optimal adalah $$\sigma x/V$$. Aliran deterministik satu dimensi ini mempertahankan posisi relatif terhadap simpangan baku. Untuk $$x_s=1$$, jawaban eksaknya adalah $$\sqrt{V_t/V_s}$$.

![Grid seragam dari −3 ke 3 dalam koordinat λ. Panel kanan memakai skala logaritmik pada kedua sumbu. Biaya dihitung dalam evaluasi model.](/assets/img/notes/solver.png)
_Grid seragam dari −3 ke 3 dalam koordinat λ. Panel kanan memakai skala logaritmik pada kedua sumbu. Biaya dihitung dalam evaluasi model._

Dengan 8 evaluasi, error absolut orde satu 0,0851 dan orde dua 0,0901. Justru orde satu sedikit unggul. Pada 32 evaluasi, angkanya berubah menjadi 0,0228 dan 0,00465. Pada 64 evaluasi, error orde dua turun lagi menjadi 0,00113. Ketika interval sudah cukup kecil, membagi dua ukuran langkah hampir membagi empat error orde dua.

**Coba sendiri.** Ubah varians data di fungsi gaussian dan fungsi referensi sd secara bersamaan. Periksa apakah titik peralihan ikut bergeser. Hasil ini mengisolasi error numerik pada satu ODE. Pada model gambar kita juga menghadapi error prediksi dan biaya jaringan yang sesungguhnya.

## Apa yang terjadi jika prediksi selalu 2% terlalu besar?

Kali ini ganti $$\epsilon^*$$ dengan $$1.02\epsilon^*$$ di setiap evaluasi. Tetap gunakan solusi eksak sistem awal sebagai target. Sebelum menggeser kontrol, coba tebak apakah error akan turun terus ketika jumlah evaluasi ditambah.

<div class="note-lab" data-topic="dpm_solver"></div>

~~~python
def dpm_solver():
    # Controlled scale bias in the exact Gaussian noise prediction
    def coeff(l):
        s = 1/sqrt(1+exp(2*l))
        return exp(l)*s, s
    def sd(l):
        a,s = coeff(l)
        return sqrt(.25*a*a+s*s)
    def eps(x,l):
        return coeff(l)[1]*x/sd(l)**2
    target = sd(3)/sd(-3)
    for bias in (0.,.02):
        for n in (8,32,128,512):
            x,h = 1.,6/n
            for i in range(n):
                l = -3+i*h
                a = coeff(l)[0]
                m,r = coeff(l+h/2)
                b,s = coeff(l+h)
                u = m/a*x-r*expm1(h/2)*(1+bias)*eps(x,l)
                x = b/a*x-s*expm1(h)*(1+bias)*eps(u,l+h/2)
            print(bias,2*n,round(abs(x-target),7))
~~~

Pada 16 evaluasi, solver yang diberi bias justru lebih dekat ke target, dengan galat 0,01066 dibanding 0,01973. Pada 64 evaluasi, hasilnya 0,03438 dibanding 0,00113. Dengan 1.024 evaluasi, galat model berbias mendekati 0,03572. Bagaimana mungkin solusi yang lebih teliti malah makin jauh?

Sebut hasil algoritme $$\hat x_N$$, solusi eksak dengan jaringan berbias $$x_\theta$$ dan target ideal $$x^*$$. Tambahkan dan kurangkan titik yang sama.

$$\hat x_N-x^*=(\hat x_N-x_\theta)+(x_\theta-x^*).$$

Dua galat bertanda ini bisa saling menghapus. Memperhalus grid hanya menjamin suku pertama menuju nol untuk solver konvergen. Untuk mengukurnya pada model sesungguhnya, buat lintasan referensi beresolusi tinggi dengan bobot, kondisi, dan titik awal yang identik. Ulangi dengan dua kali resolusi untuk memeriksa apakah referensinya sendiri sudah stabil.

### Apa yang berubah pada guided sampling?

Dengan konvensi $$\epsilon_g=\epsilon_u+w(\epsilon_c-\epsilon_u)$$, $$w=1$$ memberi prediksi kondisional. Untuk $$w>1$$, perbedaan dua prediksi ikut diperbesar, termasuk kesalahan pada selisihnya. [DPM-Solver++](https://arxiv.org/abs/2211.01095) merumuskan integral dalam prediksi data bersih dan membahas stabilitas pada guidance tinggi.

Saat membandingkan biaya, laporkan juga ukuran batch efektif dan latensi. Dua cabang dapat dijalankan dalam satu panggilan dengan menggandakan batch. Hitungan pemanggilan Python bisa sama padahal kebutuhan memori dan komputasinya berbeda.

## Jalankan eksperimen

[Unduh diagnostics.py](/assets/lab/diagnostics.py) untuk menjalankan uji tambahan di atas. File ini hanya memerlukan PyTorch.

~~~bash
python diagnostics.py dpm_solver
~~~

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
