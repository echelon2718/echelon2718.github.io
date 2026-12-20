---
title: Discrete-Time Diffusion — Apa sebenarnya yang diskret dalam model difusi?
description: Kita akan memisahkan indeks waktu, nilai piksel, dan bobot training dengan menghitung tiga transisi kecil.
date: '2025-08-23'
lang: id-ID
math: true
toc: true
permalink: /posts/discretediff/
categories:
- Research
- AI
tags:
- Diffusion
- Generative AI
last_modified_at: '2026-12-20'
---

[English](/en/posts/discretediff/)　·　[Daftar isi](/posts/welcome/)

**02 / 09**　Discrete-Time Diffusion Models

Ketika kita menambahkan noise pada foto bunga sebanyak 100 kali, bagian manakah yang kita bagi menjadi 100? Apakah nilai intensitas piksel juga dibatasi menjadi 100 kemungkinan? Mari kita hitung tiga langkah pertama secara manual.

## Satu jam, dua jenis ruang

Pada DDPM [[1]](https://arxiv.org/abs/2006.11239), waktu bergerak dari 0 ke 1, 2, dan seterusnya sampai $$T$$. Citra asli boleh saja disimpan sebagai bilangan bulat 8-bit. Setelah normalisasi dan penambahan Gaussian, setiap koordinat dimodelkan dengan nilai riil. Waktu diskret dan keadaan kontinu dapat muncul bersamaan.

Ambil satu piksel tetap $$x_0=1$$. Pilih $$\beta=(0.1,0.2,0.3)$$. Setiap langkah mengalikan bagian sinyal sebelumnya dengan $$\sqrt{1-\beta_t}$$. Karena itu daya sinyal yang tersisa merupakan hasil kali.

$$\bar\alpha_3=(0.9)(0.8)(0.7)=0.504.$$

Karena piksel awal kita tahan tetap, mean kondisionalnya menjadi $$\sqrt{0.504}\approx0.710$$ dan variansnya 0,496. Menjumlahkan ketiga beta akan memberi 0,6. Perbedaannya muncul karena noise yang kita tambahkan lebih awal ikut diredam oleh langkah berikutnya. Dalam 100.000 simulasi kode pendamping, mean dan varians empirisnya 0,712 dan 0,494.

![Kiri memperlihatkan koefisien sinyal kuadrat dan varians noise. Kanan mengikuti peluang dua simbol ketika keadaan awalnya A.](/assets/img/notes/time.png)
_Kiri memperlihatkan koefisien sinyal kuadrat dan varians noise. Kanan mengikuti peluang dua simbol ketika keadaan awalnya A._

## Mengapa dua langkah tidak selalu sama pentingnya?

Untuk sinyal dengan varians satu, definisikan rasio daya sinyal terhadap noise (SNR). Dari tiga angka tadi kita memperoleh 9,00, 2,57 dan 1,02. Selisih satu indeks waktu menyembunyikan perubahan yang sangat berbeda.

$$r_t=\frac{\bar\alpha_t}{1-\bar\alpha_t}.$$

Pertimbangkan satu suku KL untuk $$t\ge2$$ pada batas variational [1,2]. Kita memakai varians posterior yang sama pada kedua Gaussian dan memprediksi citra bersih. Selisih kedua mean sama dengan error citra bersih dikalikan koefisien $$x_0$$ pada mean posterior DDPM. Dengan $$a=\bar\alpha_t$$ dan $$b=\bar\alpha_{t-1}$$, kuadrat koefisien dibagi dua kali varians menghasilkan

$$w_t=\frac{b\beta_t}{2(1-a)(1-b)}=\frac{r_{t-1}-r_t}{2}.$$

Persamaan terakhir mengikuti $$b\beta_t=b-a$$. Bobot contoh kita menjadi 3,214 dan 0,778. Jika error citra bersih identik, kontribusi pertama lebih dari empat kali kontribusi kedua. Saat beralih ke prediksi noise, kuadrat error citra bersih berubah dengan faktor $$1/r_t$$. Inilah alasan kita perlu menyebutkan target prediksi ketika mendiskusikan bobot loss.

> Pada $$t=0$$, SNR tak berhingga. Batas variational memisahkan rekonstruksi awal dan pencocokan prior di ujung lain. Jadwal tiga langkah ini masih menyisakan sinyal kuat, sehingga memulai generasi dari normal standar akan menimbulkan mismatch.

## Bagaimana jika datanya berupa huruf?

Sekarang misalkan hanya A dan B yang valid. Kita bisa mempertahankan simbol dengan peluang 0,8 atau menukarnya dengan peluang 0,2. Baris matriks menyatakan simbol asal. Perkalian matriks menggantikan komposisi Gaussian [[3]](https://arxiv.org/abs/2107.03006).

$$Q=\begin{pmatrix}0.8&0.2\\0.2&0.8\end{pmatrix},\qquad (1,0)Q^2=(0.68,0.32).$$

Jika kita berangkat dari A dan tiba di B setelah dua langkah, ada dua lintasan. A → A → B berbobot 0,16. A → B → B juga berbobot 0,16. Setelah dinormalisasi, peluang simbol tengahnya A tepat 0,5.

~~~python
def posterior(prior, Q, j):
    w = prior * Q[:,j]
    return w / w.sum()
~~~

Argumen j memilih kolom observasi terakhir. Fungsi ini memerlukan probabilitas observasi positif. Saat generasi kita tidak tahu simbol awalnya, sehingga perlu model untuk memperkirakan distribusi mundur.

**Coba sendiri.** Ganti peluang pertukaran pada langkah kedua menjadi 0,4. Dengan prior tetap (0,8, 0,2), kedua bobot kini 0,32 dan 0,12. Peluang A di tengah naik menjadi 8/11.

## Jalankan eksperimen

[Unduh paket PyTorch](/assets/lab/experiments.zip) atau [baca discretediff.py](/assets/lab/discretediff.py). Ekstrak ZIP, gunakan Python 3.12 dan jalankan perintah ini dari direktori hasil ekstraksi.

~~~bash
python -m pip install -r requirements.txt
python discretediff.py
~~~

## Referensi

1. Ho, Jain & Abbeel (2020). [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
2. Kingma et al. (2021). [Variational Diffusion Models](https://arxiv.org/abs/2107.00630).
3. Austin et al. (2021). [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006).

[← DDPM](/posts/ddpm/)　·　[DDIM →](/posts/ddim/)
