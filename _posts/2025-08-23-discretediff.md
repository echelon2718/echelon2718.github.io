---
title: Difusi diskret — Dari noise Gaussian ke masked diffusion
description: Dari rantai Gaussian ke D3PM dan masked diffusion. Kita turunkan loss, latih Transformer, lalu hitung kapan sampling paralel gagal.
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
last_modified_at: '2026-12-21'
---

[English](/en/posts/discretediff/)　·　[Daftar isi](/posts/welcome/)

**02 / 09**　DDPM · D3PM · Masked diffusion · CTMC

**Langsung ke**　[D3PM](#posterior-d3pm-dalam-tiga-baris) · [Eksperimen PyTorch](#eksperimen-lengkap-dengan-64-urutan) · [Hasil lima sampler](#hasil-yang-tidak-terlihat-dari-nilai-loss) · [Waktu kontinu](#mengganti-probabilitas-dengan-laju)

Ketika kita menambahkan noise pada foto bunga sebanyak 100 kali, bagian manakah yang kita bagi menjadi 100? Apakah nilai intensitas piksel juga dibatasi menjadi 100 kemungkinan? Mari kita hitung tiga langkah pertama secara manual.

Ada persoalan kedua yang menurut saya lebih menarik. Ambil enam huruf **ABCCBA**. Sebuah model hampir selalu bisa memulihkan A terakhir jika kita memperlihatkan A pertama. Ketika semua huruf ditutupi, model yang sama hanya menghasilkan **1,50%** urutan valid dalam satu kali panggilan. Dengan enam panggilan yang diatur berbeda, angkanya menjadi **99,40%**. Seluruh bobotnya tetap sama.

Kita akan memprediksi angka pertama sebelum melihat hasil training. Untuk memahami angka kedua, pisahkan tiga keputusan. Kapan proses berubah? Apa saja yang boleh berubah? Jika dua posisi berubah bersamaan, bisakah keputusan di satu posisi memengaruhi posisi yang lain?

## Satu jam, dua jenis ruang

Pada DDPM [[1]](https://arxiv.org/abs/2006.11239), waktu bergerak dari 0 ke 1, 2, dan seterusnya sampai $$T$$. Citra asli boleh saja disimpan sebagai bilangan bulat 8-bit. Setelah normalisasi dan penambahan Gaussian, setiap koordinat dimodelkan dengan nilai riil. Waktu diskret dan keadaan kontinu dapat muncul bersamaan.

Ambil satu piksel tetap $$x_0=1$$. Pilih $$\beta=(0.1,0.2,0.3)$$. Setiap langkah mengalikan bagian sinyal sebelumnya dengan $$\sqrt{1-\beta_t}$$. Karena itu daya sinyal yang tersisa merupakan hasil kali.

$$\bar\alpha_3=(0.9)(0.8)(0.7)=0.504.$$

Karena piksel awal kita tahan tetap, mean kondisionalnya menjadi $$\sqrt{0.504}\approx0.710$$ dan variansnya 0,496. Menjumlahkan ketiga beta akan memberi 0,6. Perbedaannya muncul karena noise yang kita tambahkan lebih awal ikut diredam oleh langkah berikutnya. Dalam 100.000 simulasi kode pendamping, mean dan varians empirisnya 0,712 dan 0,494.

![Kiri memperlihatkan koefisien sinyal kuadrat dan varians noise. Kanan mengikuti peluang dua simbol ketika keadaan awalnya A.](/assets/img/notes/time.png)
_Kiri memperlihatkan koefisien sinyal kuadrat dan varians noise. Kanan mengikuti peluang dua simbol ketika keadaan awalnya A._

## Menulis probabilitas sebuah lintasan lengkap

Misalkan saya menyimpan keempat gambar tadi. Berapa peluang kita memperoleh rekaman tersebut? Untuk menjawabnya kita perlu membedakan distribusi satu bingkai dari distribusi urutan bingkai. Kita pilih proses Markov. Begitu keadaan sekarang diketahui, simulator tidak perlu membuka berkas sebelumnya untuk menghasilkan langkah berikutnya.

$$q(x_{1:T}\mid x_0)=\prod_{t=1}^{T}q(x_t\mid x_{t-1}).$$

Setiap faktor boleh memiliki parameter berbeda. Sifat Markov hanya mengatur dependensi kondisional. Untuk Gaussian DDPM kita bisa mulai di sembarang waktu $$s$$ dan melompat ke $$t>s$$. Rasio dua produk kumulatif menyisakan tepat faktor di antara kedua waktu.

$$r_{t|s}=\prod_{i=s+1}^t(1-\beta_i)=\frac{\bar\alpha_t}{\bar\alpha_s},\qquad q(x_t\mid x_s)=\mathcal N(\sqrt{r_{t|s}}x_s,(1-r_{t|s})I).$$

Pada contoh kita, lompatan dari langkah 1 ke 3 menggunakan $$0.504/0.9=0.56$$. Simulasi yang memasukkan 0,504 di sini akan meredam kontribusi langkah pertama dua kali. Kesalahan seperti ini sering luput jika kita hanya menguji bentuk tensor.

Ada hal lain. Anda bisa membuat citra pada waktu 1 dan 3 langsung dari gambar bersih dengan dua noise independen. Kedua marginalnya benar. Namun, jika gambar bersih ditahan tetap, fluktuasi pada bingkai pertama kini tidak memengaruhi bingkai ketiga. Rantai Markov asli masih meneruskan sebagian fluktuasi itu. Uji yang membedakan keduanya adalah kovarians kondisional.

$$\operatorname{Cov}(x_s,x_t\mid x_0)=\sqrt{r_{t|s}}(1-\bar\alpha_s)I.$$

Angkanya sekitar 0,0748 per koordinat pada rantai asli dan nol pada pasangan independen. Untuk training yang hanya menanyakan satu titik waktu, perbedaan ini boleh jadi tidak relevan. Jika kita menguji algoritma yang bergantung pada pasangan keadaan, perbedaannya menentukan apakah pengujian kita sah. Hal ini akan kita temui lagi pada DDIM.

## Mengapa posterior untuk training boleh melihat jawaban?

Pada arah generatif kita perlu mempelajari $$p_\theta(x_{t-1}\mid x_t)$$. Dalam training kita justru menghitung $$q(x_{t-1}\mid x_t,x_0)$$. Jika simulator mengetahui gambar bersih, bukankah ia mendapat tugas lebih mudah?

Betul. Keuntungan ini kita gunakan untuk membuat target training. Tahan $$x_t$$ tetap dan rata-ratakan loss terhadap semua kemungkinan $$x_0$$. Misalkan $$u=x_{t-1}$$, $$q_0=q(u\mid x_t,x_0)$$ dan $$\bar q=q(u\mid x_t)$$. Sisipkan $$\bar q$$ ke dalam rasio log pada divergensi Kullback–Leibler (KL).

$$\log\frac{q_0(u)}{p_\theta(u\mid x_t)}=\log\frac{q_0(u)}{\bar q(u)}+\log\frac{\bar q(u)}{p_\theta(u\mid x_t)}.$$

Setelah dirata-ratakan, suku pertama tidak bergantung pada parameter jaringan. Pada suku kedua, merata-ratakan $$q_0$$ terhadap distribusi $$x_0$$ bersyarat pada $$x_t$$ menghasilkan $$\bar q$$. Jadi yang tersisa untuk dioptimalkan adalah KL antara distribusi mundur yang tersedia saat generasi dan model kita. Jika keluarga model dibatasi menjadi satu Gaussian, kita hanya dapat mencari aproksimasi terbaik dalam keluarga itu.

## Mengapa dua langkah tidak selalu sama pentingnya?

Untuk sinyal dengan varians satu, definisikan rasio daya sinyal terhadap noise (SNR). Dari tiga angka tadi kita memperoleh 9,00, 2,57 dan 1,02. Selisih satu indeks waktu menyembunyikan perubahan yang sangat berbeda.

$$r_t=\frac{\bar\alpha_t}{1-\bar\alpha_t}.$$

Pertimbangkan satu suku KL untuk $$t\ge2$$ pada batas variational [1,2]. Kita memakai varians posterior yang sama pada kedua Gaussian dan memprediksi citra bersih. Selisih kedua mean sama dengan error citra bersih dikalikan koefisien $$x_0$$ pada mean posterior DDPM. Dengan $$a=\bar\alpha_t$$ dan $$b=\bar\alpha_{t-1}$$, kuadrat koefisien dibagi dua kali varians menghasilkan

$$w_t=\frac{b\beta_t}{2(1-a)(1-b)}=\frac{r_{t-1}-r_t}{2}.$$

Persamaan terakhir mengikuti $$b\beta_t=b-a$$. Bobot contoh kita menjadi 3,214 dan 0,778. Jika error citra bersih identik, kontribusi pertama lebih dari empat kali kontribusi kedua. Saat beralih ke prediksi noise, kuadrat error citra bersih berubah dengan faktor $$1/r_t$$. Inilah alasan kita perlu menyebutkan target prediksi ketika mendiskusikan bobot loss.

> Pada $$t=0$$, SNR tak berhingga. Batas variational memisahkan rekonstruksi awal dan pencocokan prior di ujung lain. Jadwal tiga langkah ini masih menyisakan sinyal kuat, sehingga memulai generasi dari normal standar akan menimbulkan mismatch.

## Menambah jumlah langkah tanpa mengubah masalah

Ambil satu transisi dengan $$\beta=0.36$$. Kita ingin membaginya menjadi dua transisi yang sama kuat. Apakah kita bisa memakai 0,18 dan 0,18? Daya sinyal yang tersisa akan menjadi $$0.82^2=0.6724$$. Targetnya 0,64. Untuk mempertahankan target, kita perlu $$1-\beta'=\sqrt{0.64}=0.8$$. Masing-masing beta justru 0,2.

Secara umum, pilih kurva daya sinyal kontinu $$A(u)$$ yang menurun dengan $$A(0)=1$$. Pada grid apa pun, hitung nilai transisi dari rasio dua titik yang berdekatan.

$$\beta_i=1-\frac{A(u_i)}{A(u_{i-1})}.$$

Kita bisa membandingkan grid 100 langkah dan 1.000 langkah yang mempunyai marginal sama di titik waktu bersama. Jika menggunakan jadwal cosine [4], perhatikan bahwa implementasi sering membatasi beta terakhir agar tidak terjadi pembagian nol. Akibatnya, daya sinyal terminal bisa sangat kecil tetapi tetap positif. [Lin dkk.](https://arxiv.org/abs/2305.08891) membahas dampak ketidaksesuaian ujung jadwal terhadap generasi.

Perhatikan hubungan dengan bobot SNR. Jika sebuah interval dibelah dua, jumlah kedua bobot tetap karena nilai SNR di tengah saling menghapus. Namun nilai error prediksi pada dua titik biasanya berbeda. Jadi invariansi jumlah bobot tidak membuat loss diskret otomatis sama. Dalam limit kontinu dan dengan asumsi yang sesuai, kita dapat mengganti variabel integrasi menjadi SNR sebagaimana dibahas Kingma dkk. [2].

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

## Dari dua huruf ke kosakata berukuran K

Sejauh ini kita memilih A dan B agar semua lintasan dapat kita tulis. Bagaimana jika alfabet berisi 50.000 token? Menambah bilangan Gaussian ke ID token mengasumsikan ada makna pada jarak antara ID 102 dan 103. Padahal menukar penomoran seluruh kosakata tidak mengubah kalimat yang direpresentasikannya. Kita perlu mendeskripsikan perpindahan langsung di antara kategori.

Gunakan vektor baris one-hot $$e_i$$ untuk kategori ke-$$i$$. Definisikan $$Q_t[i,j]$$ sebagai probabilitas menuju $$j$$ dari $$i$$ pada langkah ke-$$t$$. Setiap baris nonnegatif dan berjumlah satu. Setelah dua langkah kita jumlahkan semua kemungkinan simbol perantara. Operasi ini persis perkalian matriks.

$$\bar Q_t=Q_1Q_2\cdots Q_t,\quad \bar Q_0=I,\qquad q(x_t=j\mid x_0=i)=(e_i\bar Q_t)_j.$$

Urutannya penting. Bayangkan transisi pertama mengabaikan simbol asal dan mengeluarkan A dengan probabilitas 0,8. Transisi kedua menukar huruf dengan probabilitas 0,9. Peluang A setelah keduanya adalah $$0.8(0.1)+0.2(0.9)=0.26$$. Jika kita balik urutannya, probabilitasnya kembali menjadi 0,8 karena operasi terakhir membuang seluruh riwayat.

### Noise besar belum tentu menghilangkan informasi

Ambil kembali contoh dua huruf. Misalkan $$u_t=P(x_t=A\mid x_0=A)$$, dan peluang menukar huruf pada setiap langkah adalah $$\beta$$. Kita dapat mencapai A dengan tetap pada A atau berpindah dari B. Maka $$u_t=(1-\beta)u_{t-1}+\beta(1-u_{t-1})$$. Kurangi kedua sisi dengan setengah.

$$u_t-\tfrac12=(1-2\beta)(u_{t-1}-\tfrac12),\qquad u_t=\tfrac12[1+(1-2\beta)^t].$$

<div class="note-lab" data-topic="discretediff"></div>

Geser ke 0,5. Satu langkah saja sudah menghapus semua petunjuk mengenai huruf awal. Sekarang geser hingga satu. Setiap simbol pasti berubah, tetapi kita dapat memulihkan huruf awal dengan sempurna selama mengetahui paritas waktu. Di sini kita perlu membedakan **berapa sering token berubah** dan **berapa banyak informasi yang tersisa**.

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

## Tiga pilihan kernel dan konsekuensinya

### Mengganti token secara seragam

Dalam multinomial diffusion [5], ambil $$U=\mathbf1\mathbf1^\top/K$$. Dengan peluang $$\beta_t$$ kita ambil ulang simbol dari distribusi seragam, termasuk kemungkinan memperoleh simbol yang sama. Dengan sisa peluang kita pertahankan simbol semula.

$$Q_t=(1-\beta_t)I+\beta_t U.$$

Jika sebuah simbol pernah diambil ulang, distribusinya sudah seragam dan langkah berikutnya mempertahankan keseragaman itu. Argumen aljabarnya adalah $$U^2=U$$. Dengan $$a_t=\prod_{i=1}^t(1-\beta_i)$$ kita dapat langsung menuliskan

$$\bar Q_t=a_t I+(1-a_t)U,\qquad P(x_t=x_0\mid x_0)=a_t+(1-a_t)/K.$$

Pada kosakata empat huruf dengan $$a_t=0.6$$, peluang mengamati huruf asli adalah 0,7. Sebagian huruf yang tampaknya tidak rusak ternyata sudah diambil ulang. Pada alfabet biner, probabilitas tukar efektif untuk satu langkah adalah $$\beta_t/2$$. Inilah alasan slider sebelumnya dan parameter redraw tidak boleh ditafsirkan sama.

### Menghapus token dengan simbol khusus

Tambahkan satu simbol M yang tidak pernah muncul dalam data bersih. Definisikan matriks $$R$$ yang seluruh barisnya menunjuk ke M. Sekali menempati M, token akan tetap berada di sana pada seluruh langkah maju berikutnya. Sifat ini disebut *absorbing state*.

$$Q_t=(1-\beta_t)I+\beta_t R,\qquad \bar Q_t=a_t I+(1-a_t)R.$$

Aljabarnya mirip karena $$R^2=R$$. Namun jika sebuah huruf masih terlihat, sekarang kita yakin huruf itu asli. Ketika Anda melihat A[M]C[M]B[M], Anda hanya perlu menebak posisi 2, 4 dan 6. Simbol M memberi tahu kita **di mana** informasi telah hilang.

![Contoh lintasan masking enam posisi](/assets/img/notes/mask-chain.svg)

*Satu lintasan yang mungkin. Baca dari atas ke bawah untuk proses maju dan dari bawah ke atas untuk melihat tugas yang harus dipecahkan sampler.*

### Ketika kategori memiliki struktur

Pada piksel 8-bit, mengubah intensitas 127 menjadi 128 sering lebih wajar daripada menjadi 0. D3PM [3] mempelajari antara lain transisi yang memberi bobot lebih besar ke tetangga dekat. Untuk kosakata teks kita dapat menggunakan graf kedekatan embedding. Namun kedekatan semantik tidak selalu mempertahankan detail yang kita perlukan. “Menang” dan “kalah” sering muncul pada konteks yang mirip.

Ada harga komputasinya. Untuk 50.000 simbol, satu matriks padat float32 memerlukan 10 GB dalam satuan desimal. Kernel seragam dan mask dapat dijalankan dengan satu koin per posisi untuk menentukan apakah terjadi korupsi, tanpa menyimpan matriks tersebut. Untuk kernel terstruktur, periksa juga apakah distribusi terminal yang Anda gunakan memang dapat dicapai dari seluruh keadaan awal. Dua kelompok tanpa jalur penghubung dapat mempertahankan identitas kelompok selamanya.

## Posterior D3PM dalam tiga baris

Kita tahu token asal $$i$$ dan hasil akhir $$j$$. Hipotesisnya adalah token perantara $$k$$. Untuk setiap kandidat, hitung probabilitas mencapai kandidat tersebut dari awal, lalu kalikan dengan peluang kandidat itu menghasilkan observasi akhir. Bagi dengan probabilitas total observasi.

$$q(x_{t-1}=k,x_t=j\mid x_0=i)=\bar Q_{t-1}[i,k]Q_t[k,j].$$

$$q(x_t=j\mid x_0=i)=\sum_k\bar Q_{t-1}[i,k]Q_t[k,j].$$

$$q(x_{t-1}=k\mid x_t=j,x_0=i)=\frac{\bar Q_{t-1}[i,k]Q_t[k,j]}{\bar Q_t[i,j]}.$$

Kita membaca **baris** matriks kumulatif dan **kolom** matriks langkah terakhir. Transisi simetris dapat menyembunyikan kesalahan transpose. Pada contoh asimetris tadi, jika hasil akhirnya A, posterior bahwa langkah sebelumnya A adalah $$0.08/0.26\approx0.3077$$. Cobalah mengeceknya menggunakan fungsi posterior di atas.

Ketika generasi, $$i$$ belum diketahui. Salah satu parameterisasi yang sah adalah memprediksi $$\pi_\theta(i\mid x_t)$$, lalu mencampur posterior yang dinormalisasi untuk setiap kandidat awal yang kompatibel.

$$p_\theta(k\mid x_t)=\sum_i\pi_\theta(i\mid x_t)\,q(k\mid x_t,i).$$

Hati-hati ketika membaca Pers. 4 D3PM. Di sana penulis menggunakan konstruksi proporsional berbasis probabilitas gabungan dan melakukan normalisasi setelah penjumlahan. Secara umum urutan operasi ini mengubah bobot efektif menjadi sebanding dengan $$\pi_\theta(i\mid x_t)\bar Q_t[i,j]$$. Pada observasi M dengan masking seragam terhadap jenis token, faktor kedua sama untuk semua kandidat bersih. Kedua cara lalu bertemu pada jawaban yang sama.

## Dari probabilitas bertahan ke peluang membuka mask

Misalkan kita melompat mundur dari $$t$$ ke $$s<t$$. Ada dua kemungkinan saat kita melihat M. Token tersebut sudah hilang pada waktu $$s$$, atau ia masih tampak saat itu dan baru hilang sesudahnya. Karena kejadian hilang bersifat bersarang, kita dapat menghitung selisih peluangnya secara langsung [6,7].

$$P(x_s=M\mid x_t=M)=\frac{1-a_s}{1-a_t},\qquad r_{s,t}=P(x_s=x_0\mid x_t=M)=\frac{a_s-a_t}{1-a_t}.$$

Pilih jadwal linear $$a_t=1-t/T$$. Artinya setiap posisi memilih satu waktu penghapusan secara seragam dari 1 hingga $$T$$. Jika saat ini posisi itu sudah hilang pada langkah 8, waktu hilangnya pasti salah satu dari delapan langkah pertama. Ketika mundur satu langkah, peluang kita membuka mask adalah 1/8. Jika langsung melompat ke langkah 4, peluangnya 4/8.

Jangan tertukar antara tiga probabilitas. Pada $$T=12,t=8$$, probabilitas marginal tersembunyi adalah $$8/12$$. Peluang **maju** menghapus token yang masih hidup pada langkah 7 adalah $$1/(12-8+1)=1/5$$. Peluang **mundur** mengungkap token yang sudah tersembunyi pada langkah 8 adalah $$1/8$$. Ketiganya mengondisikan pada kejadian yang berbeda.

## Mengapa training berubah menjadi cross-entropy berbobot?

Untuk satu posisi yang sudah terlihat, kita menyalin token dan kedua distribusi mundur identik. Kontribusi KL nol. Untuk posisi tersembunyi, posterior yang mengetahui jawaban memberi massa $$1-r$$ pada M dan $$r$$ pada token bersih $$c$$. Model memberi massa $$1-r$$ pada M dan menyebar sisa massa menurut $$\pi_\theta$$. Kita tetapkan prediksi simbol bersih tidak boleh mengeluarkan M.

$$D_{\rm KL}(q\Vert p_\theta)=(1-r)\log 1+r\log\frac{r}{r\pi_\theta(c\mid x_t)}=-r\log \pi_\theta(c\mid x_t).$$

Pada langkah pertama $$r=1$$, suku rekonstruksi memberi bentuk yang sama. Di ujung lain semua posisi pasti menjadi M sehingga KL terhadap prior semua-mask bernilai nol. Sekarang jumlahkan seluruh waktu dan posisi. Kita bagi dengan panjang $$L$$ agar satuan loss adalah nat per posisi asal.

$$\mathcal L=\frac1L\sum_{t=1}^T\mathbb E_q\sum_{i=1}^L\frac{\mathbf1[x_t^i=M]}{t}\left[-\log\pi_\theta(x_0^i\mid x_t)\right].$$

Jika kita hanya mengambil satu waktu secara seragam per contoh, kalikan kontribusinya dengan $$T$$. Mengapa tidak membagi dengan jumlah mask yang terambil? Karena jumlah tersebut acak dan kadang nol. Mengubah pembagi akan mengubah distribusi bobot contoh. Berikut implementasi lengkap fungsi loss dan pembentukan inputnya.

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

Uji sederhana untuk melihat apakah pembobotan tadi benar adalah mengganti model dengan distribusi seragam empat huruf. Untuk satu posisi, ekspektasi indikator mask sama dengan $$t/T$$. Kalikan dengan $$T/t$$. Kedua faktor saling menghapus sehingga loss ekspektasinya $$\log 4$$ pada setiap waktu. Jika loss bertambah linier terhadap waktu, periksa kembali implementasi Anda.

## Eksperimen lengkap dengan 64 urutan

Sekarang kita dapat kembali ke teka-teki awal. Ambil tiga huruf $$U,V,W$$ secara independen dan seragam dari A, B, C, D. Bentuk urutan $$UVWWVU$$. Terdapat $$4^3=64$$ kemungkinan valid dari $$4^6=4096$$ kemungkinan. Seluruh posisi secara individual seragam. Seluruh struktur ada pada ketergantungan antarpasangan.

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

Kita gunakan dua blok Transformer, masing-masing memiliki empat attention head. Embedding posisi diperlukan karena model harus membedakan posisi kedua dari posisi kelima. Perhatian boleh melihat kedua arah. Simbol mask tetap berada dalam konteks dan tidak diperlakukan sebagai padding. Vektor input berukuran 32 dan empat logit keluaran hanya mencakup huruf valid.

Mengapa waktu tidak diberikan ke jaringan? Untuk pola mask tertentu, probabilitas terjadinya pola tersebut bergantung pada waktu, tetapi sama untuk semua teks bersih yang kompatibel. Dalam aturan Bayes faktor ini saling menghapus. Jaringan cukup memprediksi posterior huruf dari konteks. Sampler masih memerlukan waktu untuk memutuskan kapan membuka posisi. Jika peluang penghapusan bergantung pada isi token, argumen pembatalan ini perlu ditinjau kembali.

[Unduh masked_palindrome.py](/assets/lab/masked_palindrome.py). Jalankan **python masked_palindrome.py** setelah memasang PyTorch. Script membangun semua contoh sendiri, melatih AdamW selama 1.200 pembaruan dengan batch 64 dan mengevaluasi lima sampler pada bobot yang sama. Kita sengaja menggunakan seluruh populasi training. Pertanyaan eksperimen ini adalah apakah sampler berhasil merepresentasikan dependensi yang dipelajari.

### Membaca hasil jaringan sebelum menjalankan sampler

Masukkan A · C · B · dengan titik sebagai mask. Pasangan yang terbuka mengharuskan posisi 2, 4 dan 6 berisi B, C dan A. Pada percobaan CPU dengan seed 23, jaringan memberi probabilitas 0,9972, 0,9979 dan 0,9977 pada ketiga jawaban tersebut. Saat semua posisi disembunyikan, keempat probabilitas pada posisi pertama sekitar 0,271, 0,241, 0,220 dan 0,269.

Prediksi yang baik justru harus tidak yakin ketika pasangan huruf sama-sama hilang. Memaksanya memberi satu jawaban dengan probabilitas mendekati satu pada kondisi tersebut akan mengurangi keragaman. Masalah yang tersisa adalah bagaimana membuat dua keputusan yang belum pasti tetap konsisten.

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

### Tiga kebijakan utama untuk membuka posisi

**Sekaligus.** Sampel seluruh posisi secara independen dari prediksi pada input penuh mask. Dengan marginal seragam, tiap pasangan cocok dengan probabilitas 1/4. Agar ketiganya cocok, peluangnya $$(1/4)^3=1.5625\%$$. Bahkan model dengan prediksi marginal sempurna menghadapi batasan ini.

**Difusi 12 langkah.** Setiap posisi memilih waktu pengungkapan sendiri. Untuk satu pasangan, ada 12 pilihan waktu huruf pertama dan 12 untuk huruf kedua. Hanya 12 dari 144 kombinasi yang memiliki waktu sama. Jika berbeda, huruf yang muncul belakangan dapat menyalin pasangannya. Jika bersamaan, kedua huruf terpaksa menebak secara independen.

$$P(\text{pair correct})=1-\frac1T+\frac1{4T}=1-\frac{3}{4T}.$$

Ketiga pasangan independen dalam model ideal tadi, jadi kita pangkatkan tiga. Pada 12 langkah, prediksi analitisnya **82,40%**.

![Probabilitas palindrom valid ketika jumlah langkah bertambah](/assets/img/notes/sampling-collisions.svg)

*Kurva merupakan hitungan eksak untuk prediktor ideal dan waktu pengungkapan independen. Dua titik oranye diukur dari model terlatih.*

**Satu per satu.** Ambil permutasi acak dari enam posisi lalu buka satu posisi setiap pemanggilan. Tidak ada dua keputusan yang terjadi bersamaan. Dengan prediktor kondisional sempurna, seluruh urutan pasti valid. Ini kebijakan alternatif dengan tepat enam panggilan. Menetapkan $$T=6$$ pada sampler finite masih mengizinkan tabrakan.

## Hasil yang tidak terlihat dari nilai loss

Setiap baris di bawah memakai 8.192 sampel dengan seed evaluasi 81. NFE menghitung jumlah pemanggilan jaringan per lintasan. Kolom terakhir menghitung total variation distance (TV) distribusi empiris **di antara urutan valid** terhadap distribusi seragam 64 kemungkinan. TV bernilai nol bila kedua distribusi identik.

| Sampler | NFE | Valid | Coverage | TV |
|:--|--:|--:|--:|--:|
| Parallel | 1 | 1.50% | 53/64 | 0.2993 |
| Finite | 12 | 81.74% | 64/64 | 0.0727 |
| Serial | 6 | 99.40% | 64/64 | 0.0817 |
| Halves | 2 | 99.34% | 64/64 | 0.0757 |
| Tied | 2 | 6.41% | 64/64 | 0.1724 |

Ada dua hal yang menarik. Pertama, hasil finite berada dekat prediksi dari peluang tabrakan. Kedua, hasil serial lebih sering valid namun TV kondisionalnya sedikit lebih tinggi. Jangan langsung menyimpulkan sampler mana yang lebih baik dalam hal keragaman. Run parallel hanya menghasilkan 123 contoh valid sehingga estimasi frekuensinya jauh lebih berisik. Selain itu kita baru memakai satu seed training.

**Mengapa enam evaluasi mengalahkan dua belas?** Dengan grid finite, beberapa langkah tidak membuka posisi apa pun dan beberapa langkah membuka dua anggota pasangan sekaligus. Script tetap memanggil model untuk seluruh batch di setiap langkah. Pada urutan yang lebih panjang, membuka satu posisi per panggilan bisa jauh lebih mahal. Struktur dependensi dan implementasi batching menentukan biaya sebenarnya.

### Dapatkah kita mencapai hasil ideal dalam dua langkah?

Untuk aturan palindrom yang kita ketahui, ya. Buka posisi 1, 2, 3 bersama-sama. Ketiganya independen. Kemudian buka posisi 4, 5, 6 setelah jaringan dapat melihat tiga keputusan sebelumnya. Bandingkan dengan membuka 1, 3, 6 lalu 2, 4, 5. Pada kelompok pertama, posisi 1 dan 6 bertabrakan. Pada kelompok kedua, posisi 2 dan 5 juga bertabrakan. Peluang idealnya tinggal 1/16.

Saya jalankan keduanya pada bobot yang sama. Baris *Halves* menghasilkan **99,34%** palindrom valid. Baris *Tied* hanya **6,41%**, dekat dengan prediksi 6,25%. Biaya keduanya dua evaluasi dengan tiga huruf per evaluasi. Dengan mengontrol kedua besaran itu kita bisa menunjukkan secara langsung apa yang berubah ketika keputusan yang saling bergantung dibuat bersama.

## Seberapa kecil loss yang mungkin dicapai?

Coba tebak loss yang akan kita dapatkan jika model sudah sempurna. Ambil satu posisi dan kondisikan bahwa ia tertutup pada waktu $$t$$. Bila pasangannya terbuka, jawabannya pasti. Jika pasangannya tertutup, keempat huruf sama mungkinnya. Dua keadaan ini memiliki entropi nol dan $$\log 4$$. Pasangan tadi tertutup dengan probabilitas $$t/T$$ karena tiap posisi memakai undian independen.

Kita masih perlu memasukkan peluang posisi yang dipilih tertutup dan bobot di fungsi vlb. Kedua faktor itu saling menghapus. Rata-ratakan terhadap waktu.

$$\mathcal L^*=\frac1T\sum_{t=1}^T\underbrace{\frac{T}{t}\frac{t}{T}}_{1}\frac{t}{T}\log 4=\frac{T+1}{2T}\log 4.$$

Untuk 12 langkah hasilnya 0,751 nat per posisi. Padahal entropi data hanya $$\log(64)/6=0.693$$ nat. Selisih $$\log(4)/(2T)$$ dapat kita jelaskan tanpa menyebut kapasitas jaringan. Ketika dua posisi berpasangan harus diisi dalam langkah yang sama, model terfaktorisasi membayar ketidakpastian huruf itu dua kali. Satu batch dapat menghasilkan angka di bawah 0,751. Batas ini berlaku untuk ekspektasi seluruh populasi, waktu, dan pola mask.

### Apa yang bisa dibawa ke model bahasa?

Sebuah model autoregresif dapat memakai aturan rantai untuk menghasilkan huruf dari kiri ke kanan. Tiga huruf pertama masing-masing membutuhkan dua bit acak, sedangkan tiga sisanya tinggal disalin. Model bermasker dapat menghasilkan distribusi yang sama dalam urutan berbeda bila setiap keputusan dikondisikan pada semua keputusan sebelumnya dan prediksinya eksak. Menggabungkan beberapa keputusan dalam satu langkah menuntut asumsi tambahan tentang independensi kondisionalnya.

Pada teks alami, kita jarang tahu letak pasangan seperti ini. Dua token dapat memiliki entropi marginal tinggi dan tetap aman dibuka bersama jika keduanya independen. Dua token lain dapat memiliki entropi marginal yang identik dan justru harus disampling bergantian. **Bagaimana memilih kelompok itu jika model hanya memberi marginal per posisi?** Untuk menguji ide Anda, acak letak tiga pasangan dengan permutasi tetap, latih ulang, lalu uji apakah aturan pemilihan kelompok Anda bisa menemukan kembali jadwal dua langkah yang baik tanpa melihat permutasinya.

## Bagaimana jika waktunya kontinu tetapi tokennya tetap diskret?

Kita mulai dari gambar dengan waktu diskret dan nilai kontinu. Sekarang coba kebalikannya. Setel stopwatch dan tunggu huruf A berubah menjadi B. Kita bebas melihat stopwatch pada 0,31 atau 0,314159 detik. Pada setiap saat, huruf itu tetap A atau B. Anda baru saja membayangkan sebuah *continuous-time Markov chain* (CTMC). [Campbell et al.](https://arxiv.org/abs/2205.14987) menggunakan kerangka ini untuk difusi pada data diskret.

### Mengganti probabilitas dengan laju

Anggap dalam interval pendek $$h$$ ada peluang $$2h+o(h)$$ untuk berpindah dari A ke B dan $$h+o(h)$$ untuk arah sebaliknya. Laju dua per detik masuk akal meskipun probabilitas dua mustahil. Laju mengukur perubahan peluang per satuan waktu di sekitar nol.

Dengan konvensi vektor baris yang sama, susun laju ke dalam generator $$G$$. Setiap baris berjumlah nol agar probabilitas yang keluar dari suatu kategori sama dengan yang masuk ke kategori lain.

$$G=\begin{pmatrix}-2&2\\1&-1\end{pmatrix},\qquad Q(h)=I+hG+o(h).$$

Untuk satu detik penuh, substitusi naif $$I+G$$ memberi probabilitas −1 pada entri pertama. Kita harus membagi waktu menjadi interval kecil. Jika laju konstan, limit hasil kali transisi itu adalah eksponensial matriks.

$$Q(t)=\lim_{n\to\infty}(I+tG/n)^n=\exp(tG).$$

Kita juga dapat mengerjakannya tanpa matriks. Mulai dengan A, tulis $$u(t)=P(X_t=A)$$. Aliran masuk dari B per detik adalah $$1-u$$ dan aliran keluar ke B sebesar $$2u$$. Maka $$u'=1-3u$$. Kurangi titik setimbang $$1/3$$ lalu integrasikan.

$$u(t)=\tfrac13+\tfrac23 e^{-3t}.$$

Setelah satu detik, probabilitas berada di A sekitar 0,3665. Peluang **belum pernah meninggalkan** A hanya $$e^{-2}\approx0.1353$$ dari distribusi waktu tunggu eksponensial. Selisihnya berasal dari lintasan yang sempat pergi lalu kembali. Ini versi kontinu dari masalah token yang tampak utuh setelah penggantian seragam.

### Di mana letak score pada ruang diskret?

Misalkan saat ini kita melihat kategori $$i$$. Berapa peluang kita tadi berada di $$j\ne i$$? Bayes memberi persamaan berikut untuk $$p_t(i)>0$$.

$$P(X_{t-h}=j\mid X_t=i)=\frac{p_{t-h}(j)Q(h)[j,i]}{p_t(i)}.$$

Bagi dengan $$h$$ lalu ambil limit dari kanan. Laju mundur untuk perpindahan dari $$i$$ ke $$j$$ adalah

$$G^{\rm rev}_t[i,j]=G[j,i]\frac{p_t(j)}{p_t(i)},\qquad j\ne i.$$

Tidak ada operasi mengurangi ID token atau mencari turunannya. Kita bisa membandingkan massa di dua keadaan bertetangga. [Lou, Meng dan Ermon](https://arxiv.org/abs/2310.16834) mempelajari rasio semacam ini dengan *score entropy*. Untuk urutan, satu keadaan berarti seluruh urutan dan tetangganya bisa berupa urutan yang berbeda pada satu token. Rasio itu dapat bergantung pada konteks lengkap.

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

Soal pemeriksaan terakhir menarik. Vektor $$pG$$ adalah turunan marginal maju. Bila jam mundur berjalan dengan kecepatan yang sama, turunannya harus berganti tanda. Uji tersebut dapat menangkap transposisi matriks yang terlewat. Di titik setimbang, kedua turunan nol sehingga sebaiknya uji juga pada titik lain seperti contoh kita.

### Kembali ke enam huruf tadi

Dalam proses mask kontinu dengan waktu penghapusan independen dan seragam pada interval unit, dua waktu penghapusan sama persis dengan probabilitas nol. Tetapi jika implementasi membulatkannya ke satu dari 12 interval dan memprediksi semua token per interval sekaligus, peluang tabrakan kembali menjadi 1/12 untuk setiap pasangan. Memilih model waktu kontinu masih menyisakan keputusan penting tentang cara menjalankan sampler pada komputer.

## Jalankan eksperimen

[Unduh diagnostics.py](/assets/lab/diagnostics.py) untuk menjalankan uji tambahan di atas. File ini hanya memerlukan PyTorch.

~~~bash
python diagnostics.py discretediff
~~~

[Unduh paket PyTorch](/assets/lab/experiments.zip) atau [baca discretediff.py](/assets/lab/discretediff.py). Ekstrak ZIP, gunakan Python 3.12 dan jalankan perintah ini dari direktori hasil ekstraksi.

~~~bash
python -m pip install -r requirements.txt
python discretediff.py
~~~

## Referensi

1. Ho, Jain & Abbeel (2020). [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
2. Kingma et al. (2021). [Variational Diffusion Models](https://arxiv.org/abs/2107.00630).
3. Austin et al. (2021). [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006).
4. Nichol & Dhariwal (2021). [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672).
5. Hoogeboom et al. (2021). [Argmax Flows and Multinomial Diffusion](https://arxiv.org/abs/2102.05379).
6. Sahoo et al. (2024). [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524).
7. Shi et al. (2024). [Simplified and Generalized Masked Diffusion for Discrete Data](https://arxiv.org/abs/2406.04329).
8. Campbell et al. (2022). [A Continuous Time Framework for Discrete Denoising Models](https://arxiv.org/abs/2205.14987).
9. Lou, Meng & Ermon (2024). [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://arxiv.org/abs/2310.16834).

[← DDPM](/posts/ddpm/)　·　[DDIM →](/posts/ddim/)
