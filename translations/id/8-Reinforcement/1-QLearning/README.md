# Pengantar Pembelajaran Penguatan dan Q-Learning

![Ringkasan pembelajaran penguatan dalam pembelajaran mesin dalam bentuk sketchnote](../../../../translated_images/id/ml-reinforcement.94024374d63348db.webp)
> Sketchnote oleh [Tomomi Imura](https://www.twitter.com/girlie_mac)

Pembelajaran penguatan melibatkan tiga konsep penting: agen, beberapa keadaan, dan sekumpulan tindakan untuk setiap keadaan. Dengan menjalankan suatu tindakan dalam keadaan tertentu, agen akan menerima imbalan. Bayangkan kembali permainan komputer Super Mario. Kamu adalah Mario, berada di sebuah level permainan, berdiri di dekat tepi jurang. Di atasmu ada koin. Kamu sebagai Mario, berada di suatu level permainan, pada posisi tertentu ... itulah keadaanmu. Bergerak satu langkah ke kanan (sebuah tindakan) akan membuatmu jatuh ke jurang, dan itu akan memberimu skor numerik yang rendah. Namun, menekan tombol lompat akan memberimu satu poin dan membuatmu tetap hidup. Itu adalah hasil yang positif dan seharusnya memberimu skor numerik positif.

Dengan menggunakan pembelajaran penguatan dan simulator (permainan), kamu dapat belajar memainkan permainan tersebut untuk memaksimalkan imbalan, yaitu tetap hidup dan meraih poin sebanyak mungkin.

[![Pengantar Pembelajaran Penguatan](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Klik gambar di atas untuk mendengarkan Dmitry membahas Pembelajaran Penguatan

## [Kuis sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Prasyarat dan Penyiapan

Dalam pelajaran ini, kita akan bereksperimen dengan kode Python. Kamu seharusnya dapat menjalankan kode Jupyter Notebook dari pelajaran ini, baik di komputer maupun di cloud.

Kamu dapat membuka [notebook pelajaran](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) dan mengikuti pelajaran ini untuk membuatnya.

> **Catatan:** Jika kamu membuka kode ini dari cloud, kamu juga perlu mengambil [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) file, yang digunakan dalam kode notebook. Tambahkan file itu ke direktori yang sama dengan notebook. Pastikan `numpy`, `matplotlib`, dan `opencv-python` sudah terpasang (`pip install numpy matplotlib opencv-python`), karena `rlboard.py` menggunakan OpenCV (`cv2`) untuk merender papan.

## Pendahuluan

Dalam pelajaran ini, kita akan menjelajahi dunia **[Peter dan Serigala](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, yang terinspirasi oleh dongeng musikal karya komponis Rusia, [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Kita akan menggunakan **Pembelajaran Penguatan** agar Peter dapat menjelajahi lingkungannya, mengumpulkan apel yang lezat, dan menghindari pertemuan dengan serigala.

**Pembelajaran Penguatan** (RL) adalah teknik pembelajaran yang memungkinkan kita mempelajari perilaku optimal dari suatu **agen** dalam suatu **lingkungan** dengan melakukan banyak eksperimen. Agen dalam lingkungan ini harus memiliki suatu **tujuan**, yang ditentukan oleh sebuah **fungsi imbalan**.

## Lingkungan

Demi kesederhanaan, anggap dunia Peter sebagai papan persegi berukuran `width` x `height`, seperti ini:

![Lingkungan Peter](../../../../translated_images/id/environment.40ba3cb66256c93f.webp)

Setiap sel pada papan ini dapat berupa:

* **tanah**, tempat Peter dan makhluk lain dapat berjalan.
* **air**, yang jelas tidak dapat dilewati.
* sebuah **pohon** atau **rumput**, tempat untuk beristirahat.
* sebuah **apel**, yang melambangkan sesuatu yang akan senang ditemukan Peter untuk dimakan.
* seekor **serigala**, yang berbahaya dan harus dihindari.

Ada modul Python terpisah, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), yang berisi kode untuk bekerja dengan lingkungan ini. Karena kode ini tidak penting untuk memahami konsep kita, kita akan mengimpor modul tersebut dan menggunakannya untuk membuat papan contoh (blok kode 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Kode ini seharusnya mencetak gambar lingkungan yang mirip dengan gambar di atas.

## Tindakan dan kebijakan

Dalam contoh kita, tujuan Peter adalah menemukan apel sambil menghindari serigala dan rintangan lainnya. Untuk melakukannya, pada dasarnya ia dapat berjalan ke sana kemari sampai menemukan apel.

Karena itu, pada posisi mana pun, ia dapat memilih salah satu tindakan berikut: atas, bawah, kiri, dan kanan.

Kita akan mendefinisikan tindakan tersebut sebagai kamus, lalu memetakannya ke pasangan perubahan koordinat yang sesuai. Misalnya, bergerak ke kanan (`R`) akan berpadanan dengan pasangan `(1,0)`. (blok kode 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Singkatnya, strategi dan tujuan skenario ini adalah sebagai berikut:

- **Strategi**, agen kita (Peter) ditentukan oleh sesuatu yang disebut **kebijakan**. Kebijakan adalah fungsi yang mengembalikan tindakan pada keadaan tertentu. Dalam kasus kita, keadaan masalah direpresentasikan oleh papan, termasuk posisi pemain saat ini.

- **Tujuan**, pembelajaran penguatan adalah mempelajari kebijakan yang baik agar kita dapat menyelesaikan masalah secara efisien. Namun, sebagai acuan dasar, mari kita pertimbangkan kebijakan paling sederhana yang disebut **jalan acak**.

## Jalan acak

Pertama, mari kita selesaikan masalah dengan menerapkan strategi jalan acak. Dengan jalan acak, kita akan memilih tindakan berikutnya secara acak dari tindakan yang diizinkan sampai mencapai apel (blok kode 3).

1. Terapkan jalan acak dengan kode berikut:

    ```python
    def random_policy(m):
        return random.choice(list(actions))
    
    def walk(m,policy,start_position=None):
        n = 0 # number of steps
        # set initial position
        if start_position:
            m.human = start_position 
        else:
            m.random_start()
        while True:
            if m.at() == Board.Cell.apple:
                return n # success!
            if m.at() in [Board.Cell.wolf, Board.Cell.water]:
                return -1 # eaten by wolf or drowned
            while True:
                a = actions[policy(m)]
                new_pos = m.move_pos(m.human,a)
                if m.is_valid(new_pos) and m.at(new_pos)!=Board.Cell.water:
                    m.move(a) # do the actual move
                    break
            n+=1
    
    walk(m,random_policy)
    ```

    Pemanggilan `walk` seharusnya mengembalikan panjang jalur terkait, yang dapat berbeda dari satu eksekusi ke eksekusi lainnya. 

1. Jalankan eksperimen berjalan beberapa kali (misalnya, 100 kali), lalu cetak statistik yang dihasilkan (blok kode 4):

    ```python
    def print_statistics(policy):
        s,w,n = 0,0,0
        for _ in range(100):
            z = walk(m,policy)
            if z<0:
                w+=1
            else:
                s += z
                n += 1
        print(f"Average path length = {s/n}, eaten by wolf: {w} times")
    
    print_statistics(random_policy)
    ```

    Perhatikan bahwa panjang rata-rata jalur sekitar 30–40 langkah, cukup banyak jika dibandingkan dengan jarak rata-rata ke apel terdekat yang sekitar 5–6 langkah.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Fungsi imbalan

Agar kebijakan kita lebih cerdas, kita perlu memahami tindakan mana yang "lebih baik" daripada tindakan lainnya. Untuk melakukannya, kita perlu menentukan tujuan kita.

Tujuan dapat ditentukan melalui **fungsi imbalan**, yang akan mengembalikan nilai skor untuk setiap keadaan. Semakin tinggi angkanya, semakin baik imbalannya. (blok kode 5)

```python
move_reward = -0.1
goal_reward = 10
end_reward = -10

def reward(m,pos=None):
    pos = pos or m.human
    if not m.is_valid(pos):
        return end_reward
    x = m.at(pos)
    if x==Board.Cell.water or x == Board.Cell.wolf:
        return end_reward
    if x==Board.Cell.apple:
        return goal_reward
    return move_reward
```

Hal menarik tentang fungsi imbalan adalah bahwa dalam kebanyakan kasus, *kita hanya menerima imbalan yang berarti pada akhir permainan*. Artinya, algoritme kita harus mengingat langkah-langkah "baik" yang menghasilkan imbalan positif di akhir, lalu meningkatkan bobotnya. Sebaliknya, semua tindakan yang menghasilkan hal buruk harus dihindari.

## Q-Learning

Algoritme yang akan kita bahas di sini disebut **Q-Learning**. Dalam algoritme ini, kebijakan ditentukan oleh sebuah fungsi (atau struktur data) yang disebut **Tabel-Q**. Tabel ini mencatat "nilai kebaikan" setiap tindakan pada keadaan tertentu.

Disebut Tabel-Q karena tabel ini sering kali lebih mudah direpresentasikan sebagai tabel atau larik multidimensi. Karena papan kita memiliki dimensi `width` x `height`, kita dapat merepresentasikan Tabel-Q menggunakan larik numpy dengan bentuk `width` x `height` x `len(actions)`: (blok kode 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Perhatikan bahwa kita menginisialisasi semua nilai Tabel-Q dengan nilai yang sama, dalam kasus kita - 0.25. Ini sesuai dengan kebijakan "jalan acak", karena semua tindakan pada setiap keadaan sama baiknya. Kita dapat meneruskan Tabel-Q ke `plot` fungsi untuk memvisualisasikan tabel pada papan: `m.plot(Q)`.

![Lingkungan Peter](../../../../translated_images/id/env_init.04e8f26d2d60089e.webp)

Di tengah setiap sel terdapat "panah" yang menunjukkan arah gerak yang diutamakan. Karena semua arah memiliki nilai yang sama, sebuah titik ditampilkan.

Sekarang kita perlu menjalankan simulasi, menjelajahi lingkungan, dan mempelajari distribusi nilai Tabel-Q yang lebih baik, sehingga kita dapat menemukan jalur menuju apel dengan jauh lebih cepat.

## Inti Q-Learning: Persamaan Bellman

Begitu kita mulai bergerak, setiap tindakan akan memiliki imbalan terkait, yaitu secara teori kita dapat memilih tindakan berikutnya berdasarkan imbalan langsung tertinggi. Namun, di sebagian besar keadaan, tindakan tersebut tidak akan mencapai tujuan kita untuk menemukan apel, sehingga kita tidak dapat langsung menentukan arah mana yang lebih baik.

> Ingat, yang penting bukanlah hasil langsung, melainkan hasil akhir yang akan kita peroleh pada akhir simulasi.

Untuk memperhitungkan imbalan yang tertunda ini, kita perlu menggunakan prinsip **[pemrograman dinamis](https://en.wikipedia.org/wiki/Dynamic_programming)**, yang memungkinkan kita berpikir tentang masalah kita secara rekursif.

Misalkan kita sekarang berada dalam keadaan *s*, dan ingin berpindah ke keadaan berikutnya *s'*. Dengan demikian, kita akan menerima imbalan langsung *r(s,a)*, yang ditentukan oleh fungsi imbalan, ditambah sejumlah imbalan di masa depan. Jika kita menganggap Tabel-Q mencerminkan "daya tarik" setiap tindakan dengan benar, maka pada keadaan *s'* kita akan memilih tindakan *a* yang memiliki nilai maksimum *Q(s',a')*. Dengan demikian, imbalan masa depan terbaik yang dapat kita peroleh pada keadaan *s* akan ditentukan sebagai `max`<sub>a'</sub>*Q(s',a')* (maksimum di sini dihitung atas semua kemungkinan tindakan *a'* pada keadaan *s'*).

Ini menghasilkan **rumus Bellman** untuk menghitung nilai Tabel-Q pada keadaan *s*, dengan tindakan *a*:

<img src="../../../../translated_images/id/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Di sini γ adalah apa yang disebut **faktor diskonto** yang menentukan sejauh mana kita sebaiknya mengutamakan imbalan saat ini dibandingkan imbalan di masa depan, dan sebaliknya.

## Algoritme Pembelajaran

Berdasarkan persamaan di atas, sekarang kita dapat menulis pseudokode untuk algoritme pembelajaran kita:

* Inisialisasi Tabel-Q Q dengan angka yang sama untuk semua keadaan dan tindakan
* Tetapkan laju pembelajaran α ← 1
* Ulangi simulasi berkali-kali
   1. Mulai dari posisi acak
   1. Ulangi
        1. Pilih tindakan *a* pada keadaan *s*
        2. Jalankan tindakan dengan berpindah ke keadaan baru *s'*
        3. Jika kondisi akhir permainan tercapai, atau imbalan total terlalu kecil, akhiri simulasi  
        4. Hitung imbalan *r* pada keadaan baru
        5. Perbarui Fungsi-Q sesuai dengan persamaan Bellman: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Perbarui imbalan total dan kurangi α.

## Eksploitasi vs. eksplorasi

Dalam algoritme di atas, kita tidak menentukan secara persis cara memilih tindakan pada langkah 2.1. Jika kita memilih tindakan secara acak, kita akan **menjelajahi** lingkungan secara acak, dan kemungkinan besar kita juga akan sering mati serta menjelajahi area yang biasanya tidak akan kita kunjungi. Pendekatan alternatifnya adalah **mengeksploitasi** nilai Tabel-Q yang sudah kita ketahui, lalu memilih tindakan terbaik (dengan nilai Tabel-Q yang lebih tinggi) pada keadaan *s*. Namun, hal ini akan mencegah kita menjelajahi keadaan lain, dan kemungkinan besar kita tidak akan menemukan solusi optimal.

Jadi, pendekatan terbaik adalah menyeimbangkan eksplorasi dan eksploitasi. Caranya, tindakan pada keadaan *s* dipilih dengan probabilitas yang sebanding dengan nilai dalam Tabel-Q. Pada awalnya, ketika semua nilai Tabel-Q sama, tindakan akan dipilih secara acak. Namun, seiring kita mempelajari lingkungan, kita akan lebih mungkin mengikuti rute optimal sambil sesekali membiarkan agen memilih jalur yang belum dijelajahi.

## Implementasi Python

Sekarang kita siap menerapkan algoritme pembelajaran. Sebelum melakukannya, kita juga memerlukan fungsi untuk mengubah angka sembarang dalam Tabel-Q menjadi vektor probabilitas untuk tindakan terkait.

1. Buat fungsi `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Kita menambahkan beberapa `eps` ke vektor asli untuk menghindari pembagian dengan 0 pada kasus awal, ketika semua komponen vektor sama.

Jalankan algoritme pembelajaran selama 5000 eksperimen, yang juga disebut **epoch**: (blok kode 8)
```python
for epoch in range(5000):

    # Pick initial point
    m.random_start()

    # Start travelling
    n = 0
    cum_reward = 0
    while True:
        x, y = m.human
        v = probs(Q[x, y])
        a = random.choices(list(actions), weights=v)[0]
        dpos = actions[a]
        m.move(dpos, check_correctness=False) # we allow player to move outside the board, which terminates episode
        r = reward(m)
        cum_reward += r
        if r == end_reward or cum_reward < -1000:
            lpath.append(n)
            break
        alpha = np.exp(-n / 10e5)
        gamma = 0.5
        ai = action_idx[a]
        Q[x, y, ai] = (1 - alpha) * Q[x, y, ai] + alpha * (r + gamma * Q[x + dpos[0], y + dpos[1]].max())
        n += 1
```

Setelah menjalankan algoritme ini, Tabel-Q seharusnya diperbarui dengan nilai-nilai yang menentukan daya tarik berbagai tindakan pada setiap langkah. Kita dapat mencoba memvisualisasikan Tabel-Q dengan menggambar vektor pada setiap sel yang menunjuk ke arah gerakan yang diinginkan. Demi kesederhanaan, kita menggambar lingkaran kecil, bukan ujung panah.

<img src="../../../../translated_images/id/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Memeriksa kebijakan

Karena Q-Table mencantumkan "daya tarik" setiap tindakan pada setiap keadaan, kita dapat dengan mudah menggunakannya untuk menentukan navigasi yang efisien di dunia kita. Dalam kasus paling sederhana, kita dapat memilih tindakan yang sesuai dengan nilai tertinggi di Q-Table: (blok kode 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Jika Anda mencoba kode di atas beberapa kali, Anda mungkin menyadari bahwa terkadang kode tersebut "macet", dan Anda perlu menekan tombol STOP di notebook untuk menghentikannya. Ini terjadi karena mungkin ada situasi ketika dua keadaan "menunjuk" satu sama lain dalam hal Nilai-Q optimal, sehingga agen akhirnya bergerak di antara kedua keadaan itu tanpa batas.

## 🚀Tantangan

> **Tugas 1:** Ubah `walk` fungsi untuk membatasi panjang maksimum jalur hingga jumlah langkah tertentu (misalnya, 100), lalu amati kode di atas sesekali mengembalikan nilai ini.

> **Tugas 2:** Ubah `walk` fungsi agar tidak kembali ke tempat-tempat yang sebelumnya sudah dikunjungi. Ini akan mencegah `walk` terjebak dalam perulangan, tetapi agen masih bisa "terjebak" di lokasi yang tidak dapat ditinggalkannya.

## Navigasi

Kebijakan navigasi yang lebih baik adalah kebijakan yang kita gunakan selama pelatihan, yang memadukan eksploitasi dan eksplorasi. Dengan kebijakan ini, kita akan memilih setiap tindakan dengan probabilitas tertentu yang sebanding dengan nilai-nilai dalam Q-Table. Strategi ini masih dapat menyebabkan agen kembali ke posisi yang sudah dijelajahinya, tetapi, seperti yang dapat Anda lihat dari kode di bawah, strategi ini menghasilkan rata-rata jalur yang sangat pendek menuju lokasi yang diinginkan (ingat bahwa `print_statistics` menjalankan simulasi sebanyak 100 kali): (blok kode 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Setelah menjalankan kode ini, Anda seharusnya mendapatkan rata-rata panjang jalur yang jauh lebih pendek daripada sebelumnya, yakni sekitar 3–6.

## Menyelidiki proses pembelajaran

Seperti yang telah kita sebutkan, proses pembelajaran merupakan keseimbangan antara eksplorasi dan eksploitasi pengetahuan yang diperoleh tentang struktur ruang masalah. Kita telah melihat bahwa hasil pembelajaran (kemampuan untuk membantu agen menemukan jalur pendek menuju tujuan) telah meningkat, tetapi menarik juga untuk mengamati perilaku rata-rata panjang jalur selama proses pembelajaran:

<img src="../../../../translated_images/id/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Hasil pembelajaran dapat dirangkum sebagai berikut:

- **Rata-rata panjang jalur meningkat**. Yang kita lihat di sini adalah bahwa pada awalnya, rata-rata panjang jalur meningkat. Hal ini mungkin terjadi karena ketika kita belum mengetahui apa pun tentang lingkungan, kita cenderung terjebak dalam keadaan buruk, seperti air atau serigala. Seiring bertambahnya pengetahuan dan mulai digunakannya pengetahuan tersebut, kita dapat menjelajahi lingkungan lebih lama, tetapi kita masih belum tahu dengan baik di mana letak apel.

- **Panjang jalur berkurang seiring bertambahnya pengetahuan**. Setelah kita belajar cukup banyak, agen lebih mudah mencapai tujuan, dan panjang jalur mulai berkurang. Namun, kita masih tetap melakukan eksplorasi, sehingga kita sering menyimpang dari jalur terbaik dan menjelajahi pilihan baru, yang membuat jalur menjadi lebih panjang daripada jalur optimal.

- **Panjang meningkat secara tiba-tiba**. Yang juga kita amati pada grafik ini adalah bahwa pada suatu titik, panjang jalur meningkat secara tiba-tiba. Ini menunjukkan sifat stokastik proses tersebut, serta kemungkinan bahwa pada suatu titik kita dapat "merusak" koefisien Q-Table dengan menimpanya menggunakan nilai-nilai baru. Idealnya, hal ini diminimalkan dengan menurunkan laju pembelajaran (misalnya, menjelang akhir pelatihan, kita hanya menyesuaikan nilai-nilai Q-Table dengan nilai yang kecil).

Secara keseluruhan, penting untuk diingat bahwa keberhasilan dan kualitas proses pembelajaran sangat bergantung pada parameter seperti laju pembelajaran, peluruhan laju pembelajaran, dan faktor diskonto. Parameter-parameter ini sering disebut **hiperparameter**, untuk membedakannya dari **parameter**, yang kita optimalkan selama pelatihan (misalnya, koefisien Q-Table). Proses untuk menemukan nilai hiperparameter terbaik disebut **optimasi hiperparameter**, dan layak dibahas dalam topik tersendiri.

## [Kuis pascakelas](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Tugas 
[Dunia yang Lebih Realistis](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->