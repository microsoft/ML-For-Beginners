# Pengenalan kepada Pembelajaran Pengukuhan dan Q-Learning

![Ringkasan pembelajaran pengukuhan dalam pembelajaran mesin dalam bentuk nota lakaran](../../../../translated_images/ms/ml-reinforcement.94024374d63348db.webp)
> Nota lakaran oleh [Tomomi Imura](https://www.twitter.com/girlie_mac)

Pembelajaran pengukuhan melibatkan tiga konsep penting: ejen, beberapa keadaan dan set tindakan bagi setiap keadaan. Dengan melaksanakan sesuatu tindakan dalam keadaan tertentu, ejen akan menerima ganjaran. Bayangkan permainan komputer Super Mario sekali lagi. Anda ialah Mario, berada di suatu tahap permainan, berdiri di sebelah tebing. Terdapat syiling di atas anda. Anda sebagai Mario, dalam suatu tahap permainan, pada kedudukan tertentu ... itulah keadaan anda. Bergerak satu langkah ke kanan (ialah satu tindakan) akan menyebabkan anda terjatuh dari tebing, lalu memberikan skor angka yang rendah. Namun, menekan butang lompat akan membolehkan anda memperoleh mata dan terus hidup. Itulah hasil yang positif dan sepatutnya memberikan skor angka yang positif kepada anda.

Dengan menggunakan pembelajaran pengukuhan dan simulator (permainan), anda boleh mempelajari cara bermain untuk memaksimumkan ganjaran, iaitu terus hidup dan memperoleh sebanyak mungkin mata.

[![Pengenalan kepada Pembelajaran Pengukuhan](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Klik imej di atas untuk mendengar Dmitry membincangkan Pembelajaran Pengukuhan

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Prasyarat dan Persediaan

Dalam pelajaran ini, kita akan mencuba beberapa kod dalam Python. Anda sepatutnya dapat menjalankan kod Jupyter Notebook daripada pelajaran ini, sama ada pada komputer anda atau di suatu tempat dalam awan.

Anda boleh membuka [notebook pelajaran](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) dan mengikuti pelajaran ini untuk membina projek.

> **Nota:** Jika anda membuka kod ini daripada awan, anda juga perlu mendapatkan [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) fail yang digunakan dalam kod notebook. Letakkannya dalam direktori yang sama dengan notebook. Pastikan `numpy`, `matplotlib`, dan `opencv-python` telah dipasang (`pip install numpy matplotlib opencv-python`), kerana `rlboard.py` menggunakan OpenCV (`cv2`) untuk memaparkan papan.

## Pengenalan

Dalam pelajaran ini, kita akan meneroka dunia **[Peter dan Serigala](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, yang diinspirasikan oleh kisah dongeng muzikal karya seorang komposer Rusia, [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Kita akan menggunakan **Pembelajaran Pengukuhan** untuk membolehkan Peter meneroka persekitarannya, mengumpulkan epal yang lazat dan mengelak daripada bertemu serigala.

**Pembelajaran Pengukuhan** (RL) ialah teknik pembelajaran yang membolehkan kita mempelajari tingkah laku optimum bagi sesuatu **ejen** dalam sesuatu **persekitaran** melalui pelaksanaan banyak eksperimen. Ejen dalam persekitaran ini sepatutnya mempunyai **matlamat**, yang ditentukan oleh **fungsi ganjaran**.

## Persekitaran

Untuk memudahkan penerangan, anggap dunia Peter sebagai papan segi empat sama bersaiz `width` x `height`, seperti ini:

![Persekitaran Peter](../../../../translated_images/ms/environment.40ba3cb66256c93f.webp)

Setiap petak pada papan ini boleh berupa:

* **tanah**, tempat Peter dan makhluk lain boleh berjalan.
* **air**, yang sudah tentu tidak boleh dilalui.
* pokok **pokok** atau **rumput**, tempat untuk berehat.
* sebiji **epal**, yang melambangkan sesuatu yang Peter gembira untuk temui agar dapat mengisi perutnya.
* seekor **serigala**, yang berbahaya dan perlu dielakkan.

Terdapat modul Python yang berasingan, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), yang mengandungi kod untuk berinteraksi dengan persekitaran ini. Oleh sebab kod ini tidak penting untuk memahami konsep kita, kita akan mengimport modul tersebut dan menggunakannya untuk mencipta papan contoh (blok kod 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Kod ini sepatutnya memaparkan gambar persekitaran yang serupa dengan gambar di atas.

## Tindakan dan dasar

Dalam contoh kita, matlamat Peter ialah mencari epal sambil mengelakkan serigala dan halangan lain. Untuk melakukannya, dia pada asasnya boleh berjalan ke sana sini sehingga menemui epal.

Oleh itu, pada setiap kedudukan, dia boleh memilih salah satu tindakan berikut: atas, bawah, kiri dan kanan.

Kita akan mentakrifkan tindakan tersebut sebagai kamus dan memadankannya dengan pasangan perubahan koordinat yang sepadan. Contohnya, bergerak ke kanan (`R`) akan sepadan dengan pasangan `(1,0)`. (blok kod 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Kesimpulannya, strategi dan matlamat senario ini adalah seperti berikut:

- **Strategi**, ejen kita (Peter) ditakrifkan oleh sesuatu yang dipanggil **dasar**. Dasar ialah fungsi yang mengembalikan tindakan bagi sebarang keadaan. Dalam kes kita, keadaan masalah diwakili oleh papan, termasuk kedudukan semasa pemain.

- **Matlamat**, pembelajaran pengukuhan adalah untuk akhirnya mempelajari dasar yang baik, yang membolehkan kita menyelesaikan masalah dengan cekap. Namun, sebagai garis dasar, mari kita pertimbangkan dasar paling mudah yang dipanggil **pergerakan rawak**.

## Pergerakan rawak

Mari kita selesaikan masalah ini terlebih dahulu dengan melaksanakan strategi pergerakan rawak. Dengan pergerakan rawak, kita akan memilih tindakan seterusnya secara rawak daripada tindakan yang dibenarkan sehingga kita menemui epal (blok kod 3).

1. Laksanakan pergerakan rawak menggunakan kod di bawah:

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

    Panggilan kepada `walk` sepatutnya mengembalikan panjang laluan yang berkenaan, yang mungkin berbeza dari satu pelaksanaan ke pelaksanaan yang lain. 

1. Jalankan eksperimen pergerakan itu beberapa kali (katakan, 100 kali), dan paparkan statistik yang terhasil (blok kod 4):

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

    Perhatikan bahawa purata panjang laluan ialah sekitar 30–40 langkah, iaitu agak banyak memandangkan jarak purata ke epal terdekat ialah sekitar 5–6 langkah.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Fungsi ganjaran

Untuk menjadikan dasar kita lebih bijak, kita perlu memahami pergerakan yang "lebih baik" berbanding yang lain. Untuk melakukannya, kita perlu mentakrifkan matlamat kita.

Matlamat boleh ditakrifkan dari segi **fungsi ganjaran**, yang akan mengembalikan nilai skor bagi setiap keadaan. Semakin tinggi nilainya, semakin baik fungsi ganjaran itu. (blok kod 5)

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

Perkara menarik tentang fungsi ganjaran ialah dalam kebanyakan kes, *kita hanya diberikan ganjaran yang besar pada penghujung permainan*. Ini bermaksud algoritma kita perlu mengingati langkah "baik" yang membawa kepada ganjaran positif pada akhirnya, lalu meningkatkan kepentingannya. Begitu juga, semua pergerakan yang membawa kepada hasil buruk perlu dielakkan.

## Q-Learning

Algoritma yang akan kita bincangkan di sini dipanggil **Q-Learning**. Dalam algoritma ini, dasar ditakrifkan oleh fungsi (atau struktur data) yang dipanggil **Q-Table**. Ia merekodkan tahap "kebaikan" setiap tindakan dalam sesuatu keadaan.

Ia dipanggil Q-Table kerana biasanya lebih mudah untuk mewakilinya sebagai jadual atau tatasusunan berbilang dimensi. Oleh sebab papan kita mempunyai dimensi `width` x `height`, kita boleh mewakilkan Q-Table menggunakan tatasusunan numpy berbentuk `width` x `height` x `len(actions)`: (blok kod 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Perhatikan bahawa kita memulakan semua nilai Q-Table dengan nilai yang sama, iaitu 0.25 dalam kes kita. Ini sepadan dengan dasar "pergerakan rawak" kerana semua pergerakan dalam setiap keadaan sama baiknya. Kita boleh menghantar Q-Table kepada `plot` fungsi untuk memaparkan jadual pada papan: `m.plot(Q)`.

![Persekitaran Peter](../../../../translated_images/ms/env_init.04e8f26d2d60089e.webp)

Di tengah setiap petak terdapat "anak panah" yang menunjukkan arah pergerakan yang diutamakan. Oleh sebab semua arah sama nilainya, satu titik akan dipaparkan.

Sekarang kita perlu menjalankan simulasi, meneroka persekitaran dan mempelajari taburan nilai Q-Table yang lebih baik, yang akan membolehkan kita mencari laluan ke epal dengan lebih pantas.

## Inti pati Q-Learning: Persamaan Bellman

Sebaik sahaja kita mula bergerak, setiap tindakan akan mempunyai ganjaran yang sepadan, iaitu secara teori kita boleh memilih tindakan seterusnya berdasarkan ganjaran segera yang paling tinggi. Namun, dalam kebanyakan keadaan, pergerakan itu tidak akan mencapai matlamat kita untuk mendapatkan epal, maka kita tidak dapat menentukan serta-merta arah yang lebih baik.

> Ingat, hasil serta-merta bukanlah perkara yang penting; sebaliknya, hasil akhir yang kita peroleh pada penghujung simulasi itulah yang penting.

Untuk mengambil kira ganjaran tertangguh ini, kita perlu menggunakan prinsip **[pengaturcaraan dinamik](https://en.wikipedia.org/wiki/Dynamic_programming)**, yang membolehkan kita memikirkan masalah kita secara rekursif.

Andaikan kita kini berada dalam keadaan *s*, dan ingin bergerak ke keadaan seterusnya *s'*. Dengan berbuat demikian, kita akan menerima ganjaran segera *r(s,a)*, yang ditakrifkan oleh fungsi ganjaran, serta ganjaran masa hadapan. Jika kita mengandaikan bahawa Q-Table kita menggambarkan dengan tepat "daya tarikan" setiap tindakan, maka dalam keadaan *s'* kita akan memilih tindakan *a* yang sepadan dengan nilai maksimum bagi *Q(s',a')*. Oleh itu, ganjaran masa hadapan terbaik yang mungkin kita peroleh dalam keadaan *s* akan ditakrifkan sebagai `max`<sub>a'</sub>*Q(s',a')* (nilai maksimum di sini dikira merentas semua tindakan yang mungkin *a'* dalam keadaan *s'*).

Ini menghasilkan **rumus Bellman** untuk mengira nilai Q-Table dalam keadaan *s*, bagi tindakan *a*:

<img src="../../../../translated_images/ms/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Di sini γ ialah apa yang dipanggil **faktor diskaun** yang menentukan sejauh mana kita patut mengutamakan ganjaran semasa berbanding ganjaran masa hadapan, dan begitu juga sebaliknya.

## Algoritma Pembelajaran

Berdasarkan persamaan di atas, kini kita boleh menulis kod semu untuk algoritma pembelajaran kita:

* Mulakan Q-Table Q dengan nombor yang sama bagi semua keadaan dan tindakan
* Tetapkan kadar pembelajaran α ← 1
* Ulang simulasi berkali-kali
   1. Mulakan dari kedudukan rawak
   1. Ulang
        1. Pilih tindakan *a* dalam keadaan *s*
        2. Laksanakan tindakan dengan bergerak ke keadaan baharu *s'*
        3. Jika kita menemui keadaan tamat permainan, atau jumlah ganjaran terlalu kecil — hentikan simulasi  
        4. Kira ganjaran *r* dalam keadaan baharu
        5. Kemas kini Fungsi Q berdasarkan persamaan Bellman: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Kemas kini jumlah ganjaran dan kurangkan α.

## Eksploitasi berbanding penerokaan

Dalam algoritma di atas, kita tidak menyatakan dengan tepat cara memilih tindakan pada langkah 2.1. Jika kita memilih tindakan secara rawak, kita akan meneroka persekitaran secara **rawak** dan berkemungkinan besar juga kerap mati serta meneroka kawasan yang biasanya tidak akan kita kunjungi. Pendekatan alternatif ialah **mengeksploitasi** nilai Q-Table yang sudah kita ketahui, lalu memilih tindakan terbaik (yang mempunyai nilai Q-Table lebih tinggi) dalam keadaan *s*. Namun, hal ini akan menghalang kita daripada meneroka keadaan lain dan kita mungkin tidak akan menemui penyelesaian optimum.

Oleh itu, pendekatan terbaik ialah mengimbangi penerokaan dengan eksploitasi. Hal ini boleh dilakukan dengan memilih tindakan dalam keadaan *s* dengan kebarangkalian yang berkadar dengan nilai dalam Q-Table. Pada mulanya, apabila semua nilai Q-Table sama, tindakan yang dipilih adalah secara rawak. Namun, apabila kita semakin memahami persekitaran, kita akan lebih berkemungkinan mengikuti laluan optimum sambil membenarkan ejen memilih laluan yang belum diterokai sekali-sekala.

## Pelaksanaan Python

Kini kita bersedia untuk melaksanakan algoritma pembelajaran. Sebelum itu, kita juga memerlukan fungsi yang menukarkan nombor arbitrari dalam Q-Table kepada vektor kebarangkalian bagi tindakan yang sepadan.

1. Cipta fungsi `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Kita menambahkan beberapa `eps` pada vektor asal untuk mengelakkan pembahagian dengan 0 dalam keadaan awal, apabila semua komponen vektor adalah sama.

Jalankan algoritma pembelajaran melalui 5000 eksperimen, yang juga dipanggil **epoch**: (blok kod 8)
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

Selepas algoritma ini dilaksanakan, Q-Table sepatutnya dikemas kini dengan nilai yang menentukan daya tarikan tindakan yang berbeza pada setiap langkah. Kita boleh cuba menggambarkan Q-Table dengan memplotkan vektor dalam setiap petak yang menunjuk ke arah pergerakan yang dikehendaki. Untuk memudahkan penerangan, kita melukis bulatan kecil dan bukannya hujung anak panah.

<img src="../../../../translated_images/ms/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Menyemak dasar

Memandangkan Q-Table menyenaraikan “daya tarikan” setiap tindakan dalam setiap keadaan, kita boleh menggunakannya dengan mudah untuk menentukan navigasi yang cekap dalam dunia kita. Dalam kes yang paling mudah, kita boleh memilih tindakan yang sepadan dengan nilai Q-Table tertinggi: (blok kod 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Jika anda mencuba kod di atas beberapa kali, anda mungkin perasan bahawa kadangkala kod itu “tergantung”, dan anda perlu menekan butang STOP dalam buku nota untuk menghentikannya. Hal ini berlaku kerana mungkin terdapat keadaan apabila dua keadaan “menunjuk” antara satu sama lain dari segi Nilai-Q optimum, yang menyebabkan ejen terus bergerak antara keadaan tersebut tanpa henti.

## 🚀Cabaran

> **Tugasan 1:** Ubah suai `walk` fungsi untuk mengehadkan panjang maksimum laluan kepada bilangan langkah tertentu (katakan, 100), dan lihat kod di atas memulangkan nilai ini dari semasa ke semasa.

> **Tugasan 2:** Ubah suai `walk` fungsi supaya ia tidak kembali ke tempat yang pernah dikunjunginya sebelum ini. Ini akan menghalang `walk` daripada berulang tanpa henti, namun ejen itu masih boleh “terperangkap” di lokasi yang tidak dapat dilepasinya.

## Navigasi

Dasar navigasi yang lebih baik ialah dasar yang kita gunakan semasa latihan, yang menggabungkan eksploitasi dan penerokaan. Dalam dasar ini, kita akan memilih setiap tindakan dengan kebarangkalian tertentu yang berkadar dengan nilai dalam Q-Table. Strategi ini masih boleh menyebabkan ejen kembali ke kedudukan yang telah diterokainya, tetapi seperti yang dapat anda lihat daripada kod di bawah, strategi ini menghasilkan purata laluan yang sangat pendek ke lokasi yang dikehendaki (ingat bahawa `print_statistics` menjalankan simulasi sebanyak 100 kali): (blok kod 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Selepas menjalankan kod ini, anda sepatutnya mendapat purata panjang laluan yang jauh lebih pendek berbanding sebelum ini, iaitu dalam julat 3–6.

## Menyiasat proses pembelajaran

Seperti yang telah kami nyatakan, proses pembelajaran ialah keseimbangan antara penerokaan dengan penerokaan pengetahuan yang telah diperoleh tentang struktur ruang masalah. Kita telah melihat bahawa hasil pembelajaran (keupayaan membantu ejen mencari laluan pendek ke matlamat) telah bertambah baik, tetapi menarik juga untuk memerhatikan perubahan purata panjang laluan sepanjang proses pembelajaran:

<img src="../../../../translated_images/ms/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Hasil pembelajaran boleh diringkaskan seperti berikut:

- **Purata panjang laluan meningkat**. Apa yang kita lihat di sini ialah purata panjang laluan meningkat pada mulanya. Ini mungkin disebabkan oleh hakikat bahawa apabila kita belum mengetahui apa-apa tentang persekitaran, kita berkemungkinan terperangkap dalam keadaan yang buruk, seperti air atau serigala. Apabila kita semakin banyak belajar dan mula menggunakan pengetahuan ini, kita dapat meneroka persekitaran lebih lama, tetapi kita masih belum tahu dengan baik di mana epal berada.

- **Panjang laluan berkurang apabila kita semakin banyak belajar**. Setelah kita belajar secukupnya, ejen lebih mudah mencapai matlamat dan panjang laluan mula berkurang. Walau bagaimanapun, kita masih terbuka kepada penerokaan, jadi kita sering menyimpang daripada laluan terbaik dan meneroka pilihan baharu, lalu menjadikan laluan lebih panjang daripada yang optimum.

- **Panjang meningkat secara mendadak**. Apa yang turut kita perhatikan pada graf ini ialah panjang laluan meningkat secara mendadak pada suatu ketika. Ini menunjukkan sifat stokastik proses tersebut, dan bahawa pada suatu ketika kita boleh “merosakkan” pekali Q-Table dengan menggantikannya menggunakan nilai baharu. Keadaan ini sebaik-baiknya dikurangkan dengan menurunkan kadar pembelajaran (contohnya, menjelang akhir latihan, kita hanya melaraskan nilai Q-Table dengan nilai yang kecil).

Secara keseluruhan, penting untuk diingat bahawa kejayaan dan kualiti proses pembelajaran sangat bergantung pada parameter seperti kadar pembelajaran, pereputan kadar pembelajaran dan faktor diskaun. Parameter ini sering disebut **hiperparameter**, untuk membezakannya daripada **parameter**, yang kita optimumkan semasa latihan (contohnya, pekali Q-Table). Proses mencari nilai hiperparameter yang terbaik disebut **pengoptimuman hiperparameter**, dan wajar dibincangkan sebagai topik yang berasingan.

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Tugasan 
[Dunia yang Lebih Realistik](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->