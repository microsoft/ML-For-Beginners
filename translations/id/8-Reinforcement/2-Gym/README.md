# Seluncur CartPole

Masalah yang kita selesaikan pada pelajaran sebelumnya mungkin tampak seperti masalah mainan, yang tidak benar-benar berlaku untuk skenario dunia nyata. Bukan demikian, karena banyak masalah dunia nyata juga memiliki skenario serupa—termasuk bermain catur atau Go. Masalah-masalah itu serupa karena kita juga memiliki papan dengan aturan tertentu dan **keadaan diskret**.

## [Kuis prapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Pendahuluan

Dalam pelajaran ini, kita akan menerapkan prinsip Q-Learning yang sama pada masalah dengan **keadaan kontinu**, yaitu keadaan yang dinyatakan dengan satu atau beberapa bilangan riil. Kita akan menangani masalah berikut:

> **Masalah**: Jika Peter ingin melarikan diri dari serigala, ia harus bisa bergerak lebih cepat. Kita akan melihat bagaimana Peter bisa belajar berseluncur, khususnya menjaga keseimbangan, menggunakan Q-Learning.

![Pelarian besar!](../../../../translated_images/id/escape.18862db9930337e3.webp)

> Peter dan teman-temannya berkreasi untuk melarikan diri dari serigala! Gambar oleh [Jen Looper](https://twitter.com/jenlooper)

Kita akan menggunakan versi sederhana dari masalah menjaga keseimbangan yang dikenal sebagai masalah **CartPole** . Dalam dunia cartpole, terdapat penggeser horizontal yang dapat bergerak ke kiri atau ke kanan, dan tujuannya adalah menyeimbangkan tiang vertikal di atas penggeser tersebut.

<img alt="a cartpole" src="../../../../translated_images/id/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Prasyarat

Dalam pelajaran ini, kita akan menggunakan **Gymnasium** (penerus OpenAI Gym lama yang kini dikelola) untuk menyimulasikan berbagai **lingkungan**. Anda dapat menjalankan kode pelajaran ini secara lokal (misalnya, dari Visual Studio Code atau Jupyter Notebook), yang dalam hal ini membuat lingkungan dengan `render_mode="human"` akan membuka simulasi di jendela baru. Saat menjalankannya di lingkungan tanpa antarmuka grafis atau di cloud, hilangkan `render_mode` selama pelatihan atau gunakan `render_mode="rgb_array"` untuk merekam bingkai sebagai gambar.

## Gymnasium

Pada pelajaran sebelumnya, aturan permainan dan keadaan ditentukan oleh `Board` kelas yang kita definisikan sendiri. Di sini kita akan menggunakan sebuah **lingkungan simulasi**, yang akan menyimulasikan fisika di balik tiang penyeimbang. Salah satu pustaka simulasi paling populer untuk melatih algoritme pembelajaran penguatan adalah [Gymnasium](https://gymnasium.farama.org/), yang dikelola oleh [Farama Foundation](https://farama.org/). Dengan Gymnasium, kita dapat membuat berbagai **lingkungan**, dari masalah kendali klasik seperti CartPole hingga permainan Atari.

> **Catatan**: Anda dapat menjelajahi lingkungan kendali klasik lainnya di [dokumentasi Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Pertama, mari instal Gymnasium (termasuk `classic-control` ekstra untuk rendering CartPole) dan impor pustaka yang diperlukan (blok kode 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Latihan - inisialisasi lingkungan cartpole

Untuk menangani masalah keseimbangan cartpole, kita perlu menginisialisasi lingkungan yang sesuai. Setiap lingkungan memiliki:

- **Ruang observasi** yang menentukan struktur informasi yang kita terima dari lingkungan. Untuk masalah cartpole, kita menerima posisi tiang, kecepatan, dan beberapa nilai lainnya.

- **Ruang aksi** yang menentukan aksi yang mungkin dilakukan. Dalam kasus kita, ruang aksinya diskret dan terdiri dari dua aksi: **kiri** dan **kanan**. (blok kode 2)

1. Untuk menginisialisasi lingkungan dengan jendela tampilan lokal, berikan `render_mode="human"` ke `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Untuk melihat cara kerja lingkungan, mari jalankan simulasi singkat selama 100 langkah. Pada setiap langkah, kita memberikan salah satu aksi yang akan dilakukan—dalam simulasi ini, kita hanya memilih aksi secara acak dari `action_space`. 

1. Jalankan kode di bawah ini dan lihat hasilnya. Karena lingkungan dibuat dengan `render_mode="human"`, Gymnasium merender setiap langkah secara otomatis—kita tidak perlu memanggil `env.render()` secara manual. Atur ulang lingkungan setiap kali sebuah episode berakhir (`terminated or truncated`).

    ✅ Ingat, sebaiknya jalankan kode ini pada instalasi Python lokal! (blok kode 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Anda akan melihat sesuatu yang mirip dengan gambar ini:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Selama simulasi, kita perlu mendapatkan observasi untuk menentukan tindakan. Di Gymnasium, `reset()` mengembalikan `(observation, info)`, dan `step()` mengembalikan lima nilai: observasi saat ini, reward, sebuah `terminated` bendera (tiang terjatuh atau kereta keluar dari batas), sebuah `truncated` bendera (episode mencapai batas langkah maksimum), dan sebuah `info` kamus. Episode berakhir jika salah satu dari `terminated` atau `truncated` bernilai `True`: (blok kode 4)

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        print(f"{obs} -> {rew}")

    env.close()
    ```

    Hasil yang terlihat pada keluaran notebook akan kurang lebih seperti ini:

    ```text
    [ 0.03403272 -0.24301182  0.02669811  0.2895829 ] -> 1.0
    [ 0.02917248 -0.04828055  0.03248977  0.00543839] -> 1.0
    [ 0.02820687  0.14636075  0.03259854 -0.27681916] -> 1.0
    [ 0.03113408  0.34100283  0.02706215 -0.55904489] -> 1.0
    [ 0.03795414  0.53573468  0.01588125 -0.84308041] -> 1.0
    ...
    [ 0.17299878  0.15868546 -0.20754175 -0.55975453] -> 1.0
    [ 0.17617249  0.35602306 -0.21873684 -0.90998894] -> 1.0
    ```

    Vektor observasi yang dikembalikan pada setiap langkah simulasi berisi nilai-nilai berikut:
    - Posisi kereta
    - Kecepatan kereta
    - Sudut tiang
    - Laju rotasi tiang

1. Dapatkan nilai minimum dan maksimum angka-angka tersebut: (blok kode 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Anda mungkin juga memperhatikan bahwa nilai reward pada setiap langkah simulasi selalu 1. Ini karena tujuan kita adalah bertahan selama mungkin, yaitu menjaga tiang tetap cukup tegak selama mungkin.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Diskretisasi keadaan

Dalam Q-Learning, kita perlu membuat Q-Table yang menentukan tindakan pada setiap keadaan. Agar dapat melakukannya, keadaan harus **diskret**, lebih tepatnya, keadaan harus berisi sejumlah nilai diskret yang terbatas. Jadi, kita perlu **mendiskretisasi** observasi kita, dengan memetakannya ke sekumpulan keadaan yang jumlahnya terbatas.

Ada beberapa cara untuk melakukannya:

- **Bagi menjadi bin**. Jika kita mengetahui rentang suatu nilai, kita dapat membagi rentang tersebut menjadi sejumlah **bin**, lalu mengganti nilai tersebut dengan nomor bin tempat nilai itu berada. Ini dapat dilakukan menggunakan metode numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . Dalam kasus ini, kita akan mengetahui dengan pasti ukuran keadaan, karena ukurannya bergantung pada jumlah bin yang kita pilih untuk diskretisasi.
  
✅ Kita dapat menggunakan interpolasi linear untuk memetakan nilai ke suatu rentang terbatas (misalnya, dari -20 hingga 20), lalu mengubah angka menjadi bilangan bulat dengan pembulatan. Cara ini memberi kita kendali yang lebih kecil atas ukuran keadaan, terutama jika kita tidak mengetahui rentang nilai masukan secara pasti. Misalnya, dalam kasus kita, 2 dari 4 nilai tidak memiliki batas atas/maupun batas bawah, sehingga jumlah keadaannya bisa tak terbatas.

Dalam contoh kita, kita akan menggunakan pendekatan kedua. Seperti yang mungkin Anda perhatikan nanti, meskipun tidak memiliki batas atas/maupun bawah yang ditentukan, nilai-nilai tersebut jarang berada di luar rentang terbatas tertentu. Karena itu, keadaan dengan nilai ekstrem akan sangat jarang terjadi.

1. Berikut fungsi yang mengambil observasi dari model kita dan menghasilkan tuple berisi 4 nilai bilangan bulat: (blok kode 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Mari kita coba juga metode diskretisasi lain menggunakan bin: (blok kode 7)

    ```python
    def create_bins(i, num):
        return np.arange(num + 1) * (i[1] - i[0]) / num + i[0]

    print("Sample bins for interval (-5,5) with 10 bins\n", create_bins((-5, 5), 10))

    ints = [(-5, 5), (-2, 2), (-0.5, 0.5), (-2, 2)]  # intervals of values for each parameter
    nbins = [20, 20, 10, 10]  # number of bins for each parameter
    bins = [create_bins(ints[i], nbins[i]) for i in range(4)]

    def discretize_bins(x):
        return tuple(int(np.digitize(x[i], bins[i])) for i in range(4))
    ```

1. Sekarang mari jalankan simulasi singkat dan amati nilai lingkungan diskret tersebut. Silakan coba keduanya, `discretize` dan `discretize_bins` lihat apakah ada perbedaan.

    ✅ discretize_bins mengembalikan nomor bin, yang dimulai dari 0. Jadi, untuk nilai variabel masukan di sekitar 0, fungsi ini mengembalikan nomor dari bagian tengah rentang (10). Dalam discretize, kita tidak membatasi rentang nilai keluaran, sehingga nilainya boleh negatif. Dengan demikian, nilai keadaan tidak digeser dan 0 tetap bersesuaian dengan 0. (blok kode 8)

    ```python
    env = gym.make("CartPole-v1")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        # print(discretize_bins(obs))
        print(discretize(obs))

    env.close()
    ```

    ✅ Karena kita tidak menyertakan `render_mode`, simulasi ini berjalan tanpa antarmuka grafis di latar belakang tanpa membuka jendela, sehingga jauh lebih cepat. Berikan `render_mode="human"` ke `gym.make` jika Anda ingin melihatnya berjalan. Kita akan menggunakan mode tanpa antarmuka grafis ini selama loop pelatihan Q-Learning.

## Struktur Q-Table

Pada pelajaran sebelumnya, keadaan berupa pasangan sederhana angka dari 0 hingga 8. Karena itu, Q-Table mudah direpresentasikan sebagai tensor numpy dengan bentuk 8x8x2. Jika kita menggunakan diskretisasi bin, ukuran vektor keadaan juga diketahui, sehingga kita dapat menggunakan pendekatan yang sama dan merepresentasikan keadaan sebagai larik berbentuk 20x20x10x10x2 (di sini, 2 adalah dimensi ruang aksi, dan dimensi pertama menunjukkan jumlah bin yang kita pilih untuk setiap parameter dalam ruang observasi).

Namun, terkadang dimensi pasti ruang observasi tidak diketahui. Dalam kasus fungsi `discretize` , kita mungkin tidak pernah yakin bahwa keadaan kita tetap berada dalam batas tertentu, karena beberapa nilai asal tidak memiliki batas. Jadi, kita akan menggunakan pendekatan yang sedikit berbeda dan merepresentasikan Q-Table sebagai kamus. 

1. Gunakan pasangan *(state,action)* sebagai kunci kamus, dan nilainya akan bersesuaian dengan nilai entri Q-Table. (blok kode 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Di sini kita juga mendefinisikan fungsi `qvalues()`, yang mengembalikan daftar nilai Q-Table untuk keadaan tertentu, mencakup semua aksi yang mungkin. Jika entri tidak ada dalam Q-Table, kita akan mengembalikan 0 sebagai nilai default.

## Mari mulai Q-Learning

Sekarang kita siap mengajari Peter menjaga keseimbangan!!

1. Pertama, mari tentukan beberapa hiperparameter: (blok kode 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Di sini, `alpha` adalah **laju pembelajaran** yang menentukan sejauh mana kita perlu menyesuaikan nilai Q-Table saat ini pada setiap langkah. Pada pelajaran sebelumnya, kita memulai dengan 1, lalu mengurangi `alpha` menjadi nilai yang lebih rendah selama pelatihan. Dalam contoh ini, kita akan mempertahankannya tetap konstan demi kesederhanaan. Anda dapat bereksperimen dengan menyesuaikan nilai `alpha` nanti.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Meningkatkan algoritme

Kita juga dapat melakukan dua peningkatan pada algoritme dari pelajaran sebelumnya:

- **Menghitung reward kumulatif rata-rata**, selama sejumlah simulasi. Kita akan mencetak progres setiap 5000 episode dan menghitung rata-rata reward kumulatif untuk setiap jendela 5000 episode. Di Gymnasium, `CartPole-v1`episode dapat berlangsung hingga 500 langkah, dan ambang reward yang terdaftar adalah **475**.
  
- **Menghitung hasil kumulatif rata-rata maksimum**, `Qmax`, lalu menyimpan salinan Q-Table yang bersesuaian dengan hasil tersebut (`Qbest`). Saat menjalankan pelatihan, Anda akan melihat bahwa terkadang hasil kumulatif rata-rata mulai menurun. Kita ingin mempertahankan nilai Q-Table yang bersesuaian dengan model terbaik yang ditemukan selama pelatihan.

1. Kumpulkan semua reward kumulatif dari setiap simulasi dalam `rewards` vektor untuk diplot nanti. (blok kode 11)

    ```python
    def probs(v, eps=1e-4):
        v = v - v.min() + eps
        v = v / v.sum()
        return v

    env = gym.make("CartPole-v1")
    Qmax = 0
    Qbest = {}
    cum_rewards = []
    rewards = []

    for epoch in range(100000):
        obs, info = env.reset()
        terminated = False
        truncated = False
        cum_reward = 0

        # == do the simulation ==
        while not (terminated or truncated):
            s = discretize(obs)
            if random.random() < epsilon:
                # exploitation - choose an action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions, weights=v)[0]
            else:
                # exploration - choose a random action
                a = random.choice(actions)

            obs, rew, terminated, truncated, info = env.step(a)
            cum_reward += rew
            ns = discretize(obs)
            future_q = 0 if terminated else max(qvalues(ns))
            Q[(s, a)] = (1 - alpha) * Q.get((s, a), 0) + alpha * (rew + gamma * future_q)

        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)

        # == Periodically print results and calculate average reward ==
        if (epoch + 1) % 5000 == 0:
            avg_reward = np.mean(cum_rewards)
            print(f"{epoch + 1}: {avg_reward:.2f}, alpha={alpha}, epsilon={epsilon}")
            if avg_reward > Qmax:
                Qmax = avg_reward
                Qbest = Q.copy()
            cum_rewards = []

    env.close()
    ```

Hal-hal yang mungkin Anda perhatikan dari hasil tersebut:

- **Membandingkan rata-rata pelatihan dengan ambang batas**. Selama pelatihan, kita masih melakukan eksplorasi secara acak (`1 - epsilon` sepanjang waktu) dan menghitung rata-rata dari 5000 episode. Karena itu, rata-rata pelatihan bisa lebih rendah daripada hasil evaluasi kebijakan yang telah dipelajari secara greedy. Untuk memeriksa apakah kebijakan mencapai `CartPole-v1`ambang reward Gymnasium sebesar **475** (dari maksimum 500 langkah), evaluasi `Qbest` selama 100 episode independen tanpa eksplorasi.
  
- **Reward mulai menurun**. Terkadang reward mulai menurun, yang berarti kita dapat "merusak" nilai-nilai yang sudah dipelajari dalam Q-Table dengan nilai yang membuat situasi menjadi lebih buruk.

Pengamatan ini terlihat lebih jelas jika kita memplot progres pelatihan.

## Memplot Progres Pelatihan

Selama pelatihan, kita mengumpulkan nilai reward kumulatif pada setiap iterasi ke dalam `rewards` vektor. Berikut tampilannya saat diplot terhadap nomor iterasi:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![progres mentah](../../../../translated_images/id/train_progress_raw.2adfdf2daea09c59.webp)

Dari grafik ini, kita tidak dapat mengetahui apa pun, karena sifat proses pelatihan stokastik membuat durasi sesi pelatihan sangat bervariasi. Agar grafik ini lebih bermakna, kita dapat menghitung **rata-rata bergerak** selama serangkaian eksperimen, misalnya 100. Ini dapat dilakukan dengan mudah menggunakan `np.convolve`: (blok kode 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![progres pelatihan](../../../../translated_images/id/train_progress_runav.c71694a8fa9ab359.webp)

## Memvariasikan hiperparameter

Agar pembelajaran lebih stabil, sebaiknya kita menyesuaikan beberapa hiperparameter selama pelatihan. Khususnya:

- **Untuk laju pembelajaran**, `alpha`, kita dapat memulai dengan nilai yang mendekati 1, lalu terus menurunkan parameter tersebut. Seiring waktu, kita akan memperoleh nilai probabilitas yang baik di Q-Table, sehingga kita sebaiknya menyesuaikannya sedikit demi sedikit, bukan menimpanya sepenuhnya dengan nilai baru.

- **Tingkatkan epsilon**. Kita mungkin ingin meningkatkan `epsilon` secara perlahan, agar lebih sedikit melakukan eksplorasi dan lebih banyak melakukan eksploitasi. Mungkin sebaiknya kita memulai dengan nilai `epsilon`yang lebih rendah, lalu menaikkannya hingga hampir 1.

> **Tugas 1**: Coba berbagai nilai hiperparameter dan lihat apakah Anda dapat memperoleh reward kumulatif yang lebih tinggi. Seberapa dekat Anda bisa mencapai `CartPole-v1` ambang reward 475 (maks. 500)?

> **Tugas 2**: Evaluasi kebijakan yang telah Anda latih (`Qbest`) selama 100 episode independen (dengan eksplorasi dinonaktifkan) dan periksa apakah reward rata-ratanya mencapai `CartPole-v1` ambang 475!

## Melihat hasilnya secara langsung

Akan menarik untuk melihat perilaku model yang telah dilatih. Mari jalankan simulasi dan ikuti strategi pemilihan tindakan yang sama seperti saat pelatihan, dengan mengambil sampel berdasarkan distribusi probabilitas di Q-Table: (blok kode 13)

```python
env = gym.make("CartPole-v1", render_mode="human")
obs, info = env.reset()
terminated = False
truncated = False

while not (terminated or truncated):
    s = discretize(obs)
    v = probs(np.array(qvalues(s)))
    a = random.choices(actions, weights=v)[0]
    obs, _, terminated, truncated, info = env.step(a)

env.close()
```

Anda akan melihat sesuatu seperti ini:

![cart-pole yang seimbang](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Tantangan

> **Tugas 3**: Di sini, kita menggunakan salinan akhir Q-Table, yang mungkin bukan yang terbaik. Ingat bahwa kita telah menyimpan Q-Table dengan kinerja terbaik ke dalam `Qbest` variabel! Coba contoh yang sama dengan Q-Table berkinerja terbaik dengan menyalin `Qbest` ke `Q` dan lihat apakah Anda menyadari perbedaannya.

> **Tugas 4**: Di sini, kita tidak memilih tindakan terbaik pada setiap langkah, melainkan mengambil sampel berdasarkan distribusi probabilitas yang sesuai. Apakah akan lebih masuk akal jika kita selalu memilih tindakan terbaik, dengan nilai Q-Table tertinggi? Ini dapat dilakukan dengan menggunakan `np.argmax` fungsi untuk mengetahui nomor tindakan yang sesuai dengan nilai Q-Table tertinggi. Terapkan strategi ini dan lihat apakah keseimbangannya membaik.

## [Kuis setelah kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Tugas
[Latih Mountain Car](assignment.md)

## Kesimpulan

Kita telah mempelajari cara melatih agen agar memperoleh hasil yang baik hanya dengan memberinya fungsi reward yang menentukan keadaan permainan yang diinginkan, serta memberinya kesempatan untuk menjelajahi ruang pencarian secara cerdas. Kita telah berhasil menerapkan algoritme Q-Learning pada lingkungan diskret dan kontinu, tetapi dengan tindakan diskret.

Penting juga untuk mempelajari situasi ketika keadaan tindakan bersifat kontinu, dan ketika ruang observasi jauh lebih kompleks, seperti gambar dari layar permainan Atari. Dalam masalah seperti itu, kita sering perlu menggunakan teknik pembelajaran mesin yang lebih canggih, seperti jaringan saraf, agar dapat memperoleh hasil yang baik. Topik-topik yang lebih lanjut tersebut akan dibahas dalam kursus AI tingkat lanjut kami yang akan datang.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->