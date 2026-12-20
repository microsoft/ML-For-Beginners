# Luncur Ais CartPole

Masalah yang kita selesaikan dalam pelajaran sebelumnya mungkin kelihatan seperti masalah mainan, dan tidak benar-benar boleh digunakan dalam senario kehidupan sebenar. Namun, ini tidak benar kerana banyak masalah dunia sebenar turut berkongsi senario ini — termasuk bermain Catur atau Go. Masalah ini serupa kerana kita juga mempunyai papan dengan peraturan tertentu dan **keadaan diskret**.

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Pengenalan

Dalam pelajaran ini, kita akan menggunakan prinsip Q-Learning yang sama untuk menyelesaikan masalah dengan **keadaan selanjar**, iaitu keadaan yang diwakili oleh satu atau lebih nombor nyata. Kita akan menangani masalah berikut:

> **Masalah**: Jika Peter mahu melarikan diri daripada serigala, dia perlu bergerak dengan lebih pantas. Kita akan melihat cara Peter belajar meluncur, khususnya mengekalkan keseimbangan, menggunakan Q-Learning.

![Pelarian hebat!](../../../../translated_images/ms/escape.18862db9930337e3.webp)

> Peter dan rakan-rakannya mendapat idea kreatif untuk melarikan diri daripada serigala! Imej oleh [Jen Looper](https://twitter.com/jenlooper)

Kita akan menggunakan versi ringkas bagi masalah mengimbangkan yang dikenali sebagai masalah **CartPole** . Dalam dunia cartpole, terdapat gelangsar mendatar yang boleh bergerak ke kiri atau kanan, dan matlamatnya adalah untuk mengimbangkan tiang menegak di atas gelangsar itu.

<img alt="a cartpole" src="../../../../translated_images/ms/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Prasyarat

Dalam pelajaran ini, kita akan menggunakan **Gymnasium** (pengganti OpenAI Gym lama yang diselenggarakan) untuk mensimulasikan pelbagai **persekitaran**. Anda boleh menjalankan kod pelajaran ini secara setempat (contohnya, menggunakan Visual Studio Code atau Jupyter Notebook), dan dalam keadaan ini, mencipta persekitaran dengan `render_mode="human"` akan membuka simulasi dalam tetingkap baharu. Apabila menjalankannya dalam persekitaran tanpa paparan atau persekitaran awan, abaikan `render_mode` semasa latihan atau gunakan `render_mode="rgb_array"` untuk menangkap bingkai sebagai imej.

## Gymnasium

Dalam pelajaran sebelumnya, peraturan permainan dan keadaan ditentukan oleh `Board` kelas yang kita takrifkan sendiri. Di sini kita akan menggunakan persekitaran simulasi khas **persekitaran simulasi**, yang akan mensimulasikan fizik di sebalik tiang yang diimbangkan. Salah satu pustaka simulasi yang paling popular untuk melatih algoritma pembelajaran pengukuhan ialah [Gymnasium](https://gymnasium.farama.org/), yang diselenggarakan oleh [Farama Foundation](https://farama.org/). Dengan menggunakan Gymnasium, kita boleh mencipta pelbagai **persekitaran**, daripada masalah kawalan klasik seperti CartPole hingga permainan Atari.

> **Nota**: Anda boleh meneroka persekitaran kawalan klasik yang lain dalam [dokumentasi Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Mula-mula, mari pasang Gymnasium (termasuk `classic-control` tambahan untuk pemaparan CartPole) dan import pustaka yang diperlukan (blok kod 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Latihan - memulakan persekitaran cartpole

Untuk menangani masalah mengimbangkan cartpole, kita perlu memulakan persekitaran yang berkaitan. Setiap persekitaran mempunyai:

- **Ruang pemerhatian** yang mentakrifkan struktur maklumat yang kita terima daripada persekitaran. Bagi masalah cartpole, kita menerima kedudukan tiang, halaju dan beberapa nilai lain.

- **Ruang tindakan** yang mentakrifkan tindakan yang boleh dilakukan. Dalam kes kita, ruang tindakan adalah diskret dan terdiri daripada dua tindakan — **kiri** dan **kanan**. (blok kod 2)

1. Untuk memulakan persekitaran dengan tetingkap paparan setempat, berikan `render_mode="human"` kepada `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Untuk melihat cara persekitaran berfungsi, mari jalankan simulasi ringkas selama 100 langkah. Pada setiap langkah, kita memberikan satu tindakan untuk dilakukan — dalam simulasi ini, kita memilih tindakan secara rawak sahaja daripada `action_space`. 

1. Jalankan kod di bawah dan lihat hasilnya. Oleh sebab persekitaran dicipta dengan `render_mode="human"`, Gymnasium memaparkan setiap langkah secara automatik — anda tidak perlu memanggil `env.render()` secara manual. Tetapkan semula persekitaran setiap kali episod berakhir (`terminated or truncated`).

    ✅ Perlu diingat bahawa kod ini sebaik-baiknya dijalankan pada pemasangan Python setempat! (blok kod 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Anda sepatutnya melihat sesuatu yang serupa dengan imej ini:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Semasa simulasi, kita perlu mendapatkan pemerhatian untuk menentukan tindakan. Dalam Gymnasium, `reset()` memulangkan `(observation, info)`manakala `step()` memulangkan lima nilai: pemerhatian semasa, ganjaran, `terminated` bendera (tiang jatuh atau troli keluar daripada sempadan), satu `truncated` bendera (episod mencapai had langkah maksimum)dan sebuah `info` kamus. Episod berakhir apabila salah satu daripada `terminated` atau `truncated` bernilai `True`: (blok kod 4)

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

    Anda akan melihat sesuatu seperti ini dalam output buku nota:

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

    Vektor pemerhatian yang dipulangkan pada setiap langkah simulasi mengandungi nilai berikut:
    - Kedudukan troli
    - Halaju troli
    - Sudut tiang
    - Kadar putaran tiang

1. Dapatkan nilai minimum dan maksimum bagi nombor tersebut: (blok kod 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Anda mungkin juga mendapati bahawa nilai ganjaran pada setiap langkah simulasi sentiasa 1. Ini kerana matlamat kita adalah untuk bertahan selama mungkin, iaitu mengekalkan tiang dalam kedudukan yang agak menegak untuk tempoh yang paling lama.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Pendiskretan keadaan

Dalam Q-Learning, kita perlu membina Q-Table yang menentukan tindakan bagi setiap keadaan. Untuk berbuat demikian, keadaan mestilah **diskret**, lebih tepat lagi, keadaan itu perlu mengandungi bilangan nilai diskret yang terhingga. Oleh itu, kita perlu **mendiskretkan** pemerhatian kita dengan memetakannya kepada set keadaan yang terhingga.

Terdapat beberapa cara untuk melakukannya:

- **Bahagikan kepada tong**. Jika kita mengetahui julat sesuatu nilai, kita boleh membahagikan julat itu kepada beberapa **tong**, dan menggantikan nilai tersebut dengan nombor tong yang mengandunginya. Ini boleh dilakukan menggunakan kaedah numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . Dalam kes ini, kita akan mengetahui saiz keadaan dengan tepat kerana saiznya bergantung pada bilangan tong yang dipilih untuk pendiskretan.
  
✅ Kita boleh menggunakan interpolasi linear untuk membawa nilai kepada suatu julat terhingga (misalnya, daripada -20 hingga 20), kemudian menukarkan nombor kepada integer dengan membundarkannya. Cara ini memberi kita sedikit kurang kawalan terhadap saiz keadaan, khususnya jika kita tidak mengetahui julat tepat nilai input. Contohnya, dalam kes kita, 2 daripada 4 nilai tidak mempunyai had atas/atau bawah bagi nilainya, yang mungkin menghasilkan bilangan keadaan yang tidak terhingga.

Dalam contoh kita, kita akan menggunakan pendekatan kedua. Seperti yang mungkin anda perhatikan kemudian, walaupun tiada had atas/atau bawah yang ditakrifkan, nilai tersebut jarang berada di luar julat terhingga tertentu. Oleh itu, keadaan dengan nilai ekstrem sangat jarang berlaku.

1. Berikut ialah fungsi yang akan mengambil pemerhatian daripada model kita dan menghasilkan tupel yang mengandungi 4 nilai integer: (blok kod 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Mari kita teroka juga kaedah pendiskretan lain menggunakan tong: (blok kod 7)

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

1. Sekarang mari jalankan simulasi ringkas dan perhatikan nilai persekitaran diskret tersebut. Cubalah kedua-dua `discretize` dan `discretize_bins` untuk melihat sama ada terdapat perbezaan.

    ✅ discretize_bins memulangkan nombor tong, yang bermula daripada 0. Oleh itu, bagi nilai pemboleh ubah input sekitar 0, fungsi ini memulangkan nombor dari bahagian tengah julat (10). Dalam discretize, kita tidak mengambil kira julat nilai output dan membenarkan nilai negatif. Oleh itu, nilai keadaan tidak dialihkan dan 0 sepadan dengan 0. (blok kod 8)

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

    ✅ Oleh sebab kita mengabaikan `render_mode`, simulasi ini berjalan tanpa paparan di latar belakang tanpa membuka tetingkap, maka ia jauh lebih pantas. Berikan `render_mode="human"` kepada `gym.make` jika anda mahu melihatnya berjalan. Kita akan menggunakan mod tanpa paparan ini semasa gelung latihan Q-Learning.

## Struktur Q-Table

Dalam pelajaran sebelumnya, keadaan ialah pasangan nombor ringkas daripada 0 hingga 8. Oleh itu, Q-Table mudah diwakili oleh tensor numpy berbentuk 8x8x2. Jika kita menggunakan pendiskretan bertong, saiz vektor keadaan kita juga diketahui, maka kita boleh menggunakan pendekatan yang sama dan mewakili keadaan dengan tatasusunan berbentuk 20x20x10x10x2 (di sini, 2 ialah dimensi ruang tindakan, manakala dimensi pertama sepadan dengan bilangan tong yang kita pilih untuk setiap parameter dalam ruang pemerhatian).

Walau bagaimanapun, kadangkala dimensi tepat ruang pemerhatian tidak diketahui. Dalam kes fungsi `discretize` , kita mungkin tidak dapat memastikan bahawa keadaan kita kekal dalam had tertentu kerana sesetengah nilai asal tidak mempunyai batasan. Oleh itu, kita akan menggunakan pendekatan yang sedikit berbeza dan mewakili Q-Table dengan kamus. 

1. Gunakan pasangan *(keadaan,tindakan)* sebagai kunci kamus, dan nilainya sepadan dengan nilai entri Q-Table. (blok kod 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Di sini kita juga mentakrifkan fungsi `qvalues()`, yang memulangkan senarai nilai Q-Table bagi keadaan tertentu untuk semua tindakan yang boleh dilakukan. Jika entri itu tiada dalam Q-Table, kita akan memulangkan 0 sebagai nilai lalai.

## Mari mulakan Q-Learning

Kini kita bersedia untuk mengajar Peter mengimbangkan tiang!!

1. Mula-mula, tetapkan beberapa hiperparameter: (blok kod 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Di sini, `alpha` ialah **kadar pembelajaran** yang menentukan sejauh mana kita patut melaraskan nilai semasa Q-Table pada setiap langkah. Dalam pelajaran sebelumnya, kita bermula dengan 1, kemudian mengurangkan `alpha` kepada nilai yang lebih rendah semasa latihan. Dalam contoh ini, kita akan mengekalkannya malar demi kesederhanaan, dan anda boleh mencuba melaraskan nilai `alpha` kemudian.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Menambah baik algoritma

Kita juga boleh membuat dua penambahbaikan pada algoritma daripada pelajaran sebelumnya:

- **Kira purata ganjaran terkumpul**, bagi sejumlah simulasi. Kita akan mencetak kemajuan setiap 5000 episod dan mempuratakan ganjaran terkumpul bagi setiap tempoh 5000 episod. Dalam `CartPole-v1`Gymnasium, episod boleh berlangsung sehingga 500 langkah dan ambang ganjaran yang didaftarkan ialah **475**.
  
- **Kira purata maksimum hasil terkumpul**, `Qmax`, dan simpan salinan Q-Table yang sepadan dengan hasil tersebut (`Qbest`). Apabila menjalankan latihan, anda akan mendapati bahawa kadangkala purata hasil terkumpul mula menurun. Kita mahu mengekalkan nilai Q-Table yang sepadan dengan model terbaik yang diperhatikan semasa latihan.

1. Kumpulkan semua ganjaran terkumpul bagi setiap simulasi dalam `rewards` vektor untuk diplot kemudian. (blok kod 11)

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

Perkara yang mungkin anda perhatikan daripada hasil tersebut:

- **Membandingkan purata latihan dengan ambang**. Semasa latihan, kita masih meneroka secara rawak (`1 - epsilon` daripada jumlah masa) dan mempuratakan hasil bagi 5000 episod, maka purata latihan mungkin lebih rendah daripada penilaian dasar yang dipelajari secara tamak. Untuk menyemak sama ada dasar itu mencapai `CartPole-v1`ambang ganjaran Gymnasium sebanyak **475** (daripada maksimum 500 langkah), nilaikan `Qbest` merentas 100 episod bebas tanpa penerokaan.
  
- **Ganjaran mula menurun**. Kadangkala ganjaran mula menurun, yang bermaksud kita mungkin "memusnahkan" nilai yang telah dipelajari dalam Q-Table dengan nilai yang memburukkan keadaan.

Pemerhatian ini lebih jelas kelihatan apabila kita memplot kemajuan latihan.

## Memplot Kemajuan Latihan

Semasa latihan, kita telah mengumpulkan nilai ganjaran terkumpul bagi setiap lelaran ke dalam `rewards` vektor. Beginilah rupanya apabila kita memplotkannya berbanding nombor lelaran:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![kemajuan mentah](../../../../translated_images/ms/train_progress_raw.2adfdf2daea09c59.webp)

Daripada graf ini, kita tidak dapat mengetahui apa-apa kerana panjang sesi latihan sangat berbeza-beza disebabkan sifat proses latihan stokastik. Untuk memahami graf ini dengan lebih baik, kita boleh mengira **purata bergerak** merentasi satu siri eksperimen, katakan 100 eksperimen. Ini boleh dilakukan dengan mudah menggunakan `np.convolve`: (blok kod 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![kemajuan latihan](../../../../translated_images/ms/train_progress_runav.c71694a8fa9ab359.webp)

## Mengubah hiperparameter

Untuk menjadikan pembelajaran lebih stabil, kita boleh melaraskan beberapa hiperparameter semasa latihan. Khususnya:

- **Untuk kadar pembelajaran**, `alpha`, kita boleh bermula dengan nilai yang hampir kepada 1, kemudian terus mengurangkan parameter tersebut. Lama-kelamaan, kita akan memperoleh nilai kebarangkalian yang baik dalam Q-Table, jadi kita patut melaraskannya sedikit demi sedikit, bukannya menimpanya sepenuhnya dengan nilai baharu.

- **Tingkatkan epsilon**. Kita mungkin mahu meningkatkan `epsilon` secara beransur-ansur, supaya kita kurang meneroka dan lebih banyak mengeksploitasi. Mungkin lebih baik untuk bermula dengan nilai `epsilon`yang lebih rendah, kemudian meningkatkannya sehingga hampir 1.

> **Tugasan 1**: Cuba ubah nilai hiperparameter dan lihat sama ada anda boleh memperoleh ganjaran kumulatif yang lebih tinggi. Sejauh manakah anda boleh menghampiri `CartPole-v1` ambang ganjaran 475 (maksimum 500)?

> **Tugasan 2**: Nilai dasar terlatih anda (`Qbest`) merentasi 100 episod bebas (dengan penerokaan dimatikan) dan semak sama ada purata ganjaran mencapai `CartPole-v1` ambang 475!

## Melihat hasilnya dalam tindakan

Menarik juga untuk melihat sendiri tingkah laku model terlatih. Mari jalankan simulasi dan ikuti strategi pemilihan tindakan yang sama seperti semasa latihan, dengan membuat persampelan berdasarkan taburan kebarangkalian dalam Q-Table: (blok kod 13)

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

Anda sepatutnya melihat sesuatu seperti ini:

![cartpole pengimbang](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Cabaran

> **Tugasan 3**: Di sini, kita menggunakan salinan akhir Q-Table, yang mungkin bukan yang terbaik. Ingat bahawa kita telah menyimpan Q-Table yang berprestasi terbaik ke dalam `Qbest` pemboleh ubah! Cuba contoh yang sama menggunakan Q-Table berprestasi terbaik dengan menyalin `Qbest` ke dalam `Q` dan lihat sama ada anda menyedari perbezaannya.

> **Tugasan 4**: Di sini kita tidak memilih tindakan terbaik pada setiap langkah, sebaliknya membuat persampelan mengikut taburan kebarangkalian yang sepadan. Adakah lebih baik jika kita sentiasa memilih tindakan terbaik dengan nilai Q-Table tertinggi? Ini boleh dilakukan dengan menggunakan `np.argmax` fungsi untuk mencari nombor tindakan yang sepadan dengan nilai Q-Table tertinggi. Laksanakan strategi ini dan lihat sama ada ia meningkatkan kestabilan.

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Tugasan
[Latih Kereta Gunung](assignment.md)

## Kesimpulan

Kini kita telah mempelajari cara melatih ejen supaya mencapai hasil yang baik hanya dengan memberikan fungsi ganjaran yang mentakrifkan keadaan permainan yang dikehendaki, serta peluang untuk meneroka ruang carian secara bijak. Kita telah berjaya menggunakan algoritma Q-Learning dalam persekitaran diskret dan berterusan, tetapi dengan tindakan diskret.

Penting juga untuk mengkaji situasi apabila keadaan tindakan turut bersifat berterusan, dan apabila ruang pemerhatian jauh lebih kompleks, seperti imej daripada skrin permainan Atari. Dalam masalah sebegini, kita sering perlu menggunakan teknik pembelajaran mesin yang lebih berkuasa, seperti rangkaian neural, untuk memperoleh hasil yang baik. Topik yang lebih lanjutan ini akan dibincangkan dalam kursus AI lanjutan kami yang akan datang.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->