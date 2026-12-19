# CartPole ile Buz Pateni

Önceki derste çözdüğümüz problem, gerçek yaşam senaryolarında pek uygulanabilir olmayan bir oyuncak problem gibi görünebilir. Ancak durum böyle değil; çünkü satranç veya Go oynamak da dahil olmak üzere birçok gerçek dünya problemi benzer özellikler taşır. Benzer olmalarının nedeni, belirli kuralları olan bir tahtaya ve bir **ayrık duruma**.

## [Ders öncesi sınav](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Giriş

Bu derste, Q-Learning'in aynı ilkelerini **sürekli durum**, içeren bir probleme uygulayacağız; yani durum, bir veya daha fazla gerçek sayı ile ifade edilir. Şu problemi ele alacağız:

> **Problem**: Peter kurttan kaçmak istiyorsa daha hızlı hareket edebilmesi gerekir. Q-Learning kullanarak Peter'ın nasıl paten kaymayı ve özellikle dengesini korumayı öğrenebileceğini göreceğiz.

![Büyük kaçış!](../../../../translated_images/tr/escape.18862db9930337e3.webp)

> Peter ve arkadaşları kurttan kaçmak için yaratıcı çözümler buluyor! Görselin sahibi [Jen Looper](https://twitter.com/jenlooper)

Denge kurmanın basitleştirilmiş bir biçimini kullanacağız; bu problem **CartPole** olarak bilinir. Cartpole dünyasında, sağa veya sola hareket edebilen yatay bir kızak bulunur ve amaç, kızağın üzerindeki dikey bir çubuğu dengede tutmaktır.

<img alt="a cartpole" src="../../../../translated_images/tr/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Ön koşullar

Bu derste, **Gymnasium'ı** (eski OpenAI Gym'in bakımı sürdürülen devamı olan) farklı **ortamları**. Bu dersin kodunu yerel olarak çalıştırabilirsiniz (ör. Visual Studio Code veya Jupyter Notebook'ta); bu durumda `render_mode="human"` bir ortam oluşturmak simülasyonu yeni bir pencerede açar. Ekran olmayan, başsız veya bulut ortamında çalıştırırken eğitim sırasında `render_mode` öğesini atlayın ya da `render_mode="rgb_array"` kareleri görüntü olarak yakalamak için kullanın.

## Gymnasium

Önceki derste oyunun kuralları ve durum, kendi tanımladığımız `Board` sınıfı tarafından belirleniyordu. Burada, dengeleme çubuğunun ardındaki fiziği simüle edecek özel bir **simülasyon ortamı**, kullanacağız. Pekiştirmeli öğrenme algoritmalarını eğitmek için en popüler simülasyon kütüphanelerinden biri [Gymnasium'dır](https://gymnasium.farama.org/)ve bakımı [Farama Foundation](https://farama.org/)tarafından sürdürülmektedir. Gymnasium'ı kullanarak CartPole gibi klasik kontrol problemlerinden Atari oyunlarına kadar farklı **ortamlar**, oluşturabiliriz.

> **Not**: Diğer klasik kontrol ortamlarını [Gymnasium belgelerinde](https://gymnasium.farama.org/environments/classic_control/).

Önce Gymnasium'ı yükleyelim (CartPole görüntülemesi için gereken `classic-control` ek paket de dahil olmak üzere) gerekli kütüphaneleri içe aktaralım (kod bloğu 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Alıştırma - bir cartpole ortamı başlatma

Cartpole dengeleme problemiyle çalışmak için ilgili ortamı başlatmamız gerekir. Her ortam şu bileşenlerle ilişkilidir:

- **Gözlem uzayı** ortamdan aldığımız bilgilerin yapısını tanımlar. Cartpole probleminde çubuğun konumunu, hızını ve başka bazı değerleri alırız.

- **Eylem uzayı** mümkün olan eylemleri tanımlar. Bizim durumumuzda eylem uzayı ayrık olup iki eylemden oluşur: **sol** ve **sağ**. (kod bloğu 2)

1. Ortamı yerel bir görüntüleme penceresiyle başlatmak için şunu iletin: `render_mode="human"` öğesine `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Ortamın nasıl çalıştığını görmek için 100 adımlık kısa bir simülasyon çalıştıralım. Her adımda gerçekleştirilecek eylemlerden birini belirtiriz; bu simülasyonda rastgele bir eylem seçiyoruz: `action_space`. 

1. Aşağıdaki kodu çalıştırıp sonucunu görün. Ortam `render_mode="human"`ile oluşturulduğundan Gymnasium her adımı otomatik olarak görüntüler; `env.render()` işlevini elle çağırmanız gerekmez. Bir bölüm sona erdiğinde ortamı sıfırlayın (`terminated or truncated`).

    ✅ Bu kodu yerel Python kurulumunda çalıştırmanızın tercih edildiğini unutmayın! (kod bloğu 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Şuna benzer bir görüntü görmelisiniz:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Simülasyon sırasında nasıl davranacağımıza karar verebilmek için gözlemler almamız gerekir. Gymnasium'da, `reset()` şunu döndürür `(observation, info)`ve `step()` beş değer döndürür: mevcut gözlemler, bir ödül, bir `terminated` bayrak (çubuğun düşüp düşmediğini veya arabanın sınırların dışına çıkıp çıkmadığını belirtir), bir `truncated` bayrak (bölümün azami adım sınırına ulaşıp ulaşmadığını belirtir)ve bir `info` sözlük. Bir bölüm, şu durumlardan biri gerçekleştiğinde sona erer: `terminated` veya `truncated` doğru olduğunda `True`: (kod bloğu 4)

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

    Not defteri çıktısında buna benzer bir şey göreceksiniz:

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

    Simülasyonun her adımında döndürülen gözlem vektörü şu değerleri içerir:
    - Arabanın konumu
    - Arabanın hızı
    - Çubuğun açısı
    - Çubuğun dönme hızı

1. Bu sayıların minimum ve maksimum değerlerini alın: (kod bloğu 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Ayrıca her simülasyon adımındaki ödül değerinin daima 1 olduğunu fark edebilirsiniz. Bunun nedeni, amacımızın mümkün olduğunca uzun süre hayatta kalmak, yani çubuğu mümkün olan en uzun süre makul ölçüde dik bir konumda tutmak olmasıdır.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Durumun ayrıklaştırılması

Q-Learning'de her durumda ne yapılacağını tanımlayan bir Q-Tablosu oluşturmamız gerekir. Bunu yapabilmek için durumun **ayrık**, olması gerekir; daha açık söylemek gerekirse, sonlu sayıda ayrık değer içermelidir. Bu nedenle gözlemlerimizi bir şekilde **ayrıklaştırıp** sonlu sayıda duruma eşlememiz gerekir.

Bunu yapmanın birkaç yolu vardır:

- **Aralıklara bölme**. Belirli bir değerin aralığını biliyorsak, bu aralığı birkaç **aralığa**, bölebilir ve ardından değeri bulunduğu aralığın numarasıyla değiştirebiliriz. Bu işlem numpy'daki [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) yöntemiyle yapılabilir. Bu durumda, sayısallaştırma için seçtiğimiz aralık sayısına bağlı olacağından durumun boyutunu kesin olarak biliriz.
  
✅ Değerleri sonlu bir aralığa getirmek için doğrusal enterpolasyon kullanabiliriz (örneğin -20 ile 20 arasına); ardından sayıları yuvarlayarak tamsayılara dönüştürebiliriz. Bu, özellikle girdi değerlerinin kesin aralıklarını bilmiyorsak durumun boyutu üzerinde biraz daha az denetim sağlar. Örneğin bizim durumumuzda 4 değerin 2'sinin üst/ve alt sınırları yoktur; bu da sonsuz sayıda durumla sonuçlanabilir.

Örneğimizde ikinci yaklaşımı kullanacağız. Daha sonra göreceğiniz gibi, üst/ve alt sınırlar tanımlanmamış olsa da bu değerler nadiren belirli sonlu aralıkların dışına çıkar; dolayısıyla uç değerlere sahip bu durumlar çok seyrek görülür.

1. Modelimizden gelen gözlemi alıp 4 tamsayı değerinden oluşan bir demet üreten işlev şöyle: (kod bloğu 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Aralıkları kullanan başka bir ayrıklaştırma yöntemini de inceleyelim: (kod bloğu 7)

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

1. Şimdi kısa bir simülasyon çalıştırıp ayrık ortam değerlerini gözlemleyelim. İsterseniz hem `discretize` hem de `discretize_bins` kullanıp aralarında fark olup olmadığını görebilirsiniz.

    ✅ discretize_bins 0'dan başlayan aralık numarasını döndürür. Bu nedenle, girdi değişkeninin 0 civarındaki değerleri için aralığın ortasındaki numarayı döndürür (10). discretize işlevinde çıktı değerlerinin aralığını önemsemedik ve negatif olmalarına izin verdik; bu nedenle durum değerleri kaydırılmaz ve 0, 0'a karşılık gelir. (kod bloğu 8)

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

    ✅ `render_mode`öğesini atladığımız için bu simülasyon, pencere açmadan arka planda başsız olarak çalışır ve çok daha hızlıdır. Çalışmasını izlemek istiyorsanız `render_mode="human"` öğesini `gym.make` şuna iletin. Q-Learning eğitim döngümüz sırasında bu başsız modu kullanacağız.

## Q-Tablosunun yapısı

Önceki dersimizde durum, 0 ile 8 arasındaki basit bir sayı çiftinden oluşuyordu; bu nedenle Q-Tablosunu 8x8x2 şekilli bir numpy tensörüyle temsil etmek uygundu. Aralıklarla ayrıklaştırma kullanırsak durum vektörümüzün boyutu da bilinir; bu nedenle aynı yaklaşımı kullanıp durumu 20x20x10x10x2 şekilli bir diziyle temsil edebiliriz (burada 2, eylem uzayının boyutudur; ilk boyutlar ise gözlem uzayındaki parametrelerin her biri için kullanmayı seçtiğimiz aralık sayısına karşılık gelir).

Ancak bazen gözlem uzayının kesin boyutları bilinmez. Örneğin `discretize` işlevi için durumumuzun belirli sınırlar içinde kalacağından asla emin olamayız; çünkü özgün değerlerden bazıları sınırlı değildir. Bu nedenle biraz farklı bir yaklaşım kullanıp Q-Tablosunu bir sözlükle temsil edeceğiz. 

1. Şu ikiliyi *(durum, eylem)* sözlük anahtarı olarak kullanın; değer ise Q-Tablosu girdisinin değerine karşılık gelir. (kod bloğu 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Burada ayrıca bir işlev `qvalues()`tanımlıyoruz. Bu işlev, belirli bir durum için tüm olası eylemlere karşılık gelen Q-Tablosu değerlerinin listesini döndürür. Girdi Q-Tablosunda yoksa varsayılan değer olarak 0 döndürürüz.

## Q-Learning'e başlayalım

Artık Peter'a denge kurmayı öğretebiliriz!

1. Öncelikle bazı hiperparametreleri belirleyelim: (kod bloğu 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Burada, `alpha` şu **öğrenme oranıdır** ve her adımda Q-Tablosunun mevcut değerlerini ne ölçüde ayarlamamız gerektiğini belirler. Önceki derste 1 ile başlayıp ardından eğitim sırasında `alpha` değerini düşürmüştük. Bu örnekte basitlik adına sabit tutacağız; daha sonra `alpha` değerlerini ayarlamayı deneyebilirsiniz.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Algoritmayı iyileştirme

Önceki dersteki algoritmamızda iki iyileştirme daha yapabiliriz:

- **Ortalama kümülatif ödülü hesaplama**, birden fazla simülasyon üzerinden. İlerlemeyi her 5000 bölümde bir yazdırıp kümülatif ödülün ortalamasını her 5000 bölümlük pencere için alacağız. Gymnasium'da `CartPole-v1`bölümler 500 adıma kadar sürebilir ve kayıtlı ödül eşik değeri **475**.
  
- **Maksimum ortalama kümülatif sonucu hesaplama**, `Qmax`ve bu sonuca karşılık gelen Q-Tablosunun bir kopyasını saklayacağız (`Qbest`). Eğitimi çalıştırdığınızda ortalama kümülatif sonucun bazen düşmeye başladığını fark edeceksiniz; eğitim sırasında gözlemlediğimiz en iyi modele karşılık gelen Q-Tablosu değerlerini korumak istiyoruz.

1. Her simülasyondaki tüm kümülatif ödülleri şu öğede toplayın: `rewards` daha sonra çizim yapmak için vektör. (kod bloğu 11)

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

Bu sonuçlardan fark edebileceğiniz noktalar:

- **Eğitim ortalamalarını eşik değeriyle karşılaştırma**. Eğitim sırasında hâlâ rastgele keşif yapıyoruz; zamanın (`1 - epsilon` bölümünde) ve ortalamayı 5000 bölüm üzerinden aldığımız için eğitim ortalamaları, öğrenilen politikayı açgözlü biçimde değerlendirirken elde edilen ortalamalardan düşük olabilir. Politikanın `CartPole-v1`ödül eşiğine ulaşıp ulaşmadığını kontrol etmek için **475** (en fazla 500 adım üzerinden), keşif yapmadan `Qbest` birbirinden bağımsız 100 bölüm boyunca değerlendirin.
  
- **Ödül düşmeye başlıyor**. Ödül bazen düşmeye başlar; bu, Q-Tablosunda daha önce öğrenilmiş değerleri durumu kötüleştiren değerlerle “bozabileceğimiz” anlamına gelir.

Bu gözlem, eğitim ilerlemesini grafiğe döktüğümüzde daha net görünür.

## Eğitim İlerlemesini Grafiğe Dökmek

Eğitim sırasında her yinelemedeki kümülatif ödül değerini bir `rewards` vektöründe topladık. Yineleme numarasına göre çizildiğinde şöyle görünür:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![ham ilerleme](../../../../translated_images/tr/train_progress_raw.2adfdf2daea09c59.webp)

Bu grafikten hiçbir şey anlamak mümkün değil; çünkü stokastik eğitim sürecinin doğası gereği eğitim oturumlarının uzunluğu büyük ölçüde değişir. Bu grafiği daha anlamlı hale getirmek için **hareketli ortalamayı** örneğin 100 deneylik bir seri üzerinden hesaplayabiliriz. Bu, `np.convolve`: (12. kod bloğu)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![eğitim ilerlemesi](../../../../translated_images/tr/train_progress_runav.c71694a8fa9ab359.webp)

## Hiperparametreleri değiştirme

Öğrenmeyi daha kararlı hale getirmek için eğitim sırasında bazı hiperparametrelerimizi ayarlamak mantıklıdır. Özellikle:

- **Öğrenme oranı için**, `alpha`1'e yakın değerlerle başlayabilir, ardından parametreyi sürekli azaltabiliriz. Zamanla Q-Tablosunda iyi olasılık değerleri elde edeceğiz; bu nedenle değerleri biraz ayarlamalı, yeni değerlerle tamamen üzerine yazmamalıyız.

- **Epsilon'ı artırın**. değerini artırmak isteyebiliriz `epsilon` keşfi azaltıp daha fazla yararlanmak için yavaşça. Daha düşük bir `epsilon`değerle başlayıp neredeyse 1'e kadar çıkmak muhtemelen mantıklıdır.

> **Görev 1**: Hiperparametre değerleriyle oynayın ve toplam ödülü artırıp artıramayacağınızı görün. En fazla ne kadar yaklaşabilirsiniz `CartPole-v1` 475 ödül eşiğine (en fazla 500)?

> **Görev 2**: Eğittiğiniz politikayı değerlendirin (`Qbest`) 100 bağımsız bölüm boyunca (keşif kapalıyken) ve ortalama ödülün şu değere ulaşıp ulaşmadığını kontrol edin: `CartPole-v1` 475 eşiği!

## Sonucu uygulamalı olarak görme

Eğitilmiş modelin nasıl davrandığını görmek ilginç olurdu. Simülasyonu çalıştıralım ve eğitim sırasında kullanılan eylem seçme stratejisinin aynısını izleyelim; Q-Tablosundaki olasılık dağılımına göre örnekleme yapalım: (13. kod bloğu)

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

Şuna benzer bir şey görmelisiniz:

![dengede duran bir cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Meydan okuma

> **Görev 3**: Burada, en iyi sonuç veren olmayabilecek olan Q-Tablosunun son kopyasını kullanıyorduk. En iyi performans gösteren Q-Tablosunu şu değişkene kaydettiğimizi unutmayın: `Qbest` değişkenine! En iyi performans gösteren Q-Tablosuyla aynı örneği deneyin; kopyalayarak `Qbest` şuraya `Q` aktarın ve farkı fark edip etmediğinize bakın.

> **Görev 4**: Burada her adımda en iyi eylemi seçmiyor, bunun yerine karşılık gelen olasılık dağılımından örnekleme yapıyorduk. En yüksek Q-Tablosu değerine sahip en iyi eylemi her zaman seçmek daha mı mantıklı olurdu? Bu, `np.argmax` en yüksek Q-Tablosu değerine karşılık gelen eylem numarasını bulmak için kullanılan işlev. Bu stratejiyi uygulayın ve dengeyi iyileştirip iyileştirmediğini görün.

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Ödev
[Mountain Car'ı eğitin](assignment.md)

## Sonuç

Artık, oyunun istenen durumunu tanımlayan bir ödül işlevi sağlayarak ve arama uzayını akıllıca keşfetme fırsatı vererek iyi sonuçlar elde etmeleri için ajanları nasıl eğiteceğimizi öğrendik. Q-Learning algoritmasını ayrık ve sürekli ortamlar için, ancak ayrık eylemlerle başarıyla uyguladık.

Eylem durumunun da sürekli olduğu ve Atari oyunu ekranındaki görüntü gibi gözlem uzayının çok daha karmaşık olduğu durumları da incelemek önemlidir. Bu tür problemlerde iyi sonuçlar elde etmek için genellikle sinir ağları gibi daha güçlü makine öğrenimi tekniklerinden yararlanmamız gerekir. Bu daha ileri konular, yakında sunacağımız daha kapsamlı yapay zekâ kursunun konusudur.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->