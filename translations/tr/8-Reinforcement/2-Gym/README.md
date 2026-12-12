# CartPole'da Kayma

Önceki derste üzerinde çalıştığımız problem, gerçek yaşam senaryolarında pek uygulanabilir olmayan oyuncak bir problem gibi görünebilir. Ancak durum böyle değildir; çünkü satranç veya Go oynamak da dâhil olmak üzere gerçek dünyadaki pek çok problemde de bu senaryo görülür. Benzer olmalarının nedeni, belirli kuralları olan bir tahtamız ve bir **ayrık durum**.

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Giriş

Bu derste, Q-Learning'in aynı ilkelerini şu probleme uygulayacağız: **sürekli durum**, yani bir veya daha fazla gerçek sayı ile ifade edilen bir durum. Şu problem üzerinde çalışacağız:

> **Problem**: Peter kurttan kaçmak istiyorsa daha hızlı hareket edebilmelidir. Peter'ın Q-Learning kullanarak, özellikle de dengesini koruyarak, nasıl paten kaymayı öğrenebileceğini göreceğiz.

![Büyük kaçış!](../../../../translated_images/tr/escape.18862db9930337e3.webp)

> Peter ve arkadaşları kurttan kaçmak için yaratıcı çözümler buluyor! Görselin sahibi [Jen Looper](https://twitter.com/jenlooper)

Denge kurmanın basitleştirilmiş ve **CartPole** problemi olarak bilinen bir sürümünü kullanacağız. CartPole dünyasında sola veya sağa hareket edebilen yatay bir kızak bulunur ve amaç, kızağın üzerinde dikey bir direği dengede tutmaktır.

<img alt="a cartpole" src="../../../../translated_images/tr/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Ön koşullar

Bu derste, adı **OpenAI Gym** olan bir kütüphaneyi kullanarak farklı **ortamları**. Bu dersin kodunu yerel olarak çalıştırabilirsiniz (ör. Visual Studio Code'da), bu durumda simülasyon yeni bir pencerede açılır. Kodu çevrimiçi çalıştırırken, açıklandığı gibi kodda bazı değişiklikler yapmanız gerekebilir: [burada](https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7).

## OpenAI Gym

Önceki derste oyunun kuralları ve durum, bizim tanımladığımız `Board` sınıf tarafından belirleniyordu. Burada özel bir **simülasyon ortamı**, kullanacağız; bu ortam denge direğinin ardındaki fiziği simüle eder. Pekiştirmeli öğrenme algoritmalarını eğitmek için kullanılan en popüler simülasyon ortamlarından birinin adı [Gym](https://gym.openai.com/)ve bu ortamın bakımını [OpenAI](https://openai.com/)yapıyor. Bu Gym'i kullanarak, CartPole simülasyonundan Atari oyunlarına kadar çeşitli **ortamlar** oluşturabiliriz.

> **Not**: OpenAI Gym'de bulunan diğer ortamları şurada görebilirsiniz: [burada](https://gym.openai.com/envs/#classic_control). 

Önce Gym'i yükleyip gerekli kütüphaneleri içe aktaralım (kod bloğu 1):

```python
import sys
!{sys.executable} -m pip install gym 

import gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Alıştırma - bir CartPole ortamı başlatma

CartPole dengeleme problemiyle çalışmak için ilgili ortamı başlatmamız gerekir. Her ortamın şu bileşenleri vardır:

- **Gözlem uzayı** ortamdan aldığımız bilgilerin yapısını tanımlar. CartPole probleminde direğin konumunu, hızını ve diğer bazı değerleri alırız.

- **Eylem uzayı** mümkün olan eylemleri tanımlar. Bizim durumumuzda eylem uzayı ayrıdır ve iki eylemden oluşur: **sol** ve **sağ**. (kod bloğu 2)

1. Başlatmak için aşağıdaki kodu yazın:

    ```python
    env = gym.make("CartPole-v1")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Ortamın nasıl çalıştığını görmek için 100 adımlık kısa bir simülasyon çalıştıralım. Her adımda gerçekleştirilecek eylemlerden birini sağlarız; bu simülasyonda bir eylemi rastgele seçeriz `action_space`. 

1. Aşağıdaki kodu çalıştırın ve sonucuna bakın.

    ✅ Bu kodu yerel bir Python kurulumunda çalıştırmanın tercih edildiğini unutmayın! (kod bloğu 3)

    ```python
    env.reset()
    
    for i in range(100):
       env.render()
       env.step(env.action_space.sample())
    env.close()
    ```

    Şuna benzer bir görüntü görmelisiniz:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Simülasyon sırasında nasıl davranacağımıza karar verebilmek için gözlemler almamız gerekir. Aslında step işlevi, mevcut gözlemleri, bir ödül işlevini ve simülasyona devam etmenin mantıklı olup olmadığını belirten done bayrağını döndürür: (kod bloğu 4)

    ```python
    env.reset()
    
    done = False
    while not done:
       env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       print(f"{obs} -> {rew}")
    env.close()
    ```

    Not defteri çıktısında şuna benzer bir şey göreceksiniz:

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
    - Kızak konumu
    - Kızağın hızı
    - Direğin açısı
    - Direğin dönme hızı

1. Bu sayıların minimum ve maksimum değerlerini alın: (kod bloğu 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Her simülasyon adımındaki ödül değerinin daima 1 olduğunu fark edebilirsiniz. Bunun nedeni, amacımızın mümkün olduğunca uzun süre hayatta kalmak, yani direği mümkün olduğunca uzun süre makul ölçüde dik konumda tutmak olmasıdır.

    ✅ In fact, the CartPole simulation is considered solved if we manage to get the average reward of 195 over 100 consecutive trials.

## Durumun ayrıklaştırılması

Q-Learning'de, her durumda ne yapılacağını tanımlayan bir Q-Tablosu oluşturmamız gerekir. Bunu yapabilmek için durumun **ayrık**, olması, daha kesin bir ifadeyle sonlu sayıda ayrık değer içermesi gerekir. Bu nedenle gözlemlerimizi bir şekilde **ayrıklaştırıp** sonlu bir durum kümesine eşlememiz gerekir.

Bunu yapmanın birkaç yolu vardır:

- **Aralıklara bölme**. Belirli bir değerin aralığını biliyorsak, bu aralığı birkaç **aralığa**, bölebilir ve ardından değeri, içinde bulunduğu aralığın numarasıyla değiştirebiliriz. Bu, numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) yöntemiyle yapılabilir. Bu durumda, sayısallaştırma için seçtiğimiz aralık sayısına bağlı olacağından, durumun boyutunu kesin olarak biliriz.
  
✅ Değerleri sonlu bir aralığa taşımak için doğrusal interpolasyon kullanabiliriz (örneğin -20 ile 20 arasına), ardından sayıları yuvarlayarak tam sayılara dönüştürebiliriz. Bu yöntem, özellikle giriş değerlerinin tam aralıklarını bilmiyorsak, durumun boyutu üzerinde biraz daha az kontrol sahibi olmamıza yol açar. Örneğin bizim durumumuzda 4 değerden 2'sinin üst/ve alt sınırı yoktur; bu da sonsuz sayıda durum oluşmasına neden olabilir.

Örneğimizde ikinci yaklaşımı kullanacağız. Daha sonra fark edebileceğiniz gibi, tanımlanmış üst/ve alt sınırlar olmamasına rağmen bu değerler nadiren belirli sonlu aralıkların dışına çıkar; dolayısıyla uç değerlere sahip durumlar çok seyrek görülür.

1. Modelimizden gözlemi alıp 4 tam sayıdan oluşan bir demet üretecek işlev şöyledir: (kod bloğu 6)

    ```python
    def discretize(x):
        return tuple((x/np.array([0.25, 0.25, 0.01, 0.1])).astype(np.int))
    ```

1. Aralıkları kullanan başka bir ayrıklaştırma yöntemini de inceleyelim: (kod bloğu 7)

    ```python
    def create_bins(i,num):
        return np.arange(num+1)*(i[1]-i[0])/num+i[0]
    
    print("Sample bins for interval (-5,5) with 10 bins\n",create_bins((-5,5),10))
    
    ints = [(-5,5),(-2,2),(-0.5,0.5),(-2,2)] # intervals of values for each parameter
    nbins = [20,20,10,10] # number of bins for each parameter
    bins = [create_bins(ints[i],nbins[i]) for i in range(4)]
    
    def discretize_bins(x):
        return tuple(np.digitize(x[i],bins[i]) for i in range(4))
    ```

1. Şimdi kısa bir simülasyon çalıştıralım ve ortamın bu ayrık değerlerini gözlemleyelim. Her iki yöntemi de deneyebilir, `discretize` ile `discretize_bins` arasında fark olup olmadığını görebilirsiniz.

    ✅ discretize_bins aralık numarasını döndürür; bu numaralandırma 0'dan başlar. Bu nedenle 0 civarındaki giriş değişkeni değerleri için aralığın ortasındaki numarayı döndürür (10). discretize işlevinde çıktı değerlerinin aralığını önemsemedik ve negatif olmalarına izin verdik; bu nedenle durum değerleri kaydırılmaz ve 0, 0'a karşılık gelir. (kod bloğu 8)

    ```python
    env.reset()
    
    done = False
    while not done:
       #env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       #print(discretize_bins(obs))
       print(discretize(obs))
    env.close()
    ```

    ✅ Ortamın çalışmasını görmek istiyorsanız env.render ile başlayan satırın yorum işaretini kaldırın. Aksi hâlde daha hızlı olan arka planda çalıştırabilirsiniz. Q-Learning sürecimiz boyunca bu "görünmez" çalıştırma yöntemini kullanacağız.

## Q-Tablosunun yapısı

Önceki dersimizde durum, 0 ile 8 arasında basit bir sayı çiftiydi; bu nedenle Q-Tablosunu 8x8x2 boyutlarında bir numpy tensörüyle göstermek uygundu. Aralıklarla ayrıklaştırma kullanırsak durum vektörümüzün boyutu da bilinir; dolayısıyla aynı yaklaşımı kullanabilir ve durumu 20x20x10x10x2 boyutlarında bir diziyle gösterebiliriz (burada 2, eylem uzayının boyutudur; ilk boyutlar ise gözlem uzayındaki parametrelerin her biri için kullanmayı seçtiğimiz aralık sayısına karşılık gelir).

Ancak bazen gözlem uzayının kesin boyutları bilinmez. Örneğin `discretize` işlevinde, bazı özgün değerlerin sınırları olmadığı için durumumuzun belirli sınırlar içinde kalacağından asla emin olamayabiliriz. Bu nedenle biraz farklı bir yaklaşım kullanıp Q-Tablosunu bir sözlükle göstereceğiz. 

1. Şu ikiliyi *(durum, eylem)* sözlük anahtarı olarak kullanın; değer ise Q-Tablosundaki ilgili girişin değerine karşılık gelir. (kod bloğu 9)

    ```python
    Q = {}
    actions = (0,1)
    
    def qvalues(state):
        return [Q.get((state,a),0) for a in actions]
    ```

    Burada ayrıca bir işlev tanımlıyoruz `qvalues()`, bu işlev belirli bir duruma karşılık gelen ve olası tüm eylemlere ait Q-Tablosu değerlerinin listesini döndürür. Giriş Q-Tablosunda yoksa varsayılan olarak 0 döndürürüz.

## Q-Learning'e başlayalım

Artık Peter'a denge kurmayı öğretmeye hazırız!

1. Önce bazı hiperparametreleri ayarlayalım: (kod bloğu 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Burada, `alpha` şu anlama gelir: **öğrenme oranı** her adımda Q-Tablosunun mevcut değerlerini ne ölçüde ayarlamamız gerektiğini belirler. Önceki derste 1 ile başlamış, ardından eğitim sırasında `alpha` daha düşük değerlere indirmiştik. Bu örnekte basitlik adına değeri sabit tutacağız; daha sonra `alpha` değerlerini ayarlamayı deneyebilirsiniz.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Algoritmayı iyileştirme

Önceki dersteki algoritmamızı iki şekilde daha iyileştirebiliriz:

- **Ortalama kümülatif ödülü hesaplayın**, bir dizi simülasyon boyunca. İlerlemeyi her 5000 yinelemede bir yazdıracak ve bu süre boyunca kümülatif ödülümüzün ortalamasını alacağız. Bu, 195 puandan fazlasını alırsak problemin çözüldüğünü ve gerekli ölçütü de aştığımızı kabul edebileceğimiz anlamına gelir.
  
- **Maksimum ortalama kümülatif sonucu hesaplayın**, `Qmax`ve bu sonuca karşılık gelen Q-Tablosunu saklayın. Eğitimi çalıştırdığınızda ortalama kümülatif sonucun bazen düşmeye başladığını fark edeceksiniz; eğitim sırasında gözlemlenen en iyi modele karşılık gelen Q-Tablosu değerlerini korumak istiyoruz.

1. Her simülasyondaki tüm kümülatif ödülleri şu öğede toplayın: `rewards` daha sonra çizim yapmak için vektör. (kod bloğu 11)

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    
    Qmax = 0
    cum_rewards = []
    rewards = []
    for epoch in range(100000):
        obs = env.reset()
        done = False
        cum_reward=0
        # == do the simulation ==
        while not done:
            s = discretize(obs)
            if random.random()<epsilon:
                # exploitation - chose the action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions,weights=v)[0]
            else:
                # exploration - randomly chose the action
                a = np.random.randint(env.action_space.n)
    
            obs, rew, done, info = env.step(a)
            cum_reward+=rew
            ns = discretize(obs)
            Q[(s,a)] = (1 - alpha) * Q.get((s,a),0) + alpha * (rew + gamma * max(qvalues(ns)))
        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)
        # == Periodically print results and calculate average reward ==
        if epoch%5000==0:
            print(f"{epoch}: {np.average(cum_rewards)}, alpha={alpha}, epsilon={epsilon}")
            if np.average(cum_rewards) > Qmax:
                Qmax = np.average(cum_rewards)
                Qbest = Q
            cum_rewards=[]
    ```

Bu sonuçlarda fark edebileceğiniz noktalar:

- **Hedefimize yaklaşıyoruz**. Simülasyonun art arda 100'den fazla çalıştırılmasında 195 kümülatif ödüle ulaşma hedefimize çok yakınız; hatta bunu başarmış da olabiliriz! Daha düşük sayılar elde etsek bile bunu bilemeyiz; çünkü 5000 çalıştırmanın ortalamasını alıyoruz, oysa resmi ölçüt yalnızca 100 çalıştırma gerektiriyor.
  
- **Ödül düşmeye başlıyor**. Bazen ödül düşmeye başlar; bu, Q-Tablosunda önceden öğrenilmiş değerleri durumu kötüleştiren değerlerle "bozabileceğimiz" anlamına gelir.

Eğitim ilerlemesini çizdiğimizde bu gözlem daha açık biçimde görülür.

## Eğitim İlerlemesini Çizme

Eğitim sırasında her yinelemedeki kümülatif ödül değerini `rewards` vektöründe topladık. Yineleme numarasına göre çizdiğimizde şöyle görünür:

```python
plt.plot(rewards)
```

![ham ilerleme](../../../../translated_images/tr/train_progress_raw.2adfdf2daea09c59.webp)

Bu grafikten bir sonuca varmak mümkün değil; çünkü stokastik eğitim sürecinin doğası gereği eğitim oturumlarının uzunluğu büyük ölçüde değişiyor. Bu grafiği daha anlamlı hâle getirmek için **hareketli ortalamayı** örneğin 100 deneylik bir dizi üzerinden hesaplayabiliriz. Bu işlem şu yöntemle kolayca yapılabilir: `np.convolve`: (kod bloğu 12)

```python
def running_average(x,window):
    return np.convolve(x,np.ones(window)/window,mode='valid')

plt.plot(running_average(rewards,100))
```

![eğitim ilerlemesi](../../../../translated_images/tr/train_progress_runav.c71694a8fa9ab359.webp)

## Hiperparametreleri değiştirme

Öğrenmeyi daha kararlı hâle getirmek için eğitim sırasında bazı hiperparametreleri ayarlamak mantıklıdır. Özellikle:

- **Öğrenme oranı için**, `alpha`, 1'e yakın değerlerle başlayıp parametreyi giderek azaltabiliriz. Zamanla Q-Tablosunda iyi olasılık değerleri elde ederiz; bu nedenle bunları biraz ayarlamalı, yeni değerlerle tamamen değiştirmemeliyiz.

- **Epsilon'ı artırın**. Şu değeri `epsilon` yavaşça artırarak daha az keşfetmek ve daha fazla yararlanmak isteyebiliriz. Muhtemelen daha düşük bir `epsilon`değerle başlayıp neredeyse 1'e çıkarmak mantıklıdır.

> **Görev 1**: Hiperparametre değerlerini deneyin ve daha yüksek kümülatif ödül elde edip edemeyeceğinize bakın. 195'in üzerine çıkabiliyor musunuz?

> **Görev 2**: Problemi resmen çözmüş sayılmanız için art arda 100 çalıştırmada ortalama 195 ödül elde etmeniz gerekir. Bunu eğitim sırasında ölçün ve problemi resmen çözdüğünüzden emin olun!

## Sonucu uygulamada görmek

Eğitilmiş modelin gerçekte nasıl davrandığını görmek ilginç olurdu. Simülasyonu çalıştıralım ve Q-Table'daki olasılık dağılımına göre örnekleme yaparak eğitim sırasındaki eylem seçme stratejisinin aynısını izleyelim: (13. kod bloğu)

```python
obs = env.reset()
done = False
while not done:
   s = discretize(obs)
   env.render()
   v = probs(np.array(qvalues(s)))
   a = random.choices(actions,weights=v)[0]
   obs,_,done,_ = env.step(a)
env.close()
```

Şuna benzer bir şey görmelisiniz:

![dengeleyen sarkaçlı araba](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Meydan okuma

> **Görev 3**: Burada, Q-Table'ın son kopyasını kullanıyorduk; bu en iyisi olmayabilir. En iyi performans gösteren Q-Table'ı `Qbest` değişkenine kaydettiğimizi unutmayın! En iyi performans gösteren Q-Table'ı kullanarak aynı örneği deneyin: `Qbest` değişkenini `Q` değişkenine kopyalayın ve aradaki farkı fark edip etmediğinize bakın.

> **Görev 4**: Burada her adımda en iyi eylemi seçmiyor, bunun yerine karşılık gelen olasılık dağılımına göre örnekleme yapıyorduk. En yüksek Q-Table değerine sahip en iyi eylemi her zaman seçmek daha mantıklı olur muydu? Bunu, `np.argmax` en yüksek Q-Table değerine karşılık gelen eylem numarasını bulmak için kullanın. Bu stratejiyi uygulayın ve dengeleme performansını iyileştirip iyileştirmediğine bakın.

## [Ders sonrası sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Ödev
[Mountain Car'ı eğitin](assignment.md)

## Sonuç

Artık, oyunun istenen durumunu tanımlayan bir ödül işlevi sağlayarak ve arama uzayını akıllıca keşfetme fırsatı vererek iyi sonuçlar elde etmeleri için ajanları nasıl eğiteceğimizi öğrendik. Q-Learning algoritmasını ayrık ve sürekli ortamların yanı sıra ayrık eylemlerin olduğu durumlarda başarıyla uyguladık.

Eylem durumunun da sürekli olduğu ve gözlem uzayının Atari oyunu ekranındaki görüntü gibi çok daha karmaşık olduğu durumları da incelemek önemlidir. Bu tür problemlerde iyi sonuçlar elde etmek için genellikle sinir ağları gibi daha güçlü makine öğrenimi tekniklerinden yararlanmamız gerekir. Bu daha ileri konular, yakında sunacağımız daha ileri düzey yapay zekâ kursumuzun konusudur.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->