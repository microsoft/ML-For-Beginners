# Pekiştirmeli Öğrenmeye ve Q-Learning'e Giriş

![Makine öğrenmesinde pekiştirmeyi özetleyen bir sketchnote](../../../../translated_images/tr/ml-reinforcement.94024374d63348db.webp)
> Sketchnote: [Tomomi Imura](https://www.twitter.com/girlie_mac)

Pekiştirmeli öğrenme üç önemli kavramı içerir: ajan, bazı durumlar ve her durum için bir eylem kümesi. Ajan, belirtilen bir durumda bir eylemi gerçekleştirerek ödül alır. Yine bilgisayar oyunu Super Mario'yu düşünün. Mario sizsiniz ve bir oyun seviyesinde, uçurumun kenarında duruyorsunuz. Üstünüzde bir madeni para var. Mario olarak bir oyun seviyesinde belirli bir konumda olmanız... sizin durumunuzdur. Bir adım sağa gitmek (bir eylemdir) sizi uçurumdan aşağı düşürür ve düşük bir sayısal puan almanıza neden olur. Ancak zıplama düğmesine basmak size bir puan kazandırır ve hayatta kalmanızı sağlar. Bu olumlu bir sonuçtur ve pozitif bir sayısal puan kazandırmalıdır.

Pekiştirmeli öğrenme ve bir simülatör (oyun)kullanarak, hayatta kalmak ve olabildiğince çok puan kazanmak olan ödülü en üst düzeye çıkarmak için oyunu nasıl oynayacağınızı öğrenebilirsiniz.

[![Pekiştirmeli Öğrenmeye Giriş](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Dmitry'nin Pekiştirmeli Öğrenme hakkında konuşmasını dinlemek için yukarıdaki görsele tıklayın

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Ön koşullar ve Kurulum

Bu derste Python kodlarıyla denemeler yapacağız. Bu dersteki Jupyter Notebook kodunu bilgisayarınızda veya bulutta bir yerde çalıştırabilmeniz gerekir.

Açıp [ders not defterini](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) bu derste ilerleyerek uygulamayı oluşturabilirsiniz.

> **Not:** Bu kodu buluttan açıyorsanız, ayrıca [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) not defteri kodunda kullanılan dosyayı da almanız gerekir. Dosyayı not defteriyle aynı dizine ekleyin. Şunların `numpy`, `matplotlib`ve `opencv-python` yüklü olduğundan emin olun (`pip install numpy matplotlib opencv-python`)çünkü `rlboard.py` panoyu işlemek için OpenCV kullanır (`cv2`) .

## Giriş

Bu derste, şu dünyanın **[Peter ve Kurt](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, Rus besteci tarafından yazılmış müzikal bir masal olan [Sergei Prokofiev'in](https://en.wikipedia.org/wiki/Sergei_Prokofiev)eserinden esinlenen **Pekiştirmeli Öğrenme** ile Peter'ın çevresini keşfetmesini, lezzetli elmaları toplamasını ve kurtla karşılaşmaktan kaçınmasını sağlayacağız.

**Pekiştirmeli Öğrenme** (RL) bir **ajanın** bir **ortamda** çok sayıda deney yaparak en uygun davranışı öğrenmesini sağlayan bir öğrenme tekniğidir. Bu ortamdaki bir ajanın belirli bir **hedefi**, bir **ödül işlevi**.

## Ortam

Basitlik adına Peter'ın dünyasını, boyutu `width` x `height`olan kare bir tahta olarak düşünelim; şöyle:

![Peter'ın Ortamı](../../../../translated_images/tr/environment.40ba3cb66256c93f.webp)

Bu tahtadaki her hücre şunlardan biri olabilir:

* **zemin**, Peter ve diğer yaratıkların üzerinde yürüyebileceği.
* **su**, üzerinde elbette yürüyemeyeceğiniz.
* bir **ağaç** veya **çimen**, dinlenebileceğiniz bir yer.
* bir **elma**, Peter'ın kendini beslemek için bulmaktan memnun olacağı bir şeyi temsil eden.
* bir **kurt**, tehlikeli olan ve kaçınılması gereken.

Ayrı bir Python modülü [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py)bulunur; bu modül ortamla çalışacak kodu içerir. Bu kod kavramlarımızı anlamak açısından önemli olmadığından, modülü içe aktararak örnek tahtayı oluşturmak için kullanacağız (kod bloğu 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Bu kod, yukarıdakine benzer bir ortam resmi yazdırmalıdır.

## Eylemler ve politika

Örneğimizde Peter'ın amacı, kurttan ve diğer engellerden kaçınırken bir elma bulmak olacaktır. Bunun için bir elma bulana kadar etrafta dolaşabilir.

Dolayısıyla herhangi bir konumda şu eylemlerden birini seçebilir: yukarı, aşağı, sol ve sağ.

Bu eylemleri bir sözlük olarak tanımlayacak ve karşılık gelen koordinat değişiklik çiftleriyle eşleştireceğiz. Örneğin sağa hareket etmek (`R`) bir çiftle ifade edilir `(1,0)`. (kod bloğu 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Özetle, bu senaryonun stratejisi ve hedefi şöyledir:

- **Ajanımızın**, stratejisi (Peter) adı verilen bir **politika**. Politika, herhangi bir durumda eylemi döndüren bir işlevdir. Bizim durumumuzda problem durumu, oyuncunun mevcut konumu da dahil olmak üzere tahtayla temsil edilir.

- **Pekiştirmeli öğrenmenin**, hedefi, sonunda problemi verimli bir şekilde çözmemizi sağlayacak iyi bir politika öğrenmektir. Ancak başlangıç noktası olarak, **rastgele yürüyüş**.

## Rastgele yürüyüş

Önce rastgele yürüyüş stratejisini uygulayarak problemimizi çözelim. Rastgele yürüyüşte, elmaya ulaşana kadar izin verilen eylemler arasından bir sonraki eylemi rastgele seçeriz (kod bloğu 3).

1. Aşağıdaki kodla rastgele yürüyüşü uygulayın:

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

    Çağrısı `walk` karşılık gelen yolun uzunluğunu döndürmelidir; bu uzunluk bir çalıştırmadan diğerine değişebilir. 

1. Yürüyüş deneyini birkaç kez çalıştırın (örneğin 100 kez)ve elde edilen istatistikleri yazdırın (kod bloğu 4):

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

    Bir yolun ortalama uzunluğunun yaklaşık 30-40 adım olduğuna dikkat edin. En yakın elmaya olan ortalama mesafenin yaklaşık 5-6 adım olduğu düşünüldüğünde bu oldukça fazladır.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Ödül işlevi

Politikamızı daha akıllı hâle getirmek için hangi hamlelerin diğerlerinden "daha iyi" olduğunu anlamamız gerekir. Bunu yapmak için hedefimizi tanımlamalıyız.

Hedef, bir **ödül işlevi**, cinsinden tanımlanabilir; bu işlev her durum için bir puan değeri döndürür. Sayı ne kadar yüksekse ödül işlevi de o kadar iyidir. (kod bloğu 5)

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

Ödül işlevleriyle ilgili ilginç bir nokta, çoğu durumda *oyunun sonuna kadar kayda değer bir ödül almamamızdır*. Bu, algoritmamızın oyun sonunda pozitif bir ödüle götüren "iyi" adımları bir şekilde hatırlaması ve bunların önemini artırması gerektiği anlamına gelir. Benzer şekilde, kötü sonuçlara yol açan tüm hamlelerin caydırılması gerekir.

## Q-Learning

Burada ele alacağımız algoritmanın adı **Q-Learning'dir**. Bu algoritmada politika, (veya bir veri yapısı) olan bir işlevle tanımlanır; buna **Q-Tablosu**. denir. Bu tablo, belirli bir durumdaki eylemlerin her birinin "iyiliğini" kaydeder.

Q-Tablosu olarak adlandırılır; çünkü onu bir tablo veya çok boyutlu dizi olarak göstermek çoğu zaman kullanışlıdır. Tahtamızın boyutları `width` x `height`olduğundan, Q-Tablosunu şu şekle sahip bir numpy dizisiyle gösterebiliriz: `width` x `height` x `len(actions)`: (kod bloğu 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Q-Tablosundaki tüm değerleri aynı değerle, bizim durumumuzda 0.25 ile başlattığımıza dikkat edin. Bu, "rastgele yürüyüş" politikasına karşılık gelir; çünkü her durumda tüm hamleler eşit derecede iyidir. Q-Tablosunu tahtada görselleştirmek için `plot` işlevine aktarabiliriz: `m.plot(Q)`.

![Peter'ın Ortamı](../../../../translated_images/tr/env_init.04e8f26d2d60089e.webp)

Her hücrenin ortasında tercih edilen hareket yönünü gösteren bir "ok" bulunur. Tüm yönler eşit olduğundan bir nokta görüntülenir.

Şimdi simülasyonu çalıştırmamız, ortamımızı keşfetmemiz ve Q-Tablosu değerlerinin daha iyi bir dağılımını öğrenmemiz gerekiyor. Böylece elmaya giden yolu çok daha hızlı bulabiliriz.

## Q-Learning'in Özü: Bellman Denklemi

Hareket etmeye başladıktan sonra her eylemin karşılık gelen bir ödülü olur; yani teorik olarak bir sonraki eylemi en yüksek anlık ödüle göre seçebiliriz. Ancak çoğu durumda hamle, elmaya ulaşma hedefimize erişmemizi sağlamaz ve bu nedenle hangi yönün daha iyi olduğuna hemen karar veremeyiz.

> Önemli olanın anlık sonuç değil, simülasyonun sonunda elde edeceğimiz nihai sonuç olduğunu unutmayın.

Bu gecikmeli ödülü hesaba katmak için **[dinamik programlama](https://en.wikipedia.org/wiki/Dynamic_programming)**, ilkelerini kullanmamız gerekir; bunlar problemimizi özyinelemeli olarak ele almamızı sağlar.

Şu anda durumda olduğumuzu *s*, ve bir sonraki duruma geçmek istediğimizi *s'*. varsayalım. Bunu yaptığımızda anlık ödül olan *r(s,a)*, ödül işlevi tarafından tanımlanan değeri ve buna ek olarak bir miktar gelecekteki ödülü alırız. Q-Tablosunun her eylemin "çekiciliğini" doğru biçimde yansıttığını varsayarsak, *s'* durumunda en büyük *Q* değerine karşılık gelen bir eylem *seçeceğiz; bu değer(s',a')*. Böylece, *s* durumunda elde edebileceğimiz en iyi olası gelecek ödül şöyle tanımlanır: `max`<sub>a'</sub>*Q(s',a')* (buradaki maksimum, mümkün olan tüm eylemler üzerinden hesaplanır *a'* durumundaki *s'*).

Bu da, **Bellman formülünü** verilen eylemle *s*, durumundaki Q-Tablosu değerini hesaplamak için verir: *a*:

<img src="../../../../translated_images/tr/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Burada γ, **indirgeme katsayısı** olarak adlandırılır ve gelecek ödüle kıyasla mevcut ödülü ne ölçüde tercih etmeniz gerektiğini (veya tersini) belirler.

## Öğrenme Algoritması

Yukarıdaki denklemle öğrenme algoritmamızın sözde kodunu artık yazabiliriz:

* Tüm durum ve eylemler için eşit sayılarla Q Q-Tablosunu başlatın
* Öğrenme oranını α ← 1 olarak ayarlayın
* Simülasyonu birçok kez tekrarlayın
   1. Rastgele bir konumdan başlayın
   1. Tekrarlayın
        1. Bir eylem seçin *a* durumunda *s*
        2. Yeni bir duruma geçmek için eylemi gerçekleştirin *s'*
        3. Oyunun bitiş koşuluyla karşılaşırsak veya toplam ödül çok düşükse simülasyondan çıkın  
        4. Yeni durumdaki *r* ödülünü hesaplayın
        5. Q işlevini Bellman denklemine göre güncelleyin: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Toplam ödülü güncelleyin ve α değerini azaltın.

## Sömürme ve keşfetme

Yukarıdaki algoritmada, 2.1. adımda bir eylemi tam olarak nasıl seçmemiz gerektiğini belirtmedik. Eylemi rastgele seçersek ortamı rastgele **keşfederiz** ve muhtemelen sık sık ölür, normalde gitmeyeceğimiz bölgeleri de keşfederiz. Alternatif bir yaklaşım, bildiğimiz Q-Tablosu değerlerini **sömürmek** ve böylece en iyi eylemi seçmek olacaktır; (durumda Q-Tablosu değeri daha yüksek olan eylemi) s *Ancak bu, diğer durumları keşfetmemizi engeller ve en iyi çözümü bulamamamız olasıdır.*. Bu da diğer durumları keşfetmemizi engeller ve muhtemelen en iyi çözümü bulamayız.

Dolayısıyla en iyi yaklaşım, keşfetme ile sömürme arasında denge kurmaktır. Bu, durumdaki eylemi *s* Q-Tablosu değerleriyle orantılı olasılıklarla seçerek yapılabilir. Başlangıçta Q-Tablosu değerleri aynı olduğundan bu, rastgele seçime karşılık gelir; ancak çevremiz hakkında daha fazla şey öğrendikçe, ajanın zaman zaman keşfedilmemiş bir yolu seçmesine izin verirken en uygun rotayı izleme olasılığımız artar.

## Python uygulaması

Artık öğrenme algoritmasını uygulamaya hazırız. Bunu yapmadan önce, Q-Tablosundaki keyfi sayıları karşılık gelen eylemler için bir olasılık vektörüne dönüştürecek bir işleve de ihtiyacımız var.

1. Bir işlev oluşturun `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Birkaç tane ekliyoruz `eps` İlk durumda vektörün tüm bileşenleri aynıyken sıfıra bölme hatasını önlemek için özgün vektöre.

Öğrenme algoritmasını 5000 deney boyunca çalıştırın; bu deneylere **epok**: (denir (kod bloğu 8))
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

Bu algoritmayı çalıştırdıktan sonra Q-Tablosu, her adımda farklı eylemlerin çekiciliğini tanımlayan değerlerle güncellenmiş olmalıdır. Q-Tablosunu, her hücrede istenen hareket yönünü gösterecek bir vektör çizerek görselleştirmeyi deneyebiliriz. Basitlik adına ok ucu yerine küçük bir daire çiziyoruz.

<img src="../../../../translated_images/tr/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Politikayı denetleme

Q-Table her durumdaki her eylemin “çekiciliğini” listelediğinden, dünyamızda verimli gezinmeyi tanımlamak için onu kullanmak oldukça kolaydır. En basit durumda, Q-Table’daki en yüksek değere karşılık gelen eylemi seçebiliriz: (kod bloğu 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Yukarıdaki kodu birkaç kez çalıştırırsanız, bazen “takıldığını” ve çalışmayı durdurmak için not defterindeki STOP düğmesine basmanız gerektiğini fark edebilirsiniz. Bunun nedeni, optimal Q-Value açısından iki durumun birbirini “gösterdiği” durumların ortaya çıkabilmesidir; bu durumda ajan, bu durumlar arasında sonsuza kadar gidip gelir.

## 🚀Meydan okuma

> **Görev 1:** Şunu değiştirin: `walk` yolun maksimum uzunluğunu belirli bir adım sayısıyla sınırlandırmak için (örneğin 100), ve yukarıdaki kodun zaman zaman bu değeri döndürdüğünü gözlemleyin.

> **Görev 2:** Şunu değiştirin: `walk` daha önce bulunduğu yerlere geri dönmemesini sağlayacak şekilde işlevini. Bu, `walk` öğesinin döngüye girmesini önler; ancak ajan yine de kaçamadığı bir yerde “mahsur” kalabilir.

## Gezinme

Daha iyi bir gezinme politikası, eğitim sırasında kullandığımız; yararlanma ile keşfi birleştiren politika olacaktır. Bu politikada, her eylemi Q-Table’daki değerlerle orantılı belirli bir olasılıkla seçeriz. Bu strateji yine de ajanın daha önce keşfettiği bir konuma geri dönmesine yol açabilir; ancak aşağıdaki koddan da görebileceğiniz gibi, istenen konuma giden ortalama yolun çok kısa olmasını sağlar (şunu unutmayın: `print_statistics` simülasyonu 100 kez çalıştırır): (kod bloğu 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Bu kodu çalıştırdıktan sonra, öncekinden çok daha kısa, 3-6 aralığında bir ortalama yol uzunluğu elde etmelisiniz.

## Öğrenme sürecini inceleme

Daha önce de belirttiğimiz gibi, öğrenme süreci; keşif ile problem uzayının yapısı hakkında edinilen bilgiden yararlanma arasında bir dengedir. Öğrenme sürecinin (ajana hedefe giden kısa bir yol bulmasında yardımcı olma becerisinin) iyileştiğini gördük; ancak öğrenme süreci boyunca ortalama yol uzunluğunun nasıl değiştiğini gözlemlemek de ilginçtir:

<img src="../../../../translated_images/tr/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Öğrenme süreci şu şekilde özetlenebilir:

- **Ortalama yol uzunluğu artar**. Burada gördüğümüz, ortalama yol uzunluğunun önce artmasıdır. Bunun nedeni muhtemelen çevre hakkında hiçbir şey bilmediğimizde su ya da kurt gibi tehlikeli durumlarda mahsur kalma olasılığımızın yüksek olmasıdır. Daha fazla şey öğrendikçe ve bu bilgiyi kullanmaya başladıkça çevreyi daha uzun süre keşfedebiliriz; ancak elmaların nerede olduğunu hâlâ pek iyi bilmiyoruz.

- **Daha fazla öğrendikçe yol uzunluğu azalır**. Yeterince öğrendiğimizde, ajanın hedefe ulaşması kolaylaşır ve yol uzunluğu azalmaya başlar. Ancak keşfe hâlâ açık olduğumuzdan, çoğu zaman en iyi yoldan sapar ve yeni seçenekleri keşfederiz; bu da yolu en uygun uzunluğundan daha uzun hâle getirir.

- **Uzunluk aniden artar**. Bu grafikte gözlemlediğimiz bir başka şey de uzunluğun bir noktada aniden artmasıdır. Bu, sürecin stokastik doğasını ve Q-Table katsayılarını yeni değerlerle değiştirerek zaman zaman onları “bozabileceğimizi” gösterir. Öğrenme oranını düşürerek bunun en aza indirilmesi gerekir (örneğin eğitimin sonlarına doğru Q-Table değerlerini yalnızca küçük miktarlarda değiştiririz).

Genel olarak, öğrenme sürecinin başarısının ve kalitesinin öğrenme oranı, öğrenme oranının azalması ve iskonto faktörü gibi parametrelere önemli ölçüde bağlı olduğunu unutmamak önemlidir. Bunlara genellikle **hiperparametreler**, bunları eğitim sırasında optimize ettiğimiz **parametrelerden**, ayırt etmek için ((örneğin, Q-Table katsayıları)). En iyi hiperparametre değerlerini bulma süreci **hiperparametre optimizasyonu**, olarak adlandırılır ve başlı başına ayrı bir konuyu hak eder.

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Ödev 
[Daha Gerçekçi Bir Dünya](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->