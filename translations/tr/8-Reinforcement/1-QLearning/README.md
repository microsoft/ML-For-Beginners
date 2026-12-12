# Pekiştirmeli Öğrenmeye ve Q-Öğrenmeye Giriş

![Bir sketchnote'ta makine öğrenmesinde pekiştirmenin özeti](../../../../translated_images/tr/ml-reinforcement.94024374d63348db.webp)
> Sketchnote: [Tomomi Imura](https://www.twitter.com/girlie_mac)

Pekiştirmeli öğrenme üç önemli kavramı içerir: ajan, bazı durumlar ve her durum için bir eylem kümesi. Belirli bir durumda bir eylemi gerçekleştirerek ajan bir ödül alır. Yine bilgisayar oyunu Super Mario'yu düşünün. Mario sizsiniz ve bir oyun seviyesinde, uçurumun kenarında duruyorsunuz. Üstünüzde bir madeni para var. Mario olarak bir oyun seviyesinde belirli bir konumda bulunmanız ... sizin durumunuzdur. Sağa doğru bir adım atmak (bir eylem) sizi uçurumdan aşağı düşürür ve bu da düşük bir sayısal puan almanıza neden olur. Ancak zıplama düğmesine basarsanız puan kazanır ve hayatta kalırsınız. Bu olumlu bir sonuçtur ve size pozitif bir sayısal puan kazandırmalıdır.

Pekiştirmeli öğrenmeyi ve bir simülatörü kullanarak (oyunu), hayatta kalmak ve mümkün olduğunca çok puan kazanmak olan ödülü en üst düzeye çıkarmak için oyunu nasıl oynayacağınızı öğrenebilirsiniz.

[![Pekiştirmeli Öğrenmeye Giriş](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Dmitry'nin Pekiştirmeli Öğrenme hakkında konuşmasını dinlemek için yukarıdaki görsele tıklayın

## [Ders öncesi test](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Ön koşullar ve Kurulum

Bu derste Python kodlarıyla denemeler yapacağız. Bu dersteki Jupyter Notebook kodunu bilgisayarınızda veya bulutta bir yerde çalıştırabilmeniz gerekir.

Şunları açabilirsiniz: [ders not defterini](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) ve uygulamalı olarak bu dersi izleyebilirsiniz.

> **Not:** Bu kodu buluttan açıyorsanız, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) dosyasını da getirmeniz gerekir; bu dosya not defterindeki kodda kullanılır. Dosyayı not defteriyle aynı dizine ekleyin.

## Giriş

Bu derste, **[Peter ve Kurt](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, adlı, Rus besteci tarafından yazılmış müzikal bir masaldan esinlenen dünyayı keşfedeceğiz: [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Kullanarak **Pekiştirmeli Öğrenme** Peter'ın çevresini keşfetmesini, lezzetli elmaları toplamasını ve kurtla karşılaşmaktan kaçınmasını sağlayacağız.

**Pekiştirmeli Öğrenme** (RL) bir **ajanın** belirli bir **ortamdaki** optimal davranışını birçok deney yaparak öğrenmemizi sağlayan bir öğrenme tekniğidir. Bu ortamdaki ajanın tanımlanmış bir **hedefi**, ve bir **ödül işlevi**.

## Ortam

Basitlik açısından Peter'ın dünyasının şu boyutlarda kare bir tahta olduğunu düşünelim: `width` x `height`, şöyle:

![Peter'ın Ortamı](../../../../translated_images/tr/environment.40ba3cb66256c93f.webp)

Bu tahtadaki her hücre şunlardan biri olabilir:

* **zemin**, Peter ve diğer canlıların üzerinde yürüyebileceği.
* **su**, üzerinde elbette yürüyemeyeceğiniz.
* bir **ağaç** veya **çimen**, dinlenebileceğiniz bir yer.
* bir **elma**, Peter'ın kendisini beslemek için bulmaktan mutluluk duyacağı bir şeyi temsil eder.
* bir **kurt**, tehlikelidir ve kaçınılmalıdır.

Ayrı bir Python modülü vardır: [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py). Bu modül, bu ortamla çalışacak kodu içerir. Bu kod kavramlarımızı anlamak açısından önemli olmadığından modülü içe aktaracak ve örnek tahtayı oluşturmak için kullanacağız (kod bloğu 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Bu kod, yukarıdakine benzer bir ortam görseli yazdırmalıdır.

## Eylemler ve politika

Örneğimizde Peter'ın amacı, kurttan ve diğer engellerden kaçınırken bir elma bulmak olacaktır. Bunun için elmayı bulana kadar etrafta dolaşabilir.

Dolayısıyla her konumda şu eylemlerden birini seçebilir: yukarı, aşağı, sol ve sağ.

Bu eylemleri bir sözlük olarak tanımlayacak ve bunları karşılık gelen koordinat değişimi çiftleriyle eşleyeceğiz. Örneğin sağa gitmek (`R`) bir çifte karşılık gelir `(1,0)`. (kod bloğu 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Özetle, bu senaryonun stratejisi ve hedefi şöyledir:

- **Ajanımızın**, olan (Peter'ın) stratejisi, sözde bir **politika**. Politika, herhangi bir durumda eylemi döndüren bir işlevdir. Bizim durumumuzda problem durumu, oyuncunun mevcut konumunu da içeren tahta ile temsil edilir.

- **Pekiştirmeli öğrenmenin**, amacı, sonunda problemi verimli biçimde çözmemizi sağlayacak iyi bir politika öğrenmektir. Ancak başlangıç noktası olarak, adı **rastgele yürüyüş**.

## Rastgele yürüyüş

Önce rastgele yürüyüş stratejisi uygulayarak problemimizi çözelim. Rastgele yürüyüşte, elmaya ulaşana kadar izin verilen eylemler arasından sonraki eylemi rastgele seçeriz (kod bloğu 3).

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

    Çağrısı `walk` ilgili yolun uzunluğunu döndürmelidir; bu uzunluk her çalıştırmada değişebilir. 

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

    Bir yolun ortalama uzunluğunun yaklaşık 30-40 adım olduğunu unutmayın. En yakın elmaya olan ortalama mesafenin yaklaşık 5-6 adım olduğu düşünüldüğünde bu oldukça fazladır.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Ödül işlevi

Politikamızı daha akıllı hâle getirmek için hangi hamlelerin diğerlerinden "daha iyi" olduğunu anlamamız gerekir. Bunun için hedefimizi tanımlamamız gerekir.

Hedef, bir **ödül işlevi**, cinsinden tanımlanabilir; bu işlev her durum için bir puan değeri döndürür. Sayı ne kadar yüksekse ödül de o kadar iyidir. (kod bloğu 5)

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

Ödül işlevleriyle ilgili ilginç bir nokta, çoğu durumda *oyunun sonunda kayda değer bir ödül almamızdır*. Bu, algoritmamızın oyunun sonunda pozitif ödüle götüren "iyi" adımları bir şekilde hatırlaması ve bunların önemini artırması gerektiği anlamına gelir. Benzer şekilde, kötü sonuçlara götüren tüm hamlelerin teşvik edilmemesi gerekir.

## Q-Öğrenme

Burada ele alacağımız algoritmanın adı **Q-Öğrenme**. Bu algoritmada politika, bir (veya bir veri yapısı) olarak adlandırılan bir işlevle tanımlanır: **Q-Tablosu**. Belirli bir durumdaki eylemlerin her birinin "iyiliğini" kaydeder.

Q-Tablosu olarak adlandırılır; çünkü bunu bir tablo veya çok boyutlu dizi olarak göstermek çoğu zaman kullanışlıdır. Tahtamızın boyutları `width` x `height`olduğundan Q-Tablosunu şu şekle sahip bir numpy dizisiyle temsil edebiliriz: `width` x `height` x `len(actions)`: (kod bloğu 6)

```python
Q = np.ones((width,height,len(actions)),dtype=np.float)*1.0/len(actions)
```

Q-Tablosundaki tüm değerleri eşit bir değerle, bizim durumumuzda 0.25 ile başlattığımıza dikkat edin. Bu, "rastgele yürüyüş" politikasına karşılık gelir; çünkü her durumda tüm hamleler eşit derecede iyidir. Q-Tablosunu tahtada görselleştirmek için `plot` işlevine aktarabiliriz: `m.plot(Q)`.

![Peter'ın Ortamı](../../../../translated_images/tr/env_init.04e8f26d2d60089e.webp)

Her hücrenin merkezinde, tercih edilen hareket yönünü gösteren bir "ok" bulunur. Tüm yönler eşit olduğundan bir nokta gösterilir.

Şimdi simülasyonu çalıştırmamız, ortamımızı keşfetmemiz ve Q-Tablosu değerlerinin daha iyi bir dağılımını öğrenmemiz gerekiyor. Bu, elmaya giden yolu çok daha hızlı bulmamızı sağlayacak.

## Q-Öğrenmenin Özü: Bellman Denklemi

Hareket etmeye başladığımızda her eylemin karşılık gelen bir ödülü olur; yani teorik olarak en yüksek anlık ödüle göre sonraki eylemi seçebiliriz. Ancak çoğu durumda hamle, elmaya ulaşma hedefimizi gerçekleştirmez ve dolayısıyla hangi yönün daha iyi olduğuna hemen karar veremeyiz.

> Önemli olanın anlık sonuç değil, simülasyonun sonunda elde edeceğimiz nihai sonuç olduğunu unutmayın.

Bu gecikmeli ödülü hesaba katmak için **[dinamik programlama](https://en.wikipedia.org/wiki/Dynamic_programming)**, ilkelerini kullanmamız gerekir; bu ilkeler problemimizi özyinelemeli biçimde ele almamızı sağlar.

Şu anda şu durumda olduğumuzu varsayalım: *s*, ve sonraki duruma *s'*. geçmek istiyoruz. Bunu yaptığımızda anlık ödül *r(s,a)*, ile ödül işlevi tarafından tanımlanan bir miktar gelecekteki ödül alırız. Q-Tablosunun her eylemin "çekiciliğini" doğru yansıttığını varsayarsak, *s'* durumunda en yüksek *a* değerine karşılık gelen eylemi seçeriz: *Q(s',a')*. Dolayısıyla *s* durumunda elde edebileceğimiz en iyi olası gelecek ödül şöyle tanımlanır: `max`<sub>a'</sub>*Q(s',a')* (buradaki maksimum, olası tüm eylemler üzerinden hesaplanır *a'* durumundaki *s'*).

Bu, **Bellman formülünü** şu durumda Q-Tablosunun değerini hesaplamak için verir: *s*, verilen eylem *a*:

<img src="../../../../translated_images/tr/bellman-equation.7c0c4c722e5a6b7c.webp"/>

Burada γ, sözde **iskonto katsayısıdır** ve mevcut ödülü gelecekteki ödüle kıyasla ne ölçüde tercih etmeniz gerektiğini ya da tersini belirler.

## Öğrenme Algoritması

Yukarıdaki denklemle artık öğrenme algoritmamız için sözde kod yazabiliriz:

* Tüm durumlar ve eylemler için Q Q-Tablosunu eşit sayılarla başlat
* Öğrenme oranını α ← 1 olarak ayarla
* Simülasyonu birçok kez yinele
   1. Rastgele bir konumdan başla
   1. Yinele
        1. Bir eylem seç *a* şu durumdaki *s*
        2. Yeni bir duruma geçerek eylemi gerçekleştir *s'*
        3. Oyunun bitiş koşuluyla karşılaşırsak veya toplam ödül çok küçükse simülasyondan çık  
        4. Ödülü hesapla *r* yeni durumda
        5. Q-İşlevini Bellman denklemine göre güncelle: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Toplam ödülü güncelle ve α değerini azalt.

## Keşif ve sömürü

Yukarıdaki algoritmada 2.1. adımda bir eylemi tam olarak nasıl seçmemiz gerektiğini belirtmedik. Eylemi rastgele seçersek ortamı rastgele **keşfederiz** ve normalde gitmeyeceğimiz bölgeleri keşfederken sık sık ölmemiz de olasıdır. Alternatif bir yaklaşım, zaten bildiğimiz Q-Tablosu değerlerini **kullanmak** ve böylece en iyi eylemi seçmek olur (daha yüksek Q-Tablosu değeriyle) şu durumdaki *s*. Ancak bu, diğer durumları keşfetmemizi engeller ve en iyi çözümü bulamamamız olasıdır.

Bu nedenle en iyi yaklaşım, keşif ile sömürü arasında denge kurmaktır. Bu, şu durumda eylemi seçerek yapılabilir: *s* Q-Tablosundaki değerlerle orantılı olasılıklarla. Başlangıçta Q-Tablosu değerleri aynı olduğundan bu, rastgele seçime karşılık gelir; ancak ortamımız hakkında daha fazla şey öğrendikçe, ajanın zaman zaman keşfedilmemiş bir yolu seçmesine izin verirken optimal rotayı izleme olasılığımız artar.

## Python uygulaması

Artık öğrenme algoritmasını uygulamaya hazırız. Bunun öncesinde, Q-Tablosundaki rastgele sayıları karşılık gelen eylemler için olasılık vektörüne dönüştürecek bir işleve de ihtiyacımız var.

1. Bir işlev oluşturun `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Orijinal vektöre birkaç `eps` ekliyoruz; böylece vektörün tüm bileşenlerinin aynı olduğu başlangıç durumunda sıfıra bölme hatasını önlüyoruz.

Öğrenme algoritmasını 5000 deney boyunca çalıştırın; bunlara **epok**: (kod bloğu 8)
```python
    for epoch in range(5000):
    
        # Pick initial point
        m.random_start()
        
        # Start travelling
        n=0
        cum_reward = 0
        while True:
            x,y = m.human
            v = probs(Q[x,y])
            a = random.choices(list(actions),weights=v)[0]
            dpos = actions[a]
            m.move(dpos,check_correctness=False) # we allow player to move outside the board, which terminates episode
            r = reward(m)
            cum_reward += r
            if r==end_reward or cum_reward < -1000:
                lpath.append(n)
                break
            alpha = np.exp(-n / 10e5)
            gamma = 0.5
            ai = action_idx[a]
            Q[x,y,ai] = (1 - alpha) * Q[x,y,ai] + alpha * (r + gamma * Q[x+dpos[0], y+dpos[1]].max())
            n+=1
```

Bu algoritmayı çalıştırdıktan sonra Q-Tablosu, her adımdaki farklı eylemlerin çekiciliğini tanımlayan değerlerle güncellenmiş olmalıdır. Her hücrede, istenen hareket yönünü gösterecek bir vektör çizerek Q-Tablosunu görselleştirmeyi deneyebiliriz. Basitlik açısından ok ucu yerine küçük bir daire çiziyoruz.

<img src="../../../../translated_images/tr/learned.ed28bcd8484b5287.webp"/>

## Politikayı denetleme

Q-Tablosu her durumdaki her eylemin "çekiciliğini" listelediğinden, onu kullanarak dünyamızda verimli bir gezinme tanımlamak oldukça kolaydır. En basit durumda, Q-Tablosundaki en yüksek değere karşılık gelen eylemi seçebiliriz: (kod bloğu 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Yukarıdaki kodu birkaç kez denerseniz bazen "takıldığını" fark edebilir ve kodu durdurmak için not defterindeki STOP düğmesine basmanız gerekebilir. Bunun nedeni, iki durumun optimal Q-Değeri açısından birbirini "gösterdiği" durumların oluşabilmesi ve bu durumda ajanın bu durumlar arasında sonsuza kadar gidip gelmesidir.

## 🚀Meydan okuma

> **Görev 1:** Şunu değiştirin: `walk` işlevini, yolun maksimum uzunluğunu belirli sayıda adımla sınırlayacak şekilde değiştirin (örneğin 100), böylece yukarıdaki kodun zaman zaman bu değeri döndürdüğünü görebilirsiniz.

> **Görev 2:** Şunu değiştirin: `walk` işlevini, daha önce bulunduğu yerlere geri dönmeyecek şekilde değiştirin. Bu, `walk` öğesinin döngüye girmesini önler; ancak ajan yine de kaçamayacağı bir yerde "kapana kısılmış" durumda kalabilir.

## Navigasyon

Daha iyi bir navigasyon politikası, eğitim sırasında kullandığımız ve sömürü ile keşfi birleştiren politikadır. Bu politikada her eylemi, Q-Tablosu'ndaki değerlerle orantılı belirli bir olasılıkla seçeriz. Bu strateji yine de ajanın daha önce keşfettiği bir konuma geri dönmesine yol açabilir; ancak aşağıdaki koddan görebileceğiniz gibi, hedef konuma giden ortalama yolun çok kısa olmasını sağlar (unutmayın, `print_statistics` simülasyonu 100 kez çalıştırır): (10. kod bloğu)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Bu kodu çalıştırdıktan sonra, önceki duruma göre çok daha kısa, 3-6 aralığında bir ortalama yol uzunluğu elde etmelisiniz.

## Öğrenme sürecini inceleme

Daha önce de belirttiğimiz gibi öğrenme süreci, keşif ile problem uzayının yapısı hakkında edinilen bilginin kullanımı arasında bir dengedir. Öğrenme sürecinin (ajanın hedefe giden kısa bir yol bulmasına yardımcı olma becerisi) geliştiğini gördük; ancak öğrenme sürecinde ortalama yol uzunluğunun nasıl değiştiğini gözlemlemek de ilginçtir:

<img src="../../../../translated_images/tr/lpathlen1.0534784add58d4eb.webp"/>

Öğrenilenleri şöyle özetleyebiliriz:

- **Ortalama yol uzunluğu artar**. Burada gördüğümüz üzere, ortalama yol uzunluğu başlangıçta artar. Bunun nedeni muhtemelen çevre hakkında hiçbir şey bilmediğimizde tehlikeli durumlara, suya veya kurda denk gelme olasılığımızın yüksek olmasıdır. Daha fazla şey öğrendikçe ve bu bilgiyi kullanmaya başladıkça çevreyi daha uzun süre keşfedebiliriz, ancak elmaların nerede olduğunu hâlâ pek iyi bilmiyoruz.

- **Daha fazla öğrendikçe yol uzunluğu azalır**. Yeterince öğrendiğimizde ajanın hedefe ulaşması kolaylaşır ve yol uzunluğu azalmaya başlar. Ancak keşfe hâlâ açık olduğumuzdan, çoğu zaman en iyi yoldan sapıp yeni seçenekleri keşfederiz; bu da yolu en uygun olandan daha uzun hâle getirir.

- **Uzunluk aniden artar**. Bu grafikte gözlemlediğimiz bir başka şey de, uzunluğun bir noktada aniden artmasıdır. Bu, sürecin stokastik doğasını ve Q-Tablosu katsayılarını yeni değerlerle üzerine yazarak zaman zaman "bozabileceğimizi" gösterir. Bu durum, öğrenme oranı düşürülerek mümkün olduğunca azaltılmalıdır (örneğin eğitimin sonuna doğru Q-Tablosu değerlerini yalnızca küçük miktarlarda değiştiririz).

Genel olarak, öğrenme sürecinin başarısı ve kalitesinin öğrenme oranı, öğrenme oranının azalması ve iskonto faktörü gibi parametrelere önemli ölçüde bağlı olduğunu unutmamak gerekir. Bunlara çoğunlukla **hiperparametreler**, denir; bunları eğitim sırasında optimize ettiğimiz **parametrelerden**, ayırt etmek için (örneğin Q-Table katsayıları). En iyi hiperparametre değerlerini bulma süreci **hiperparametre optimizasyonu**, olarak adlandırılır ve ayrı bir konuyu hak eder.

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Ödev 
[Daha Gerçekçi Bir Dünya](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->