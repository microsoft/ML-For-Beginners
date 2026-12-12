# Yaygın doğal dil işleme görevleri ve teknikleri

Çoğu *doğal dil işleme* görevinde, işlenecek metnin parçalara ayrılması, incelenmesi ve sonuçların kurallarla ve veri kümeleriyle birlikte saklanması ya da karşılaştırılması gerekir. Bu görevler, programcının şu sonuçları çıkarmasını sağlar: _anlamını_ ya da _amacını_ ya da yalnızca _terimlerin_ ve bir metindeki sözcüklerin sıklığını.

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Metin işlemede kullanılan yaygın teknikleri keşfedelim. Makine öğrenimiyle birleştirilen bu teknikler, büyük miktarda metni verimli bir şekilde analiz etmenize yardımcı olur. Ancak bu görevlere makine öğrenimini uygulamadan önce, bir doğal dil işleme uzmanının karşılaştığı sorunları anlayalım.

## Doğal dil işlemede yaygın görevler

Üzerinde çalıştığınız bir metni analiz etmenin farklı yolları vardır. Gerçekleştirebileceğiniz görevler sayesinde metni anlayabilir ve sonuçlar çıkarabilirsiniz. Bu görevleri genellikle belli bir sırayla yerine getirirsiniz.

### Belirteçlere ayırma

Çoğu doğal dil işleme algoritmasının yapması gereken ilk şey, metni belirteçlere ya da sözcüklere ayırmaktır. Bu kulağa basit gelse de noktalama işaretlerini ve farklı dillerin sözcük ve cümle ayırıcılarını hesaba katmak işi zorlaştırabilir. Sınırları belirlemek için çeşitli yöntemler kullanmanız gerekebilir.

![belirteçlere ayırma](../../../../translated_images/tr/tokenization.1641a160c66cd2d9.webp)
> ...den bir cümlenin belirteçlere ayrılması **Gurur ve Önyargı**. İnfografik: [Jen Looper](https://twitter.com/jenlooper)

### Gömme vektörleri

[Sözcük gömme vektörleri](https://wikipedia.org/wiki/Word_embedding) metin verilerinizi sayısal biçime dönüştürmenin bir yoludur. Gömme vektörleri, benzer anlama gelen ya da birlikte kullanılan sözcüklerin bir araya kümeleneceği şekilde oluşturulur.

![sözcük gömme vektörleri](../../../../translated_images/tr/embedding.2cf8953c4b3101d1.webp)
> “Sinirlerinize büyük saygı duyuyorum; onlar benim eski dostlarım.” - ... cümlesine ait sözcük gömme vektörleri: **Gurur ve Önyargı**. İnfografik: [Jen Looper](https://twitter.com/jenlooper)

✅ Deneyin: [bu ilginç aracı](https://projector.tensorflow.org/) sözcük gömme vektörlerini keşfetmek için kullanın. Bir sözcüğe tıkladığınızda benzer sözcüklerden oluşan kümeler gösterilir: “oyuncak”; “disney”, “lego”, “playstation” ve “konsol” sözcükleriyle kümelenir.

### Ayrıştırma ve Sözcük Türü Etiketleme

Belirteçlere ayrılmış her sözcük; isim, fiil ya da sıfat gibi bir sözcük türüyle etiketlenebilir. Cümledeki `the quick red fox jumped over the lazy brown dog` tilki = isim, zıpladı = fiil şeklinde sözcük türü etiketleri bulunabilir.

![ayrıştırma](../../../../translated_images/tr/parse.d0c5bbe1106eae8f.webp)

> ...den bir cümlenin ayrıştırılması **Gurur ve Önyargı**. İnfografik: [Jen Looper](https://twitter.com/jenlooper)

Ayrıştırma, bir cümledeki sözcüklerin birbiriyle nasıl ilişkili olduğunu belirlemektir; örneğin, `the quick red fox jumped` bir sıfat-isim-fiil dizisidir ve şu diziden ayrıdır: `lazy brown dog` dizi.  

### Sözcük ve İfade Sıklıkları

Büyük bir metin derlemesini analiz ederken, ilgilenilen her sözcük ya da ifadeyi ve bunların ne sıklıkta geçtiğini içeren bir sözlük oluşturmak yararlı bir yöntemdir. İfadenin `the quick red fox jumped over the lazy brown dog` “the” sözcüğü için sözcük sıklığı 2'dir.

Sözcük sıklıklarını saydığımız örnek bir metne bakalım. Rudyard Kipling'in The Winners şiirinde şu dizeler yer alır:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

İfade sıklıkları gerektiğinde büyük-küçük harfe duyarlı ya da duyarsız olabildiğinden, ifadenin `a friend` sıklığı 2'dir ve `the` sıklığı 6'dır; ayrıca `travels` 2'dir.

### N-gramlar

Bir metin, belirli uzunlukta sözcük dizilerine ayrılabilir: tek bir sözcük (tekli n-gram)iki sözcük (ikili n-gram)üç sözcük (üçlü n-gram) ya da herhangi sayıda sözcük (n-gram).

Örneğin, `the quick red fox jumped over the lazy brown dog` 2 n-gram puanıyla aşağıdaki n-gramlar elde edilir:

1. hızlı 
2. hızlı kızıl 
3. kızıl tilki
4. tilki atladı 
5. atladı üzerinden 
6. üzerinden şu 
7. şu tembel 
8. tembel kahverengi 
9. kahverengi köpek

Bunu, cümlenin üzerinde kayan bir kutu olarak görselleştirmek daha kolay olabilir. İşte 3 sözcüklü n-gramlar için görünümü; her cümlede n-gram kalın yazılmıştır:

1.   <u>**şu hızlı kızıl**</u> tilki tembel kahverengi köpeğin üzerinden atladı
2.   şu **<u>hızlı kızıl tilki</u>** tembel kahverengi köpeğin üzerinden atladı
3.   şu hızlı **<u>kızıl tilki atladı</u>** tembel kahverengi köpeğin üzerinden
4.   şu hızlı kızıl **<u>tilki üzerinden atladı</u>** tembel kahverengi köpek
5.   şu hızlı kızıl tilki **<u>üzerinden atladı şu</u>** tembel kahverengi köpek
6.   şu hızlı kızıl tilki atladı **<u>üzerinden şu tembel</u>** kahverengi köpek
7.   şu hızlı kızıl tilki atladı üzerinden <u>**şu tembel kahverengi**</u> köpek
8.   şu hızlı kızıl tilki atladı üzerinden şu **<u>tembel kahverengi köpek</u>**

![kayan pencere n-gramları](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> 3 n-gram değeri: İnfografik: [Jen Looper](https://twitter.com/jenlooper)

### İsim öbeği çıkarımı

Çoğu cümlede, cümlenin öznesi ya da nesnesi olan bir isim bulunur. İngilizcede bu isimden önce çoğunlukla “a”, “an” ya da “the” gelir. Bir cümlenin öznesini ya da nesnesini “isim öbeğini çıkararak” belirlemek, cümlenin anlamını kavramaya çalışırken doğal dil işlemede sıkça kullanılan bir görevdir.

✅ “Saati, yeri, bakışı ya da temeli atan sözleri tam olarak belirleyemiyorum. Çok uzun zaman önceydi. Başladığımı fark etmeden önce işin ortasındaydım.” cümlesindeki isim öbeklerini belirleyebilir misiniz?

Cümlede `the quick red fox jumped over the lazy brown dog` 2 isim öbeği vardır: **hızlı kızıl tilki** ve **tembel kahverengi köpek**.

### Duygu analizi

Bir cümle ya da metin, duygusu ya da ne kadar *olumlu* ya da *olumsuz* olduğu açısından analiz edilebilir. Duygu, *kutupluluk* ve *nesnellik/öznellik*. Kutupluluk -1,0 ile 1,0 arasında ölçülür (olumsuzdan olumluya) ve 0,0 ile 1,0 arasında (en nesnelden en öznel olana.).

✅ Daha sonra makine öğrenimini kullanarak duygu durumunu belirlemenin farklı yolları olduğunu öğreneceksiniz; ancak yöntemlerden biri, insan uzmanlar tarafından olumlu veya olumsuz olarak sınıflandırılmış sözcük ve ifadelerden oluşan bir liste kullanıp bu modeli metne uygulayarak bir kutupluluk puanı hesaplamaktır&#46; Bunun bazı durumlarda işe yarayıp bazılarında daha az işe yarayacağını görebiliyor musunuz?

### Çekim

Çekim, bir sözcüğün tekil veya çoğul biçimini elde etmenizi sağlar&#46;

### Lemmatizasyon

Bir *lemma* bir sözcük kümesinin kök ya da baş sözcüğüdür; örneğin *flew*, *flies*, *flying* sözcükleri, *fly*.

NLP araştırmacıları için kullanılabilir başka yararlı veritabanları da vardır; özellikle&#58;

### WordNet

[WordNet](https://wordnet.princeton.edu/) pek çok farklı dildeki her sözcük için sözcükleri, eş anlamlılarını, zıt anlamlılarını ve daha birçok bilgiyi içeren bir veritabanıdır&#46; Çeviri, yazım denetleyicisi veya herhangi türde bir dil aracı geliştirirken son derece yararlıdır&#46;

## NLP Kütüphaneleri

Neyse ki bu tekniklerin tümünü kendiniz geliştirmeniz gerekmiyor&#46; Doğal dil işleme veya makine öğrenimi konusunda uzmanlaşmamış geliştiricilerin de bunlara çok daha kolay erişmesini sağlayan mükemmel Python kütüphaneleri mevcut&#46; Sonraki derslerde bunlara ilişkin daha fazla örnek göreceksiniz; burada ise bir sonraki görevde işinize yarayacak bazı örnekleri öğreneceksiniz&#46;

### Alıştırma &#45; `TextBlob` kütüphanesini kullanma

Bu tür görevleri yerine getirmeye yönelik kullanışlı API&#39;ler içerdiği için TextBlob adlı bir kütüphane kullanalım&#46; TextBlob, &#34;devlerin omuzlarında yükselir&#58; [NLTK](https://nltk.org) ve [pattern](https://github.com/clips/pattern)ile de uyumlu çalışır&#46;&#34; API&#39;sinde önemli miktarda makine öğrenimi özelliği bulunur&#46;

> Not&#58; Kullanışlı bir [Hızlı Başlangıç](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) kılavuzu TextBlob için mevcuttur ve deneyimli Python geliştiricilerine önerilir 

Belirlemeye çalışırken *isim öbeklerini*, TextBlob, isim öbeklerini bulmak için çeşitli ayrıştırıcı seçenekleri sunar&#46; 

1. Şuna bir göz atın&#58; `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > Burada neler oluyor? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) &#34;ConLL&#45;2000 eğitim derlemiyle eğitilmiş, öbek çözümlemesi kullanan bir isim öbeği çıkarıcısıdır&#46;&#34; ConLL&#45;2000, Hesaplamalı Doğal Dil Öğrenimi Konferansı&#39;nın 2000 yılında düzenlenen etkinliğini ifade eder&#46; Konferansta her yıl zorlu bir NLP sorununu ele alan bir çalıştay düzenleniyordu; 2000 yılında konu isim öbeklerinin belirlenmesiydi&#46; Wall Street Journal kullanılarak bir model eğitildi; eğitim verisi olarak &#34;15&#45;18&#46; bölümler (211727 belirteç) ve test verisi olarak 20&#46; bölüm (47377 belirteç)kullanıldı&#34;&#46; Kullanılan yöntemleri şurada görebilirsiniz&#58; [burada](https://www.clips.uantwerpen.be/conll2000/chunking/) ve [sonuçları](https://ifarm.nl/erikt/research/np-chunking.html).

### Görev &#45; botunuzu NLP ile geliştirme

Önceki derste çok basit bir soru&#45;cevap botu oluşturdunuz&#46; Şimdi girdinizdeki duygu durumunu analiz edip bu duyguya uygun bir yanıt yazdırarak Marvin&#39;i biraz daha empatik hale getireceksiniz&#46; Ayrıca bir `noun_phrase` belirleyip onun hakkında soru sormanız gerekecek&#46;

Daha iyi bir sohbet botu oluştururken izleyeceğiniz adımlar&#58;

1. Kullanıcıya botla nasıl etkileşim kuracağını açıklayan yönergeleri yazdırın
2. Döngüyü başlatın 
   1. Kullanıcı girdisini alın
   2. Kullanıcı çıkmak istediyse döngüden çıkın
   3. Kullanıcı girdisini işleyip uygun duygu yanıtını belirleyin
   4. Duygu analizinde bir isim öbeği saptanırsa onu çoğul hale getirip kullanıcıdan bu konu hakkında daha fazla bilgi isteyin
   5. Yanıtı yazdırın
3. 2&#46; adıma dönün

Aşağıda TextBlob kullanarak duygu durumunu belirleyen kod parçacığı yer alıyor&#46; Yalnızca dört *derece* duygu yanıtı (var; isterseniz daha fazla derece ekleyebilirsiniz):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Size yol göstermesi için örnek bir çıktı aşağıda verilmiştir (kullanıcı girdileri, şu karakterle başlayan satırlardadır >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

Görevin olası çözümlerinden biri [burada](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Bilgi Kontrolü

1. Sizce empatik yanıtlar, birinin botun onu gerçekten anladığını düşünmesini sağlayabilir mi?
2. İsim öbeğini belirlemek botu daha &#34;inandırıcı&#34; hale getiriyor mu?
3. Bir cümleden &#34;isim öbeği&#34; çıkarmak neden yararlı olabilir?

---

Botu önceki bilgi kontrolü etkinliğinde uygulayın ve bir arkadaşınızla deneyin&#46; Onu kandırabilir mi? Botunuzu daha &#34;inandırıcı&#34; hale getirebilir misiniz?

## 🚀Meydan Okuma

Önceki bilgi kontrolündeki bir görevi seçip uygulamaya çalışın&#46; Botu bir arkadaşınızla deneyin&#46; Onu kandırabilir mi? Botunuzu daha &#34;inandırıcı&#34; hale getirebilir misiniz?

## [Ders sonrası sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Gözden Geçirme ve Bireysel Çalışma

Sonraki birkaç derste duygu analizi hakkında daha fazla bilgi edineceksiniz&#46; Bu ilginç tekniği şu tür makalelerden araştırın&#58; [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Ödev 

[Karşılıklı konuşan bir bot oluştur](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->