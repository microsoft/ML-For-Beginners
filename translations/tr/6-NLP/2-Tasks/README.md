# Yaygın doğal dil işleme görevleri ve teknikleri

Çoğu *doğal dil işleme* görevinde işlenecek metin parçalara ayrılmalı, incelenmeli ve sonuçlar kurallarla ve veri kümeleriyle birlikte saklanmalı ya da karşılaştırılmalıdır. Bu görevler, programcının metindeki terimlerin ve sözcüklerin _anlamını_ ya da _amacını_ ya da yalnızca _sıklığını_ belirlemesini sağlar.

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Metin işlemede kullanılan yaygın teknikleri keşfedelim. Makine öğrenimiyle birlikte kullanıldığında bu teknikler, büyük miktardaki metni verimli bir şekilde analiz etmenize yardımcı olur. Ancak bu görevlerde ML uygulamadan önce, bir NLP uzmanının karşılaştığı sorunları anlayalım.

## NLP'de yaygın görevler

Üzerinde çalıştığınız bir metni analiz etmenin farklı yolları vardır. Yapabileceğiniz görevler sayesinde metni anlayabilir ve sonuçlar çıkarabilirsiniz. Bu görevleri genellikle belirli bir sırayla gerçekleştirirsiniz.

### Sözcüklere ayırma

Çoğu NLP algoritmasının muhtemelen ilk yapması gereken şey, metni belirteçlere veya sözcüklere ayırmaktır. Kulağa basit gelse de noktalama işaretlerini ve farklı dillerin sözcük ve cümle ayraçlarını hesaba katmak işi karmaşıklaştırabilir. Sınırları belirlemek için çeşitli yöntemler kullanmanız gerekebilir.

![sözcüklere ayırma](../../../../translated_images/tr/tokenization.1641a160c66cd2d9.webp)
> Şu eserden bir cümlenin sözcüklere ayrılması: **Pride and Prejudice**. İnfografik: [Jen Looper](https://twitter.com/jenlooper)

### Vektör gösterimleri

[Sözcük vektörleri](https://wikipedia.org/wiki/Word_embedding) metin verilerinizi sayısal biçime dönüştürmenin bir yoludur. Vektör gösterimleri, benzer anlamdaki ya da birlikte kullanılan sözcüklerin aynı kümelerde yer alacağı şekilde oluşturulur.

![sözcük vektörleri](../../../../translated_images/tr/embedding.2cf8953c4b3101d1.webp)
> “Sinirlerinize büyük saygı duyuyorum; onlar benim eski dostlarım.” - Şu eserden bir cümlenin sözcük vektörleri: **Pride and Prejudice**. İnfografik: [Jen Looper](https://twitter.com/jenlooper)

✅ Şunu deneyin: [bu ilgi çekici aracı](https://projector.tensorflow.org/) sözcük vektörlerini denemek için kullanabilirsiniz. Bir sözcüğe tıkladığınızda benzer sözcük kümeleri gösterilir: 'oyuncak'; 'disney', 'lego', 'playstation' ve 'konsol' sözcükleriyle kümelenir.

### Sözdizimsel çözümleme ve sözcük türü etiketleme

Belirteçlere ayrılmış her sözcük, isim, fiil veya sıfat gibi bir sözcük türüyle etiketlenebilir. Cümle `the quick red fox jumped over the lazy brown dog` POS etiketlemesinde fox = isim, jumped = fiil olarak etiketlenebilir.

![sözdizimsel çözümleme](../../../../translated_images/tr/parse.d0c5bbe1106eae8f.webp)

> Şu eserden bir cümlenin sözdizimsel çözümlemesi: **Pride and Prejudice**. İnfografik: [Jen Looper](https://twitter.com/jenlooper)

Sözdizimsel çözümleme, bir cümlede hangi sözcüklerin birbiriyle ilişkili olduğunu belirlemektir; örneğin `the quick red fox jumped` bir sıfat-isim-fiil dizisidir ve şu `lazy brown dog` dizisinden ayrıdır.  

### Sözcük ve ifade sıklıkları

Büyük bir metin bütününü analiz ederken yararlı bir yöntem, ilgi duyulan her sözcük veya ifadenin sözlüğünü oluşturmak ve bunların ne sıklıkta geçtiğini belirlemektir. İfadenin `the quick red fox jumped over the lazy brown dog` sözcük sıklığı 2'dir.

Sözcük sıklıklarını saydığımız örnek bir metne bakalım. Rudyard Kipling'in The Winners adlı şiirinde şu dize yer alır:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

İfade sıklıkları gerektiğinde büyük/küçük harfe duyarlı ya da duyarsız olabileceğinden, ifade `a friend` 2 kez geçer ve `the` 6 kez geçer; `travels` ise 2'dir.

### N-gramlar

Bir metin, belirli uzunlukta sözcük dizilerine bölünebilir: tek sözcüklü bir (tekli), iki sözcüklü (ikili), üç sözcüklü (üçlü) ya da herhangi sayıda sözcükten oluşan (n-gramlar).

Örneğin `the quick red fox jumped over the lazy brown dog` n-gram puanı 2 olan ifade, aşağıdaki n-gramları oluşturur:

1. çevik kızıl 
2. kızıl tilki 
3. tilki atladı
4. atladı üzerinden 
5. üzerinden tembel 
6. tembel kahverengi 
7. kahverengi köpek 
8. köpek 
9. kahverengi köpek

Bunu cümlenin üzerinde kayan bir kutu olarak görselleştirmek daha kolay olabilir. İşte 3 sözcüklü n-gramlar için örnek; her cümlede n-gram kalın yazılmıştır:

1.   <u>**çevik kızıl tilki**</u> üzerinden atladı tembel kahverengi köpek
2.   çevik **<u>kızıl tilki üzerinden</u>** atladı tembel kahverengi köpek
3.   çevik kızıl **<u>tilki üzerinden atladı</u>** tembel kahverengi köpek
4.   çevik kızıl tilki **<u>üzerinden atladı tembel</u>** kahverengi köpek
5.   çevik kızıl tilki üzerinden **<u>atladı tembel kahverengi</u>** köpek
6.   çevik kızıl tilki üzerinden atladı **<u>tembel kahverengi</u>** köpek
7.   çevik kızıl tilki üzerinden atladı tembel <u>**kahverengi köpek**</u> köpek
8.   çevik kızıl tilki üzerinden atladı tembel kahverengi **<u>köpek</u>**

![kayan n-gram penceresi](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> 3 n-gram değerinin infografiği: [Jen Looper](https://twitter.com/jenlooper)

### İsim öbeği çıkarımı

Çoğu cümlede, cümlenin öznesi ya da nesnesi olan bir isim bulunur. İngilizcede bu isimden önce genellikle 'a', 'an' veya 'the' geldiği için ismi belirlemek kolaydır. Bir cümlenin anlamını kavramaya çalışırken 'isim öbeğini çıkararak' cümlenin öznesini ya da nesnesini belirlemek, NLP'de yaygın bir görevdir.

✅ “Saati, yeri, bakışı ya da temeli atan sözleri tam olarak hatırlayamıyorum. Çok uzun zaman önceydi. Başladığımı anlamadan önce işin içindeydim.” cümlesindeki isim öbeklerini belirleyebilir misiniz?

Cümlede `the quick red fox jumped over the lazy brown dog` 2 isim öbeği vardır: **çevik kızıl tilki** ve **tembel kahverengi köpek**.

### Duygu analizi

Bir cümle ya da metin, ne kadar *olumlu* ya da *olumsuz* olduğuna göre duygu bakımından analiz edilebilir. Duygu, *kutupluluk* ve *nesnellik/öznellik*. Kutupluluk -1,0 ile 1,0 arasında ölçülür (olumsuzdan olumluya) ve 0,0 ile 1,0 arasında (en nesnelden en öznele).

✅ Daha sonra makine öğrenimini kullanarak duygu durumunu belirlemenin farklı yolları olduğunu öğreneceksiniz; ancak yöntemlerden biri, bir insan uzmanın olumlu ya da olumsuz olarak sınıflandırdığı sözcük ve ifadelerden oluşan bir listeye sahip olmak ve bu modeli metne uygulayarak bir kutupluluk puanı hesaplamaktır&#46; Bunun bazı durumlarda işe yarayıp diğerlerinde daha az işe yarayabileceğini görebiliyor musunuz?

NLP araçları, onları oluşturmak için kullanılan metinlerden örüntüler öğrenir; bu nedenle diller, lehçeler ve kültürel bağlamlar arasında farklı sonuçlar verebilir&#46; Duygu puanı; alaycılığı, deyimleri, olumsuzlamayı veya konuşmanın çevresini gözden kaçırabilir&#46; Puanı bir kişi hakkında hüküm olarak değil, araştırmaya değer bir ipucu olarak değerlendirin&#46;

### Çekim

Çekim, bir sözcüğün tekilini veya çoğulunu elde etmenizi sağlar&#46;

### Lemmatizasyon

Bir *lemma* bir sözcük kümesinin kök ya da madde başı biçimidir; örneğin *uçtu*, *uçar*, *uçuyor* fiilinin lemmaları *uçmak*.

NLP araştırmacıları için kullanılabilecek yararlı veritabanları da vardır; özellikle&#58;

### WordNet

[WordNet](https://wordnet.princeton.edu/) birçok farklı dildeki her sözcük için sözcükler, eş anlamlılar, zıt anlamlılar ve daha pek çok ayrıntıyı içeren bir veritabanıdır&#46; Çeviriler, yazım denetleyicileri veya herhangi türden dil araçları geliştirmeye çalışırken son derece yararlıdır&#46;

## NLP Kütüphaneleri

Neyse ki bu tekniklerin tümünü kendiniz oluşturmanız gerekmez; doğal dil işleme veya makine öğrenimi konusunda uzmanlaşmamış geliştiricilerin de kolayca kullanabileceği mükemmel Python kütüphaneleri vardır&#46; Sonraki derslerde bunlarla ilgili daha fazla örnek göreceksiniz; burada ise bir sonraki görevde işinize yarayacak bazı örnekleri öğreneceksiniz&#46;

### Alıştırma &#45; `TextBlob` kütüphanesini kullanma

Bu tür görevleri yerine getirmek için yararlı API&#39;ler içerdiğinden TextBlob adlı bir kütüphane kullanalım&#46; TextBlob, &#34;devlerin omuzlarında yükselir&#58; [NLTK](https://nltk.org) ve [pattern](https://github.com/clips/pattern)ile iyi çalışır&#46;&#34; API&#39;sinde kayda değer miktarda makine öğrenimi yerleşik olarak bulunur&#46;

> Not&#58; Kullanışlı bir [Hızlı Başlangıç](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) kılavuzu TextBlob için mevcuttur ve deneyimli Python geliştiricilerine önerilir 

Belirlemeye çalışırken *isim öbeklerini*, TextBlob, isim öbeklerini bulmak için çeşitli çıkarıcı seçenekleri sunar&#46; 

1. Şuna göz atın&#58; `ConllExtractor`.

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

    > Burada neler oluyor? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) &#34;ConLL&#45;2000 eğitim derlemiyle eğitilmiş öbek ayrıştırmayı kullanan bir isim öbeği çıkarıcısıdır&#46;&#34; ConLL&#45;2000, Hesaplamalı Doğal Dil Öğrenimi Konferansı&#39;nın 2000 yılındaki etkinliğini ifade eder&#46; Konferans, her yıl zorlu bir NLP sorununu ele alan bir çalıştaya ev sahipliği yapıyordu; 2000 yılındaki konu, isim öbeklerinin parçalarına ayrılmasıydı&#46; Wall Street Journal üzerinde bir model eğitildi; &#34;15&#45;18&#46; bölümler eğitim verisi olarak kullanıldı (211727 belirteç) ve 20&#46; bölüm test verisi olarak kullanıldı (47377 belirteç)&#34;&#46; Şunları okuyabilirsiniz&#58; [ortak görev makalesini](https://aclanthology.org/W00-0726/) ve [sonuçları](https://ifarm.nl/erikt/research/np-chunking.html).

### Görev &#45; botunuzu NLP ile geliştirin

Önceki derste çok basit bir soru&#45;cevap botu oluşturdunuz&#46; Şimdi, girdinizin duygu durumunu analiz edip bu duygu durumuna uygun bir yanıt yazdırarak Marvin&#39;i biraz daha anlayışlı hâle getireceksiniz&#46; Ayrıca bir `noun_phrase` belirlemeniz ve bu konu hakkında soru sormanız gerekecek&#46;

Daha iyi bir sohbet botu oluştururken izleyeceğiniz adımlar&#58;

1. Kullanıcıya botla nasıl etkileşim kuracağını açıklayan yönergeleri yazdırın
2. Döngüyü başlatın 
   1. Kullanıcı girdisini alın
   2. Kullanıcı çıkmak istediyse döngüden çıkın
   3. Kullanıcı girdisini işleyin ve uygun duygu durumu yanıtını belirleyin
   4. Duygu durumunda bir isim öbeği algılanırsa onu çoğullaştırın ve bu konu hakkında daha fazla bilgi isteyin
   5. Yanıtı yazdırın
3. 2&#46; adıma geri dönün

TextBlob kullanarak duygu durumunu belirleyen kod parçacığı aşağıdadır&#46; Yalnızca dört *derece* duygu durumu yanıtı (vardır; isterseniz daha fazlasını ekleyebilirsiniz):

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

Size yol göstermesi için örnek bir çıktı aşağıda verilmiştir (kullanıcı girdisi, başında şu işaretin bulunduğu satırlardadır&#58; >):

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

Görev için olası bir çözüm&#58; [burada](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Bilgi Kontrolü

1. Sizce anlayışlı yanıtlar, botun onları gerçekten anladığını düşünmeleri için birilerini &#39;kandırabilir&#39; mi?
2. İsim öbeğini belirlemek botu daha &#39;inandırıcı&#39; yapar mı?
3. Bir cümleden &#39;isim öbeği&#39; çıkarmak neden yararlı olabilir?

---

Önceki bilgi kontrolündeki botu uygulayın ve bir arkadaşınızla deneyin&#46; Onu kandırabilir mi? Botunuzu daha &#39;inandırıcı&#39; hâle getirebilir misiniz?

## 🚀Görev

Önceki bilgi kontrolündeki bir görevi seçip uygulamaya çalışın&#46; Botu bir arkadaşınızla deneyin&#46; Onu kandırabilir mi? Botunuzu daha &#39;inandırıcı&#39; hâle getirebilir misiniz?

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Gözden Geçirme ve Bireysel Çalışma

Önümüzdeki birkaç derste duygu durumu analizi hakkında daha fazla bilgi edineceksiniz&#46; Bu ilginç tekniği şu makaleler gibi kaynaklarda araştırın&#58; [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Ödev 

[Bir bota karşılık vermeyi öğretin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->