# ML ile çeviri ve duygu analizi

Önceki derslerde, temel bir bot oluşturmak için `TextBlob`, isim öbeği çıkarma gibi temel NLP görevlerini gerçekleştirmek üzere arka planda ML kullanan bir kitaplık öğrendiniz. Hesaplamalı dilbilimdeki bir diğer önemli zorluk, bir cümlenin bir konuşma ya da yazı dilinden başka bir dile doğru biçimde _çevrilmesidir_ .

## [Ders öncesi sınav](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Çeviri, binlerce dilin bulunması ve her dilin birbirinden çok farklı dil bilgisi kurallarına sahip olabilmesi nedeniyle daha da zorlaşan, oldukça güç bir problemdir. Yaklaşımlardan biri, İngilizce gibi bir dilin biçimsel dil bilgisi kurallarını dile bağımlı olmayan bir yapıya dönüştürmek ve ardından bu yapıyı başka bir dile dönüştürerek çeviri yapmaktır. Bu yaklaşımda şu adımları izlersiniz:

1. **Tanımlama**. Girdi dilindeki sözcükleri isim, fiil vb. olarak tanımlayın veya etiketleyin.
2. **Çeviri oluşturma**. Her sözcüğün hedef dil biçimindeki doğrudan çevirisini üretin.

### Örnek cümle: İngilizceden İrlandacaya

'İngilizcede' _Kendimi mutlu hissediyorum_ cümlesi, şu sırayla dizilmiş üç sözcükten oluşur:

- **özne** (Ben)
- **fiil** (hissediyorum)
- **sıfat** (mutlu)

Ancak 'İrlandacada' aynı cümlenin dil bilgisi yapısı çok farklıdır; "*mutlu*" veya "*üzgün*" gibi duygular *üzerinizde* olarak ifade edilir.

İngilizce ifade `I feel happy` İrlandacada şöyle olur `Tá athas orm`. Birebir *kelimesi kelimesine* çevirisi şöyle olur `Happy is upon me`.

İrlandaca konuşan biri İngilizceye çevirirken şöyle der `I feel happy`, şöyle değil `Happy is upon me`, çünkü sözcükler ve cümle yapısı farklı olsa bile cümlenin anlamını kavrarlar.

İrlandacada cümlenin biçimsel sırası şöyledir:

- **fiil** (Tá veya is)
- **sıfat** (athas, yani mutlu)
- **özne** (orm, yani üzerimde)

## Çeviri

Basit bir çeviri programı, cümle yapısını göz ardı ederek yalnızca sözcükleri çevirebilir.

✅ İkinci bir dili (ya da üçüncü veya daha fazla dili) yetişkin olarak öğrendiyseniz, ikinci dile çevireceğiniz kavramı önce ana dilinizde düşünüp zihninizde sözcük sözcük çevirmeye ve ardından çevirinizi söylemeye başlamış olabilirsiniz. Basit çeviri bilgisayar programlarının yaptığı da buna benzer. Akıcı konuşabilmek için bu aşamayı aşmak önemlidir!

Basit çeviri, kötü (ve bazen çok komik) yanlış çevirilere yol açar: `I feel happy` kelimesi kelimesine şöyle çevrilir: `Mise bhraitheann athas` İrlandacada. Bunun anlamı (kelimesi kelimesine) `me feel happy` olur ve geçerli bir İrlandaca cümle değildir. İngilizce ve İrlandaca, birbirine çok yakın iki komşu adada konuşulan diller olsa da dil bilgisi yapıları farklı, birbirinden çok farklı dillerdir.

> İrlanda dil gelenekleri hakkında şu örnekteki gibi videolar izleyebilirsiniz: [bu video](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Makine öğrenmesi yaklaşımları

Şimdiye kadar doğal dil işlemede biçimsel kurallar yaklaşımını öğrendiniz. Bir başka yaklaşım da sözcüklerin anlamını göz ardı edip _bunun yerine örüntüleri algılamak için makine öğrenmesini kullanmaktır_. Çok miktarda metniniz varsa bu yaklaşım çeviride işe yarayabilir: (bir *derlem*) veya metinler (*derlemleri*) hem kaynak hem de hedef dillerde bulunmalıdır.

Örneğin, *Gurur ve Önyargı*, Jane Austen'ın 1813'te yazdığı tanınmış İngiliz romanını ele alalım. Kitabın İngilizce aslını ve kitabın insan tarafından yapılmış *Fransızca*, çevirisini incelerseniz, birindeki ifadelerin diğerine nasıl _deyimsel olarak_ çevrildiğini belirleyebilirsiniz. Bunu birazdan yapacaksınız.

Örneğin, İngilizcedeki şu tür bir ifade `I have no money` Fransızcaya kelimesi kelimesine çevrildiğinde şöyle olabilir `Je n'ai pas de monnaie`. "Monnaie", Fransızcada yanıltıcı bir eşdeğer sözcüktür; çünkü 'money' ve 'monnaie' eş anlamlı değildir. Bir insanın yapacağı daha iyi bir çeviri şöyle olabilir `Je n'ai pas d'argent`, çünkü hiç paranız olmadığı anlamını daha iyi aktarır (ve 'monnaie'nin anlamı olan 'bozuk para'dan ziyade bunu ifade eder).

![monnaie](../../../../translated_images/tr/monnaie.606c5fa8369d5c3b.webp)

> Görsel: [Jen Looper](https://twitter.com/jenlooper)

Bir ML modelini eğitmek için yeterli sayıda insan çevirisi varsa model, her iki dili de bilen uzman konuşmacılar tarafından daha önce çevrilmiş metinlerdeki yaygın örüntüleri belirleyerek çeviri doğruluğunu artırabilir.

### Alıştırma - çeviri

`TextBlob.translate()` TextBlob 0.18.0 sürümünde kaldırıldı. Bunun yerine cümleleri çevirmek için `GoogleTranslator` şu `deep-translator` kitaplığını kullanın. Aşağıdaki duygu analizi alıştırması için `TextBlob` öğesini saklayın.

Kitaplıkları etkin Python ortamınıza yükleyin:

```bash
python -m pip install deep-translator textblob
```

Şu ünlü ilk cümleyi deneyin: **Gurur ve Önyargı**:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate şöyle bir çeviri üretebilir: "C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!". Hizmet güncellendikçe tam çıktı değişebilir.

Bu makine çevirisinin, aslında V. Leconte ve Ch. Pressoir tarafından kitabın 1932'de yapılmış Fransızca çevirisinden çok daha doğru olduğu ileri sürülebilir:

"C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles."

Bu örnekte, ML'den yararlanan çeviri, özgün yazarın sözlerine gereksiz yere 'açıklık' adına eklemeler yapan insan çevirmeninkinden daha başarılıdır.

> Burada neler oluyor? Arka planda, `GoogleTranslator` Google Translate'i kullanır; bu gelişmiş yapay zekâ, görev için en uygun dizeleri tahmin etmek üzere milyonlarca ifadeyi ayrıştırabilir. Bu örnek internet bağlantısı gerektirir, ancak API anahtarı gerekmez. Metni harici bir hizmete gönderir; bu nedenle hassas veya özel metinleri kullanmayın. Hizmetin kullanılabilirliği ve istek sınırları alıştırmayı etkileyebilir.

✅ Birkaç cümle daha deneyin. ML çevirisi mi, insan çevirisi mi daha iyi? Hangi durumlarda?

## Duygu analizi

Makine öğrenmesinin çok iyi sonuç verebildiği bir başka alan da duygu analizidir. Duygulara makine öğrenmesi kullanmadan yaklaşmanın bir yolu, 'olumlu' ve 'olumsuz' sözcük ve ifadeleri belirlemektir. Ardından yeni bir metin verildiğinde genel duyguyu belirlemek için olumlu, olumsuz ve nötr sözcüklerin toplam değerini hesaplayın. 

Bu yaklaşım, Marvin alıştırmasında görmüş olabileceğiniz gibi kolayca yanıltılabilir: cümle `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` alaycı ve olumsuz bir duygu taşıyor olsa da basit algoritma 'great', 'wonderful' ve 'glad' sözcüklerini olumlu; 'waste', 'lost' ve 'dark' sözcüklerini ise olumsuz olarak algılar. Çelişen bu sözcükler genel duygu değerlendirmesini etkiler.

✅ Bir an durup insanların alaycılığı nasıl aktardığını düşünün. Ses tonundaki vurgu önemli bir rol oynar. Sesinizin anlamı nasıl aktardığını görmek için "Şey, film harikaydı" ifadesini farklı şekillerde söylemeyi deneyin.

### ML yaklaşımları

ML yaklaşımında, insanların bir puan verdiği tweet'ler, film eleştirileri veya başka herhangi bir şey gibi olumsuz ve olumlu metinleri elle toplarsınız *ve* yazılı bir görüş elde edersiniz. Ardından görüşlere ve puanlara NLP teknikleri uygulanarak örüntülerin ortaya çıkması sağlanabilir (örneğin olumlu film eleştirilerinde 'Oscar'lık' ifadesi olumsuz eleştirilere kıyasla daha sık yer alabilir veya olumlu restoran değerlendirmelerinde 'gurme' sözcüğü 'iğrenç' sözcüğünden çok daha sık kullanılabilir).

> ⚖️ **Örnek**: Bir siyasetçinin ofisinde çalıştığınızı ve yeni bir yasanın tartışıldığını düşünün. Seçmenler, söz konusu yeni yasayı destekleyen veya ona karşı çıkan e-postalar gönderebilir. E-postaları okuyup iki yığına ayırmanız istendiğini varsayalım: *lehinde* ve *aleyhinde*. Çok sayıda e-posta varsa hepsini okumaya çalışırken bunalabilirsiniz. Bir botun hepsini sizin için okuyup anlaması ve her e-postanın hangi yığına ait olduğunu söylemesi harika olmaz mıydı? 
> 
> Bunu başarmanın bir yolu Makine Öğrenmesini kullanmaktır. Modeli, e-postaların bir bölümündeki *aleyhte* ve bir bölümündeki *lehte* e-postalarla eğitirsiniz. Model, bazı ifadeleri ve sözcükleri karşı çıkma tarafıyla, bazılarını da destekleme tarafıyla ilişkilendirme eğiliminde olur; *ancak içeriği anlamaz*, yalnızca belirli sözcük ve örüntülerin bir *karşı çıkma* ya da *destekleme* e-postasında görülme olasılığının daha yüksek olduğunu öğrenir. Modeli eğitmek için kullanmadığınız e-postalarla sınayabilir ve sizinle aynı sonuca ulaşıp ulaşmadığını görebilirsiniz. Modelin doğruluğundan memnun kaldığınızda, her e-postayı tek tek okumadan gelecekteki e-postaları işleyebilirsiniz.

✅ Bu süreç, önceki derslerde kullandığınız süreçlere benziyor mu?

## Alıştırma - duygu içeren cümleler

Duygu, *kutupluluk* puanıyla -1 ile 1 arasında ölçülür; -1 en olumsuz, 1 ise en olumlu duyguyu ifade eder. Duygu ayrıca nesnellik için 0 ile 1 arasında bir puanla ölçülür (0) ve öznellikle (1).

Jane Austen'ın *Gurur ve Önyargı*. kitabına yeniden göz atın. Metin burada [Project Gutenberg'de](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm)bulunabilir. Aşağıdaki örnek, kitaptaki ilk ve son cümlelerin duygusunu analiz eden ve duygu kutupluluğu ile öznellik/nesnellik puanını gösteren kısa bir program sunuyor.

Yukarıda anlatılan `TextBlob` kitaplığı (kullanarak) belirleme yapmalısınız `sentiment` (kendi duygu hesaplayıcınızı yazmanız gerekmiyor) sonraki görevde.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Aşağıdaki çıktıyı görürsünüz:

```output
It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want # of a wife. has a sentiment of Sentiment(polarity=0.20952380952380953, subjectivity=0.27142857142857146)

Darcy, as well as Elizabeth, really loved them; and they were
     both ever sensible of the warmest gratitude towards the persons
      who, by bringing her into Derbyshire, had been the means of
      uniting them. has a sentiment of Sentiment(polarity=0.7, subjectivity=0.8)
```

## Meydan okuma - duygu kutupluluğunu denetleme

Göreviniz, duygu kutupluluğunu kullanarak *Gurur ve Önyargı* kitabında kesinlikle olumlu cümlelerin, kesinlikle olumsuz cümlelerden fazla olup olmadığını belirlemektir. Bu görev için, 1 veya -1 duygu kutupluluğu puanlarının sırasıyla kesinlikle olumlu ya da olumsuz olduğunu varsayabilirsiniz.

**Adımlar:**

1. Project Gutenberg'den bir [Gurur ve Önyargı kopyası](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) .txt dosyası olarak indirin. Dosyanın başındaki ve sonundaki üst verileri kaldırıp yalnızca özgün metni bırakın
2. Dosyayı Python'da açın ve içeriğini bir dizge olarak alın
3. Kitap dizgesini kullanarak bir TextBlob oluşturun
4. Bir döngüde kitaptaki her cümleyi analiz edin
   1. Kutupluluk 1 veya -1 ise cümleyi olumlu ya da olumsuz iletilerden oluşan bir diziye veya listeye kaydedin
5. Sonunda tüm olumlu ve olumsuz cümleleri yazdırın (ayrı ayrı) ve her birinin sayısını belirtin.

Örnek bir [çözüm](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Bilgi kontrolü

1. Duygu, cümlede kullanılan sözcüklere dayanır; peki kod sözcükleri *anlıyor* mu?
2. Sizce duygu kutupluluğu doğru mu; başka bir deyişle, puanlara *katılıyor* musunuz?
   1. Özellikle aşağıdaki cümlelerin kesinlikle **olumlu** duygu kutupluluğuna sahip olduğuna katılıyor musunuz?
      * “Ne mükemmel bir babanız var, kızlar!” dedi kapı kapanınca.
      * “Bay Darcy hakkındaki incelemeniz bitti sanırım,” dedi Bayan Bingley; “peki sonucu nedir?” “Bay Darcy'nin hiçbir kusuru olmadığına tamamen ikna oldum.
      * Bu tür şeyler ne harika bir şekilde gerçekleşiyor!
      * Dünyada bu tür şeylerden hiç hoşlanmam.
      * Charlotte mükemmel bir yöneticidir, sanırım.
      * “Bu gerçekten harika!
      * Çok mutluyum!
      * Midilliler hakkındaki fikriniz harika.
   2. Sonraki 3 cümleye kesinlikle olumlu duygu puanı verildi; ancak dikkatlice okunduğunda olumlu cümleler değiller. Duygu analizi neden bunların olumlu cümleler olduğunu düşündü?
      * Netherfield'deki kalışı sona erdiğinde ne mutlu olacağım!” “Seni teselli edecek bir şey söyleyebilmeyi dilerdim,” diye yanıtladı Elizabeth; “ama bu tamamen elimde değil.”
      * Keşke seni mutlu görebilseydim!
      * Üzüntümüz çok büyük, sevgili Lizzy.
   3. Aşağıdaki cümlelerin kesinlikle **olumsuz** duygu kutupluluğuna sahip olduğuna katılıyor musunuz?
      - Herkes onun gururundan tiksiniyor.
      - “Yabancılar arasındayken nasıl davrandığını bilmek isterim.” “Öyleyse duyacaksın; ama kendini çok korkunç bir şeye hazırla.”
      - Bu duraklama Elizabeth'in duygularına korkunç geliyordu.
      - Korkunç olurdu!

✅ Jane Austen hayranları, onun kitaplarını İngiliz Naiplik dönemi toplumunun gülünç yanlarını eleştirmek için sıklıkla kullandığını bilir. Ana karakter Elizabeth Bennett, *Gurur ve Önyargı'da*, keskin bir toplumsal gözlemcidir (tıpkı yazar gibi) ve dili çoğu zaman incelikli nüanslar taşır. Hikâyedeki aşk karakteri Bay Darcy bile (Elizabeth'in şakacı ve takılmacı dil kullanımını şöyle belirtir:) "Kendi görüşleriniz olmayan görüşleri zaman zaman savunmaktan büyük keyif aldığınızı anlayacak kadar uzun süredir sizi tanıma zevkine eriştim."

---

## 🚀 Meydan okuma

Kullanıcı girdisinden başka özellikler çıkararak Marvin'i daha da geliştirebilir misiniz?

## [Ders sonrası sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Gözden Geçirme ve Bireysel Çalışma

Metinden duygu çıkarmanın birçok yolu vardır. Bu tekniği kullanabilecek iş uygulamalarını düşünün. İşlerin nasıl ters gidebileceğini de göz önünde bulundurun. Duygu analizi yapan, kurumsal kullanıma hazır gelişmiş sistemler, örneğin [Azure Text Analysis](https://docs.microsoft.com/azure/cognitive-services/Text-Analytics/how-tos/text-analytics-how-to-sentiment-analysis?tabs=version-3-1?WT.mc_id=academic-77952-leestott). Yukarıdaki Gurur ve Önyargı cümlelerinden birkaçını deneyin ve nüansları algılayıp algılayamadığını görün.

## Ödev 

[Şiirsel özgürlük](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->