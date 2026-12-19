# ML ile çeviri ve duygu analizi

Önceki derslerde, `TextBlob`, isim tamlaması çıkarımı gibi temel NLP görevlerini gerçekleştirmek için arka planda ML kullanan bir kitaplıkla temel bir bot oluşturmayı öğrendiniz. Hesaplamalı dilbilimdeki bir diğer önemli zorluk, bir cümlenin doğru _çevirisidir_ , yani cümlenin bir konuşma ya da yazı dilinden diğerine aktarılmasıdır.

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Çeviri, binlerce dilin bulunması ve her dilin çok farklı dilbilgisi kurallarına sahip olabilmesi nedeniyle daha da karmaşıklaşan, son derece zor bir problemdir. Bir yaklaşım, İngilizce gibi bir dilin biçimsel dilbilgisi kurallarını dile bağlı olmayan bir yapıya dönüştürmek ve ardından başka bir dile dönüştürerek çevirmektir. Bu yaklaşımda şu adımları izlersiniz:

1. **Tanımlama**. Girdi dilindeki sözcükleri isim, fiil vb. olarak tanımlayın veya etiketleyin.
2. **Çeviri oluşturma**. Her sözcüğün hedef dil biçiminde doğrudan çevirisini üretin.

### Örnek cümle: İngilizceden İrlandacaya

'İngilizcede' cümle _Kendimi mutlu hissediyorum_ şu sırayla üç sözcükten oluşur:

- **özne** (Ben)
- **fiil** (hissediyorum)
- **sıfat** (mutlu)

Ancak 'İrlandacada' aynı cümlenin dilbilgisi yapısı çok farklıdır; örneğin "*mutlu*" ya da "*üzgün*" gibi duygular, *üzerinde* olmak şeklinde ifade edilir.

İngilizce ifade `I feel happy` İrlandacada şu şekilde olur `Tá athas orm`. Birebir *kelimesi kelimesine* bir çeviri şöyle olurdu: `Happy is upon me`.

İngilizceye çeviri yapan İrlandaca konuşan biri şöyle derdi `I feel happy`, şöyle değil `Happy is upon me`, çünkü sözcükler ve cümle yapısı farklı olsa bile cümlenin anlamını anlarlar.

İrlandacada cümlenin biçimsel sıralaması şöyledir:

- **fiil** (Tá ya da is)
- **sıfat** (athas, yani mutlu)
- **özne** (orm, yani üzerimde)

## Çeviri

Basit bir çeviri programı, cümle yapısını göz ardı ederek yalnızca sözcükleri çevirebilir.

✅ İkinci bir dili (ya da üçüncü veya daha fazla dili) yetişkin olarak öğrendiyseniz, önce ana dilinizde düşünüp bir kavramı zihninizde sözcük sözcük ikinci dile çevirerek ve ardından çevirinizi söyleyerek başlamış olabilirsiniz. Basit çeviri bilgisayar programlarının yaptığı da buna benzer. Akıcı konuşabilmek için bu aşamayı aşmak önemlidir!

Basit çeviri, kötü (ve bazen de çok komik) yanlış çevirilere yol açar: `I feel happy` kelimesi kelimesine şu şekilde çevrilir: `Mise bhraitheann athas` İrlandacada. Bunun anlamı (kelimesi kelimesine) `me feel happy` olur ve geçerli bir İrlandaca cümle değildir. İngilizce ve İrlandaca, birbirine çok yakın iki komşu adada konuşulsa da, dilbilgisi yapıları farklı olan çok farklı dillerdir.

> İrlanda'nın dil gelenekleri hakkında bazı videoları, örneğin [şunu](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Makine öğrenimi yaklaşımları

Şimdiye kadar doğal dil işlemede biçimsel kurallar yaklaşımını öğrendiniz. Diğer bir yaklaşım ise sözcüklerin anlamını göz ardı edip _bunun yerine örüntüleri tespit etmek için makine öğrenimini kullanmaktır_. Çok sayıda metniniz varsa bu yaklaşım çeviride işe yarayabilir: (bir *derlem*) ya da metinler (*derlemler*) hem kaynak hem de hedef dillerde.

Örneğin, şu örneği ele alalım: *Gurur ve Önyargı*, Jane Austen'ın 1813'te yazdığı, tanınmış bir İngiliz romanı. Kitabın İngilizcesini ve *Fransızca*, insan çevirisini incelerseniz, bir dildeki ifadelerin diğer dile nasıl _deyimsel olarak_ çevrildiğini görebilirsiniz. Bunu birazdan yapacaksınız.

Örneğin, İngilizcedeki bir ifade `I have no money` Fransızcaya kelimesi kelimesine çevrildiğinde şöyle olabilir `Je n'ai pas de monnaie`. “Monnaie”, Fransızcada yanıltıcı bir eşdeğerdir; “money” ve “monnaie” eş anlamlı değildir. Bir insanın yapabileceği daha iyi bir çeviri şöyle olurdu `Je n'ai pas d'argent`, çünkü paranız olmadığını daha iyi anlatır ('monnaie'nin anlamı olan 'bozuk para' yerine).

![monnaie](../../../../translated_images/tr/monnaie.606c5fa8369d5c3b.webp)

> Görsel: [Jen Looper](https://twitter.com/jenlooper)

Bir ML modeli, üzerine eğitim alacağı yeterli sayıda insan çevirisine sahipse, her iki dili de bilen uzman çevirmenler tarafından önceden çevrilmiş metinlerdeki yaygın örüntüleri belirleyerek çevirilerin doğruluğunu artırabilir.

### İsteğe bağlı alıştırma - makine çevirisi

`TextBlob.translate()` TextBlob 0.18.0 sürümünde kaldırıldı. Aşağıdaki yerel duygu analizi alıştırmaları `TextBlob` kullanır ve çeviri hizmeti gerektirmez. Makine çevirisini incelemek isterseniz isteğe bağlı olarak `GoogleTranslator` şu kitaplıktan `deep-translator` yararlanabilirsiniz.

Canlı çeviri isteğe bağlıdır. İnternet erişiminiz varsa ve Google Translate kullanılabiliyorsa, kitaplıkları etkin Python ortamınıza yükleyin:

```bash
python -m pip install deep-translator textblob
```

Şu ünlü ilk cümleyi deneyin: **Gurur ve Önyargı**. Bu örneği çalıştırdığınızda cümle Google'ın harici çeviri hizmetine gönderilir; bu nedenle yalnızca yayımlanmış bu Jane Austen metnini kullanın, kişisel, özel ya da hassas metinleri asla kullanmayın:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate şöyle bir çeviri üretebilir: “C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!”. Bu, örnek olması için verilmiştir; mevcut çalıştırmanızın çıktısı değildir. Hizmet güncellendikçe çıktının tam biçimi değişebilir.

Bunu, V. Leconte ve Ch. Pressoir'ın kitabın 1932 tarihli Fransızca çevirisiyle karşılaştırın:

“C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.”

1932 tarihli sürüm, özgün cümlede bulunmayan ayrıntılar içerir. Çeviri tercihlerinin anlamı ve bağlamı nasıl etkileyebileceğini değerlendirmek için örnekleri kullanın; makine çevirisi de insan çevirisi de her zaman daha iyi değildir.

> Burada neler oluyor? Arka planda `GoogleTranslator` Google Translate kullanılıyor. Bu gelişmiş yapay zekâ, eldeki görev için en uygun metin dizilerini tahmin etmek üzere milyonlarca ifadeyi ayrıştırabilir. Bu örnek internet bağlantısı gerektirir ancak API anahtarı gerekmez. Metin harici bir hizmete gönderilir; bu nedenle hassas veya özel metin kullanmayın. Hizmetin kullanılabilirliği ve istek sınırları alıştırmayı etkileyebilir.

Google Translate'e erişemiyorsanız, hizmet kullanılamıyorsa veya istek sınırına takıldıysanız canlı örneği atlayıp yukarıdaki iki örneği kullanın. Fransızca bilmeniz veya bir kitaplık yüklemeniz gerekmez: İngilizce cümle, varlıklı ve evlenmemiş bir erkeğin eş istemesinin beklendiğini söyler. 1932 tarihli metin, komşuların onu kızları için olası bir eş olarak görmeye başladığını anlatır. Bu bağlam anlamı tartışmanıza yardımcı olur; ancak metnin uzunluğu tek başına doğruluğu veya tonu göstermez. Ardından şunları değerlendirin:

- İngilizce cümledeki hangi fikirler her örnekte yer alıyor? 1932 tarihli metinde hangi ek fikir bulunuyor?
- Eklenen bağlam anlamı ve doğruluğu nasıl etkiliyor?
- Uzunluk ve ifade biçimiyle ilgili neler gözlemleyebilirsiniz? Tam anlam veya ton hakkında yargıya varmak için Fransızca bilmek gerekir mi?
- Ayrıntı eklemek çeviriyi otomatik olarak daha iyi yapar mı? Neden?

✅ Canlı çeviri kullanılabiliyorsa birkaç cümle daha deneyin. Sonuçları verilen örneklerle karşılaştırın ve farklı çeviri tercihlerinin ne zaman işe yarayabileceğini tartışın.

## Duygu analizi

Makine öğreniminin çok iyi sonuç verebildiği bir diğer alan duygu analizidir. Duyguya yönelik makine öğrenimi kullanmayan bir yaklaşımda 'olumlu' ve 'olumsuz' sözcükler ile ifadeler belirlenir. Ardından yeni bir metin verildiğinde, genel duyguyu belirlemek için olumlu, olumsuz ve tarafsız sözcüklerin toplam değeri hesaplanır. 

Bu yaklaşım, Marvin alıştırmasında görmüş olabileceğiniz gibi kolayca yanıltılabilir: cümle `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` alaycı ve olumsuz bir duygu ifade ediyor; ancak basit algoritma 'harika', 'muhteşem', 'memnunum' sözcüklerini olumlu, 'israf', 'kaybetti' ve 'karanlık' sözcüklerini olumsuz olarak algılıyor. Genel duygu, bu çelişkili sözcüklerden etkileniyor.

✅ Bir an durup insanların alaycılığı nasıl aktardığını düşünün. Ses tonundaki değişiklik büyük rol oynar. Sesinizin anlamı nasıl aktardığını görmek için “Şey, o film harikaydı” ifadesini farklı biçimlerde söylemeyi deneyin.

### ML yaklaşımları

ML yaklaşımında olumsuz ve olumlu metinler (tweet'ler, film eleştirileri ya da insanların puan verdiği herhangi bir içerik) elle toplanır *ve* yazılı bir görüş içerir. Ardından görüşlere ve puanlara NLP teknikleri uygulanarak örüntüler ortaya çıkarılır (örneğin, olumlu film eleştirilerinde 'Oscar'lık' ifadesi olumsuz eleştirilere kıyasla daha sık görülür; olumlu restoran yorumlarında da 'gurme' sözcüğü 'iğrenç' sözcüğünden çok daha sık kullanılır).

> ⚖️ **Örnek**: Bir politikacının ofisinde çalıştığınızı ve yeni bir yasanın görüşüldüğünü varsayalım. Seçmenler, yasayı destekleyen veya yasaya karşı çıkan e-postalar gönderebilir. E-postaları okuyup iki gruba ayırmanızın istendiğini düşünelim: *lehinde* ve *aleyhinde*. Çok sayıda e-posta varsa hepsini okumaya çalışırken bunalabilirsiniz. Bir botun hepsini sizin için okuyup anlayarak her e-postanın hangi gruba ait olduğunu söylemesi güzel olmaz mıydı? 
> 
> Bunu başarmanın bir yolu Makine Öğrenimini kullanmaktır. Modeli, *aleyhinde olan* e-postaların bir kısmı ve *lehinde olan* e-postaların bir kısmıyla eğitirsiniz. Model, ifadeleri ve sözcükleri aleyhte veya lehte olma durumlarıyla ilişkilendirme eğiliminde olur; *ancak içeriğin hiçbirini anlamaz*, yalnızca belirli sözcük ve örüntülerin, bir *aleyhte* ya da *lehte* e-postada görülme olasılığının daha yüksek olduğunu öğrenir. Modeli eğitmekte kullanmadığınız bazı e-postalarla sınayarak sizinle aynı sonuca varıp varmadığını görebilirsiniz. Modelin doğruluğundan memnun olduğunuzda, gelecekte gelen e-postaları tek tek okumak zorunda kalmadan işleyebilirsiniz.

✅ Bu süreç, önceki derslerde kullandığınız süreçlere benziyor mu?

## Alıştırma - duygu içeren cümleler

Duygu, -1 ile 1 arasında bir *kutupluluk* değeriyle ölçülür; -1 en olumsuz, 1 ise en olumlu duyguyu belirtir. Duygu ayrıca nesnellik için 0 ile 1 arasında bir puanla ölçülür (0) ve öznellik (1).

Jane Austen'ın *Gurur ve Önyargı*. metnine buradan ulaşabilirsiniz: [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Aşağıdaki örnek program, kitaptaki ilk ve son cümlelerin duygusunu analiz eder ve duygu kutupluluğu ile öznellik/ve nesnellik puanını görüntüler.

Bu alıştırma, [kurs gereksinimlerine](../../../../requirements.txt)dahil olan TextBlob ile yerel olarak çalışır. Yalnızca bu alıştırmayı yapıyorsanız, etkin ortamınıza `python -m pip install textblob` kurmanız yeterlidir. Kitabı indirmeniz veya `deep-translator` bu iki cümleye puan vermeniz gerekmez.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Her cümlenin yanında yazdırılan `polarity` ve `subjectivity` değerlerini okuyun. TextBlob hangi cümleye daha olumlu puan veriyor? Verdiği puanı, sözcüklerle ilgili kendi değerlendirmenizle karşılaştırın: *iyi talih* ve *en içten şükran*.

## Meydan okuma - duygu kutupluluğunu inceleme

Göreviniz, duygu kutupluluğunu kullanarak *Gurur ve Önyargı* kitabında kesinlikle olumlu cümlelerin, kesinlikle olumsuz cümlelerden fazla olup olmadığını belirlemektir. Bu görevde, kutupluluk puanının 1 veya -1 olmasının sırasıyla kesinlikle olumlu ya da olumsuz olduğu varsayılabilir.

**Adımlar:**

1. Şunu seçin: **Düz Metin UTF-8** şu sayfada: [Project Gutenberg kitap sayfası](https://www.gutenberg.org/ebooks/1342). Dosyayı, çalıştıracağınız not defterinin yanına kaydedin. Başlangıçtaki ve sondaki üst verileri kaldırıp yalnızca kitap metnini bırakın. Kitabın tamamıyla yapılan bu alıştırmada TextBlob, NLTK'nin İngilizce cümle belirtecine de ihtiyaç duyar: etkin ortamınızda bir kez çalıştırın `pride.txt` ve `python -m nltk.downloader punkt_tab` .
2. Dosyayı Python'da açıp içeriğini bir metin dizisi olarak çıkarın
3. Kitap metnini kullanarak bir TextBlob oluşturun
4. Bir döngüde kitaptaki her cümleyi analiz edin
   1. Kutupluluk 1 veya -1 ise, cümleyi olumlu ya da olumsuz mesajlar için bir diziye veya listeye kaydedin
5. Sonunda, olumlu ve olumsuz cümlelerin tümünü yazdırın (ayrı ayrı) ve her birinin sayısını belirtin.

Örnek bir [çözüm](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Bilgi Kontrolü

1. Duygu, cümlede kullanılan sözcüklere dayanıyor; peki kod bu sözcükleri *anlıyor* mu?
2. Duygu kutupluluğunun doğru olduğunu düşünüyor musunuz? Başka bir deyişle, puanlara *katılıyor* musunuz?
   1. Özellikle aşağıdaki cümlelerin kesinlikle **olumlu** duygu kutupluluğuna sahip olduğu görüşüne katılıyor musunuz?
      * “Ne mükemmel bir babanız var, kızlar!” dedi, kapı kapandığında.
      * “Bay Darcy hakkındaki incelemeniz bitti sanırım,” dedi Bayan Bingley; “peki, sonuç nedir?” “Bay Darcy'nin hiçbir kusuru olmadığına tamamen ikna oldum.
      * Bu tür şeyler ne harika bir biçimde gerçekleşiyor!
      * Dünyada bu tür şeylerden daha çok nefret ettiğim hiçbir şey yok.
      * Charlotte mükemmel bir yöneticidir, eminim.
      * “Bu gerçekten çok hoş”!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Sonraki 3 cümle mutlak olumlu duygu olarak puanlandı, ancak dikkatlice okuyunca bunların olumlu cümleler olmadığı görülüyor. Duygu analizi neden bunların olumlu cümleler olduğunu düşündü?
      * Netherfield'deki misafirliği sona erdiğinde çok mutlu olacağım!” “Seni teselli edecek bir şey söyleyebilmeyi isterdim,” diye karşılık verdi Elizabeth; “ama bu tamamen benim elimde değil.
      * Keşke seni mutlu görebilseydim!
      * Üzüntümüz çok büyük, sevgili Lizzy.
   3. Aşağıdaki cümlelerin mutlak **olumsuz** duygu kutupluluğuna katılıyor musunuz, katılmıyor musunuz?
      - Herkes onun kibrinden tiksiniyor.
      - “Yabancıların yanında nasıl davrandığını bilmek isterdim.” “Öyleyse duyacaksın; ama çok korkunç bir şeye hazırlıklı ol.”
      - Elizabeth için bu bekleyiş korkunçtu.
      - Bu korkunç olurdu!

✅ Jane Austen'ın herhangi bir hayranı, onun kitaplarını İngiliz Regency dönemi toplumunun daha gülünç yönlerini eleştirmek için sık sık kullandığını bilir. Başkahraman Elizabeth Bennett, *Gurur ve Önyargı*, keskin bir toplumsal gözlemcidir (yazar gibi) ve dili çoğu zaman incelikli nüanslarla yüklüdür. Hatta Bay Darcy (hikâyedeki aşk ilgisi) Elizabeth'in dili şakacı ve alaycı biçimde kullanmasından söz eder: "Sizinle yeterince uzun süredir tanışıyorum; zaman zaman aslında size ait olmayan görüşleri dile getirmekten büyük keyif aldığınızı biliyorum."

---

## 🚀 Meydan okuma

Kullanıcı girdisinden başka özellikler çıkararak Marvin'i daha da geliştirebilir misiniz?

## [Ders sonrası sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Gözden geçirme ve bireysel çalışma

Metinden duygu çıkarsamanın birçok yolu vardır. Bu tekniği kullanabilecek iş uygulamalarını ve bunların nasıl yanlış sonuçlar verebileceğini düşünün. Şu örnekleri yeniden inceleyin: *Gurur ve Önyargı* yukarıdaki örnekler: Sözcük tabanlı bir puanlama hangi bağlamı veya inceliği gözden kaçırıyor?

## Ödev 

[Şiirsel özgürlük](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->