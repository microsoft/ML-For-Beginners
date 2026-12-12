# Doğal dil işlemeye giriş

Bu derste, kısa bir tarihçeyi ve önemli kavramları ele alacağız&#58; *doğal dil işleme*, alanının bir alt dalı olan *hesaplamalı dilbilim*.

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Giriş

Yaygın olarak NLP diye bilinen doğal dil işleme, makine öğreniminin uygulandığı ve üretim yazılımlarında kullanıldığı en bilinen alanlardan biridir&#46;

✅ Her gün kullandığınız ve muhtemelen NLP içeren bir yazılım düşünebilir misiniz? Peki ya düzenli kullandığınız kelime işlem programlarınız veya mobil uygulamalarınız?

Şunları öğreneceksiniz&#58;

- **Dil kavramı**. Dillerin nasıl geliştiğini ve başlıca inceleme alanlarının neler olduğunu&#46;
- **Tanım ve kavramlar**. Ayrıca ayrıştırma, dil bilgisi, isim ve fiilleri belirleme dahil, bilgisayarların metni nasıl işlediğine ilişkin tanım ve kavramları öğreneceksiniz&#46; Bu derste bazı kodlama görevleri bulunuyor ve sonraki derslerde kodlamayı öğreneceğiniz birkaç önemli kavram tanıtılıyor&#46;

## Hesaplamalı dilbilim

Hesaplamalı dilbilim, bilgisayarların dillerle nasıl çalışabileceğini, hatta onları nasıl anlayıp çevirebileceğini ve diller aracılığıyla nasıl iletişim kurabileceğini inceleyen, onlarca yıllık bir araştırma ve geliştirme alanıdır&#46; Doğal dil işleme (NLP) ise bilgisayarların “doğal” dilleri, yani insan dillerini nasıl işleyebileceğine odaklanan bağlantılı bir alandır&#46;

### Örnek &#45; telefonla dikte

Daha önce yazmak yerine telefonunuza dikte ettiyseniz veya sanal asistana bir soru sorduysanız, konuşmanız önce metne dönüştürülmüş, ardından konuştuğunuz dilden *ayrıştırılmış* olur&#46; Ardından algılanan anahtar sözcükler, telefonun veya asistanın anlayıp işlem yapabileceği bir biçime dönüştürülür&#46;

![anlama](../../../../translated_images/tr/comprehension.619708fc5959b0f6.webp)
> Gerçek dilsel anlama zordur! Görselin sahibi&#58; [Jen Looper](https://twitter.com/jenlooper)

### Bu teknoloji nasıl mümkün oluyor?

Bu, birinin bunu yapan bir bilgisayar programı yazmasıyla mümkün olur&#46; Birkaç on yıl önce bazı bilim kurgu yazarları, insanların çoğunlukla bilgisayarlarıyla konuşacağını ve bilgisayarların ne demek istediklerini her zaman tam olarak anlayacağını öngörmüştü&#46; Ne yazık ki bunun pek çok kişinin düşündüğünden daha zor bir sorun olduğu ortaya çıktı&#46; Günümüzde sorun çok daha iyi anlaşılıyor olsa da, bir cümlenin anlamını kavramak söz konusu olduğunda “kusursuz” doğal dil işlemeyi başarmanın önünde önemli zorluklar var&#46; Bir cümledeki mizahı anlamak veya alaycılık gibi duyguları tespit etmek söz konusu olduğunda bu özellikle zor bir sorun&#46;

Bu noktada, öğretmenin cümledeki dil bilgisi ögelerini anlattığı okul derslerini hatırlıyor olabilirsiniz&#46; Bazı ülkelerde öğrencilere dil bilgisi ve dilbilim ayrı bir ders olarak öğretilirken, birçok ülkede bu konular bir dil öğreniminin parçası olarak ele alınır&#58; ilkokulda ana diliniz (okuma ve yazmayı öğrenme) ve belki de ortaokulda ya da lisede ikinci bir dil&#46; İsimleri fiillerden ya da zarfları sıfatlardan ayırt etme konusunda uzman değilseniz endişelenmeyin!

Şu ikisi arasındaki farkı anlamakta zorlanıyorsanız&#58; *geniş zaman* ile *şimdiki zaman*, yalnız değilsiniz&#46; Bu, ana dili o dil olanlar da dahil birçok kişi için zorlayıcıdır&#46; İyi haber şu ki bilgisayarlar biçimsel kuralları uygulamakta gerçekten iyidir ve bir cümleyi bir insan kadar iyi *ayrıştırabilen* kodlar yazmayı öğreneceksiniz&#46; Daha sonra inceleyeceğiniz asıl zorluk, bir cümlenin *anlamını*, ve *duygu tonunu*, anlamaktır&#46;

## Ön koşullar

Bu ders için temel ön koşul, dersin dilini okuyup anlayabilmektir&#46; Çözülmesi gereken matematik problemleri veya denklemler yoktur&#46; Dersi ilk yazan kişi İngilizce yazmış olsa da başka dillere de çevrilmiştir; dolayısıyla bir çevirisini okuyor olabilirsiniz&#46; Farklı dillerin dil bilgisi kurallarını karşılaştırmak için farklı dillerden çeşitli örnekler kullanılıyor (ve farklı dillerin dil bilgisi kuralları karşılaştırılıyor)&#46; Bu örnekler *çevrilmemiştir* ancak açıklayıcı metin çevrilmiştir; dolayısıyla anlam açık olmalıdır&#46;

Kodlama görevlerinde Python kullanacaksınız ve örnekler Python 3&#46;8 ile hazırlanmıştır&#46;

Bu bölümde şunlara ihtiyacınız olacak ve bunları kullanacaksınız&#58;

- **Python 3&#39;te temel programlama**.  Python 3&#39;te programlama temelleri; bu derste girdi, döngüler, dosya okuma ve diziler kullanılıyor&#46;
- **Visual Studio Code &#43; uzantı**. Visual Studio Code&#39;u ve Python uzantısını kullanacağız&#46; Dilerseniz seçtiğiniz bir Python IDE&#39;sini de kullanabilirsiniz&#46;
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) Python için basitleştirilmiş bir metin işleme kütüphanesidir&#46; Sisteminize yüklemek için TextBlob sitesindeki yönergeleri izleyin (aşağıda gösterildiği gibi derlemleri de yükleyin):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 İpucu&#58; Python&#39;ı doğrudan VS Code ortamlarında çalıştırabilirsiniz&#46; Daha fazla bilgi için [belgelere](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) bakın&#46;

## Makinelerle konuşmak

Bilgisayarların insan dilini anlamasını sağlamaya yönelik çalışmaların geçmişi onlarca yıl öncesine dayanır&#46; Doğal dil işlemeyi ele alan ilk bilim insanlarından biri *Alan Turing&#39;di*.

### “Turing testi”

Turing, *yapay zekâ* üzerine 1950&#39;lerde araştırma yaparken, insan ve bilgisayara yazılı yazışma yoluyla (bir konuşma testi) uygulanıp uygulanamayacağını düşündü; bu konuşmadaki insan, başka bir insanla mı yoksa bilgisayarla mı yazıştığından emin olmayacaktı&#46;

Belirli bir süre konuşmanın ardından insan, yanıtların bilgisayardan gelip gelmediğini anlayamazsa, bilgisayarın *düşündüğü*?

### söylenebilir miydi?

Esin kaynağı &#45; “taklit oyunu” *Bunun fikri, adı* Taklit Oyunu (olan bir parti oyunundan geliyordu&#46; Bu oyunda sorgulayıcı bir odada tek başına bulunur ve iki kişiden hangisinin) başka bir odada

### erkek, hangisinin kadın olduğunu belirlemekle görevlendirilir&#46; Sorgulayıcı notlar gönderebilir ve yazılı yanıtları gizemli kişinin cinsiyetini ortaya çıkaracak sorular bulmaya çalışmalıdır&#46; Elbette diğer odadaki oyuncular, sorgulayıcıyı yanıltacak veya kafasını karıştıracak şekilde yanıt vererek onu kandırmaya çalışırken dürüstçe yanıt veriyormuş izlenimi de yaratırlar&#46;

1960&#39;larda MIT&#39;de çalışan *Joseph Weizenbaum* geliştirdi [*Eliza&#39;yı*](https://wikipedia.org/wiki/ELIZA), insana sorular soran ve yanıtlarını anlıyormuş izlenimi veren bir bilgisayar “terapistini”&#46; Ancak Eliza bir cümleyi ayrıştırıp belirli dil bilgisi yapılarını ve anahtar sözcükleri saptayarak makul bir yanıt verebilse de, cümleyi *anladığı* söylenemezdi&#46; Eliza&#39;ya şu biçimde bir cümle verilirse&#58; "**Ben** <u>üzgünüm</u>”, yanıt olarak “Ne zamandır **üzgünsün** <u>?” demek için cümledeki sözcüklerin yerini değiştirebilir ve bazılarını başka sözcüklerle değiştirebilirdi&#46; Bu, Eliza&#39;nın ifadeyi anladığı ve devam sorusu sorduğu izlenimini veriyordu; oysa gerçekte zaman kipini değiştiriyor ve birkaç sözcük ekliyordu&#46; Eliza yanıt verebileceği bir anahtar sözcüğü belirleyemezse, bunun yerine pek çok farklı ifadeye uyabilecek rastgele bir yanıt verirdi&#46; Örneğin kullanıcı şunu yazarsa Eliza kolayca kandırılabilirdi&#58;</u>". 

“Bu, Eliza&#39;nın ifadeyi anladığı ve devam sorusu sorduğu izlenimini veriyordu; oysa gerçekte zaman kipini değiştiriyor ve birkaç sözcük ekliyordu&#46; Eliza yanıt verebileceği bir anahtar sözcüğü belirleyemezse, bunun yerine pek çok farklı ifadeye uyabilecek rastgele bir yanıt verirdi&#46; Örneğin kullanıcı şunu yazarsa Eliza kolayca kandırılabilirdi&#58; "**Sen** bir <u>bisikletsin</u>”, “Ne zamandır **ben** bir <u>bisikletim</u>?” diye yanıtlayabilirdi; daha mantıklı bir yanıt vermek yerine&#46;

[![Eliza ile sohbet](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 İlk ELIZA programı hakkındaki videoyu izlemek için yukarıdaki görsele tıklayın

> Not&#58; Orijinal açıklamayı şu kaynaktan okuyabilirsiniz&#58; [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) 1966&#39;da yayımlanmıştır; bunun için bir ACM hesabınız olmalıdır&#46; Alternatif olarak Eliza hakkında şu kaynaktan bilgi edinebilirsiniz&#58; [Vikipedi](https://wikipedia.org/wiki/ELIZA)

## Alıştırma &#45; temel bir sohbet botu kodlama

Eliza gibi bir sohbet botu, kullanıcıdan girdi alan ve onu anlıyor, akıllıca yanıt veriyormuş gibi görünen bir programdır&#46; Eliza&#39;nın aksine botumuz, akıllı bir sohbet yürütüyormuş izlenimi veren birden fazla kurala sahip olmayacak&#46; Bunun yerine botumuzun tek bir becerisi olacak&#58; sıradan sohbetlerin neredeyse hepsinde işe yarayabilecek rastgele yanıtlarla konuşmayı sürdürmek&#46;

### Plan

Bir sohbet botu oluştururken izleyeceğiniz adımlar&#58;

1. Kullanıcıya botla nasıl etkileşim kuracağını açıklayan yönergeleri yazdırın
2. Bir döngü başlatın
   1. Kullanıcı girdisini alın
   2. Kullanıcı çıkmak istediyse döngüden çıkın
   3. Kullanıcı girdisini işleyip yanıtı belirleyin (bu durumda yanıt, olası genel yanıtlar listesinden rastgele seçilir)
   4. Yanıtı yazdırın
3. 2&#46; adıma dönün

### Botu oluşturma

Şimdi botu oluşturalım&#46; Önce birkaç ifade tanımlayacağız&#46;

1. Aşağıdaki rastgele yanıtları kullanarak bu botu Python&#39;da kendiniz oluşturun&#58;

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Size yol göstermesi için örnek bir çıktı aşağıda verilmiştir (kullanıcı girdisi, şu satırlarda yer alır&#58; `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    Görev için olası çözümlerden biri [burada](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀 Meydan okuma

Yukarıdaki “Durup düşünün” öğelerinden birini seçin ve bunu kodla uygulamaya çalışın ya da sözde kod kullanarak kâğıt üzerinde bir çözüm yazın&#46;

Bir sonraki derste doğal dili ayrıştırmaya ve makine öğrenimine yönelik başka yaklaşımlar öğreneceksiniz&#46;

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Gözden geçirme ve bireysel çalışma

Daha fazla okuma için aşağıdaki kaynaklara göz atın&#46;

### Kaynakça

1. Schubert, Lenhart, “Computational Linguistics”, *The Stanford Encyclopedia of Philosophy* (2020 İlkbahar Sürümü), Edward N. Zalta (ed.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton Üniversitesi, “About WordNet&#46;” [WordNet](https://wordnet.princeton.edu/)&#46; Princeton Üniversitesi&#46; 2010&#46; 

## Ödev 

[Bir bot arayın](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->