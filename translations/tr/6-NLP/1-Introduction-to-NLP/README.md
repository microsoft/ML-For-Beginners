# Doğal dil işlemeye giriş

Bu derste, şu alanın kısa bir tarihçesi ve önemli kavramları ele alınmaktadır&#58; *doğal dil işleme*, şu alanın bir alt dalı olan *hesaplamalı dilbilim*.

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Giriş

Yaygın olarak bilinen adıyla NLP, makine öğrenmesinin uygulanıp üretim yazılımlarında kullanıldığı en tanınmış alanlardan biridir&#46;

✅ Her gün kullandığınız ve muhtemelen içinde NLP bulunan yazılımları düşünebiliyor musunuz? Peki ya kelime işlem programlarınız veya düzenli kullandığınız mobil uygulamalar?

Şunları öğreneceksiniz&#58;

- **Dillerin fikri**. Dillerin nasıl geliştiği ve başlıca çalışma alanlarının neler olduğu&#46;
- **Tanımlar ve kavramlar**. Ayrıca bilgisayarların metni nasıl işlediğine ilişkin tanımları ve kavramları, ayrıştırma, dil bilgisi, isimleri ve fiilleri belirleme gibi konuları öğreneceksiniz&#46; Bu derste bazı kodlama görevleri var ve ilerleyen derslerde kodlamayı öğreneceğiniz birkaç önemli kavram tanıtılıyor&#46;

## Hesaplamalı dilbilim

Hesaplamalı dilbilim, bilgisayarların dillerle nasıl çalışabileceğini, hatta onları nasıl anlayıp çevirebileceğini ve onlarla nasıl iletişim kurabileceğini inceleyen, onlarca yıldır süregelen bir araştırma ve geliştirme alanıdır&#46; Doğal dil işleme (NLP) ise bilgisayarların “doğal” yani insan dillerini nasıl işleyebileceğine odaklanan ilgili bir alandır&#46;

### Örnek &#45; telefonla dikte

Telefonunuza yazmak yerine hiç dikte ettiyseniz veya sanal bir asistana soru sorduysanız, konuşmanız metne dönüştürülmüş ve ardından işlenmiş ya da *ayrıştırılmıştır* konuştuğunuz dilden&#46; Algılanan anahtar kelimeler daha sonra telefonun veya asistanın anlayıp işlem yapabileceği bir biçime dönüştürülmüştür&#46;

![anlama](../../../../translated_images/tr/comprehension.619708fc5959b0f6.webp)
> Gerçek dilsel anlama zordur! Görselin sahibi&#58; [Jen Looper](https://twitter.com/jenlooper)

### Bu teknoloji nasıl mümkün oluyor?

Bu, birinin bunu yapmak için bir bilgisayar programı yazması sayesinde mümkün&#46; Birkaç on yıl önce bazı bilim kurgu yazarları, insanların çoğunlukla bilgisayarlarıyla konuşacağını ve bilgisayarların ne demek istediklerini her zaman tam olarak anlayacağını öngörmüştü&#46; Ne yazık ki bunun birçok kişinin düşündüğünden daha zor bir sorun olduğu ortaya çıktı&#46; Günümüzde çok daha iyi anlaşılıyor olsa da konu bir cümlenin anlamını kavramak olduğunda “kusursuz” doğal dil işlemeyi başarmanın önünde önemli zorluklar var&#46; Bu sorun, özellikle mizahı anlamak veya bir cümledeki alaycılık gibi duyguları saptamak söz konusu olduğunda oldukça zordur&#46;

Bu noktada, öğretmenin cümledeki dil bilgisi ögelerini anlattığı okul derslerini hatırlıyor olabilirsiniz&#46; Bazı ülkelerde öğrencilere dil bilgisi ve dilbilim ayrı bir ders olarak öğretilir; ancak pek çok ülkede bu konular bir dil öğreniminin parçası olarak ele alınır&#58; ilkokulda ana diliniz (okuma ve yazmayı öğrenirken) ve belki de ortaokulda ya da lisede ikinci bir dil öğrenirken&#46; İsimleri fiillerden veya zarfları sıfatlardan ayırma konusunda uzman değilseniz endişelenmeyin!

Şu ikisi arasındaki farkı anlamakta zorlanıyorsanız&#58; *geniş zaman* ve *şimdiki zaman*, yalnız değilsiniz&#46; Bu, bir dili anadili olarak konuşanlar için bile pek çok kişinin zorlandığı bir konudur&#46; İyi haber şu ki bilgisayarlar biçimsel kuralları uygulamakta gerçekten iyidir ve bir cümleyi bir insan kadar iyi *ayrıştırabilen* kodlar yazmayı öğreneceksiniz&#46; Daha sonra inceleyeceğiniz asıl zorluk, cümlenin *anlamını*, ve *duygu tonunu*, kavramaktır&#46;

## Ön koşullar

Bu dersin temel ön koşulu, dersin dilini okuyup anlayabilmektir&#46; Çözmeniz gereken matematik problemleri veya denklemler yok&#46; Dersin özgün yazarı bu dersi İngilizce yazmış olsa da başka dillere de çevrilmiştir; dolayısıyla bir çevirisini okuyor olabilirsiniz&#46; Farklı dillerin çeşitli dil bilgisi kurallarını (karşılaştırmak için farklı dillerden bir dizi örnek kullanılıyor)&#46; Bunlar *çevrilmemiştir* ancak açıklama metni çevrilmiştir; dolayısıyla anlamı açık olmalıdır&#46;

Kodlama görevlerinde Python kullanacaksınız ve örnekler Python 3&#46;8 kullanıyor&#46;

Bu bölümde aşağıdakilere ihtiyacınız olacak ve bunları kullanacaksınız&#58;

- **Python 3&#39;te anlama**.  Python 3 programlama dilini anlama; bu derste girdi, döngüler, dosya okuma ve diziler kullanılıyor&#46;
- **Visual Studio Code &#43; uzantı**. Visual Studio Code&#39;u ve Python uzantısını kullanacağız&#46; İsterseniz seçtiğiniz bir Python IDE&#39;sini de kullanabilirsiniz&#46;
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) Python için basitleştirilmiş bir metin işleme kütüphanesidir&#46; Sisteminize yüklemek için TextBlob sitesindeki yönergeleri izleyin (aşağıda gösterildiği gibi külliyatları da yükleyin):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 İpucu&#58; Python&#39;ı doğrudan VS Code ortamlarında çalıştırabilirsiniz&#46; Daha fazla bilgi için [belgelere](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) bakın&#46;

## Makinelerle konuşmak

Bilgisayarların insan dilini anlamasını sağlamaya yönelik çalışmaların geçmişi onlarca yıl öncesine uzanır ve doğal dil işlemeyi ele alan ilk bilim insanlarından biri *Alan Turing&#39;di*.

### “Turing testi”

Turing, 1950&#39;lerde *yapay zekâ* üzerine araştırma yaparken, bir insana ve bir bilgisayara (yazılı yazışma yoluyla) bir konuşma testi uygulanıp uygulanamayacağını düşündü&#46; Bu testte konuşmaya katılan insan, başka bir insanla mı yoksa bilgisayarla mı konuştuğundan emin olamayacaktı&#46;

Belirli bir süre konuştuktan sonra insan yanıtların bir bilgisayardan gelip gelmediğini anlayamazsa, bilgisayarın *düşündüğü*?

### simgesi &#45; “taklit oyunu”

Bu fikrin kaynağı, şu adlı bir parti oyunuydu&#58; *Taklit Oyunu* Bu oyunda sorgulayıcı tek başına bir odada bulunur ve iki kişiden hangisinin (başka bir odada) sırasıyla erkek, hangisinin kadın olduğunu belirlemekle görevlendirilir&#46; Sorgulayıcı notlar gönderebilir ve gizemli kişinin cinsiyetini yazılı yanıtlardan ortaya çıkaracak sorular düşünmeye çalışmalıdır&#46; Elbette diğer odadaki oyuncular, sorgulayıcıyı yanıltacak veya şaşırtacak şekilde yanıt vererek onu kandırmaya çalışırken, dürüstçe yanıt veriyormuş izlenimi de yaratırlar&#46;

### Eliza&#39;yı geliştirmek

1960&#39;larda, MIT&#39;de çalışan ve adı *Joseph Weizenbaum olan bir bilim insanı* şunu geliştirdi&#58; [*Eliza*](https://wikipedia.org/wiki/ELIZA), insana sorular soran ve yanıtlarını anlıyormuş izlenimi veren bir bilgisayar “terapisti”&#46; Ancak Eliza bir cümleyi ayrıştırıp belirli dil bilgisi yapılarını ve anahtar kelimeleri belirleyerek makul bir yanıt verebilse de cümleyi *anladığı* söylenemezdi&#46; Eliza&#39;ya şu biçimde bir cümle verilirse&#58; "**Ben** <u>üzgünüm</u>” cümledeki kelimelerin yerini değiştirebilir ve bazılarını başka kelimelerle değiştirerek “Ne zamandır **üzgünsün** <u>üzgün</u>". 

Eliza&#39;nın ifadeyi anladığı ve devam sorusu sorduğu izlenimini veriyordu; oysa gerçekte zaman kipini değiştirip birkaç kelime ekliyordu&#46; Eliza yanıt verebildiği bir anahtar kelimeyi belirleyemezse, bunun yerine birçok farklı ifadeye uyabilecek rastgele bir yanıt verirdi&#46; Örneğin, kullanıcı şunu yazarsa Eliza kolayca kandırılabilirdi&#58; "**Sen** bir <u>bisikletsin</u>” diye yanıt verebilirdi&#58; “Ne zamandır **bisiklet** bir <u>bisiklet</u>?”; daha mantıklı bir yanıt vermek yerine&#46;

[![Eliza ile sohbet](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Özgün ELIZA programı hakkındaki videoyu izlemek için yukarıdaki görsele tıklayın

> Not&#58; ACM hesabınız varsa 1966&#39;da yayımlanan özgün [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) açıklamasını okuyabilirsiniz&#46; Alternatif olarak Eliza hakkında [Wikipedia&#39;dan](https://wikipedia.org/wiki/ELIZA)

## Alıştırma &#45; temel bir sohbet botu kodlama

Eliza gibi bir sohbet botu, kullanıcı girdisi alan ve akıllıca anlayıp yanıt veriyormuş gibi görünen bir programdır&#46; Eliza&#39;nın aksine botumuzda, akıllı bir sohbet yürütüyormuş izlenimi veren birden fazla kural olmayacak&#46; Bunun yerine botumuzun tek bir yeteneği olacak&#58; neredeyse her basit sohbette işe yarayabilecek rastgele yanıtlarla konuşmayı sürdürmek&#46;

### Plan

Bir sohbet botu oluştururken izleyeceğiniz adımlar&#58;

1. Kullanıcıya botla nasıl etkileşim kuracağını açıklayan yönergeleri yazdırın
2. Bir döngü başlatın
   1. Kullanıcı girdisini alın
   2. Kullanıcı çıkmak istediyse döngüden çıkın
   3. Kullanıcı girdisini işleyip yanıtı belirleyin (bu durumda yanıt, olası genel yanıtlar listesinden rastgele seçilir)
   4. Yanıtı yazdırın
3. 2&#46; adıma geri dönün

### Botu oluşturma

Şimdi botu oluşturalım&#46; Önce bazı ifadeler tanımlayacağız&#46;

1. Aşağıdaki rastgele yanıtları kullanarak bu botu Python&#39;da kendiniz oluşturun&#58;

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Size yol göstermesi için örnek bir çıktı&#58; (kullanıcı girdisi, şu ifadeyle başlayan satırlardadır `>`):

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

## 🚀Meydan okuma

Yukarıdaki “Dur ve düşün” öğelerinden birini seçin ve ya kodla uygulamaya çalışın ya da kâğıt üzerinde sözde kod kullanarak bir çözüm yazın&#46;

Bir sonraki derste, doğal dili ayrıştırmaya ve makine öğrenmesine yönelik başka yaklaşımları öğreneceksiniz&#46;

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Gözden geçirme ve bireysel çalışma

İleri okuma için aşağıdaki kaynaklara göz atın&#46;

### Kaynaklar

1. Schubert, Lenhart, “Hesaplamalı Dilbilim”, *Stanford Felsefe Ansiklopedisi* (2020 Bahar Sürümü), Edward N. Zalta (ed.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton Üniversitesi, “WordNet Hakkında”&#46; [WordNet](https://wordnet.princeton.edu/)&#46; Princeton Üniversitesi&#46; 2010&#46; 

## Ödev 

[Bir bot arayın](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->