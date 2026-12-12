# Makine Öğrenimi Teknikleri

Makine öğrenimi modellerini ve kullandıkları verileri oluşturma, kullanma ve sürdürme süreci, diğer birçok geliştirme iş akışından oldukça farklıdır. Bu derste süreci anlaşılır hâle getirecek ve bilmeniz gereken temel teknikleri açıklayacağız. Şunları yapacaksınız:

- Makine öğreniminin temelindeki süreçleri genel hatlarıyla anlayacaksınız.
- 'Modeller', 'tahminler' ve 'eğitim verileri' gibi temel kavramları keşfedeceksiniz.

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Yeni başlayanlar için makine öğrenimi - Makine Öğrenimi Teknikleri](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Bu derste ele alınan konuları kısaca anlatan videoyu izlemek için yukarıdaki görsele tıklayın.

## Giriş

Genel hatlarıyla, makine öğrenimi oluşturma (ML) süreci birkaç adımdan oluşur:

1. **Soruyu belirleyin**. Çoğu ML süreci, basit bir koşullu programla veya kural tabanlı bir motorla yanıtlanamayan bir soruyla başlar. Bu sorular genellikle bir veri koleksiyonuna dayalı tahminlerle ilgilidir.
2. **Verileri toplayın ve hazırlayın**. Sorunuzu yanıtlayabilmek için verilere ihtiyacınız var. Verilerinizin kalitesi ve bazen miktarı, ilk sorunuzu ne kadar iyi yanıtlayabileceğinizi belirler. Verileri görselleştirmek bu aşamanın önemli bir parçasıdır. Bu aşamada ayrıca bir model oluşturmak için veriler eğitim ve test gruplarına ayrılır.
3. **Bir eğitim yöntemi seçin**. Sorunuza ve verilerinizin niteliğine bağlı olarak, verilerinizi en iyi şekilde yansıtan ve onlara dayanarak doğru tahminler yapan bir modeli nasıl eğiteceğinizi seçmeniz gerekir. ML sürecinizin bu aşaması, özel uzmanlık ve çoğu zaman kayda değer miktarda deneme gerektirir.
4. **Modeli eğitin**. Eğitim verilerinizi kullanarak, verilerdeki örüntüleri tanıması için bir modeli çeşitli algoritmalarla eğitirsiniz. Daha iyi bir model oluşturmak için model, verilerin belirli bölümlerine diğerlerinden daha fazla öncelik verecek şekilde ayarlanabilen dahili ağırlıklardan yararlanabilir.
5. **Modeli değerlendirin**. Modelin nasıl performans gösterdiğini görmek için daha önce hiç görülmemiş verileri (test verilerinizi) topladığınız veri kümesinden kullanırsınız.
6. **Parametre ayarı**. Modelinizin performansına bağlı olarak, modeli eğitmek için kullanılan algoritmaların davranışını denetleyen farklı parametreler veya değişkenler kullanarak süreci tekrarlayabilirsiniz.
7. **Tahmin edin**. Modelinizin doğruluğunu sınamak için yeni girdiler kullanın.

## Hangi soruyu sormalı?

Bilgisayarlar, verilerdeki gizli örüntüleri keşfetme konusunda özellikle başarılıdır. Bu özellik, koşullara dayalı bir kural motoru oluşturarak kolayca yanıtlanamayan soruları olan araştırmacılar için çok yararlıdır. Örneğin, aktüeryal bir görevde bir veri bilimci, sigara içenlerle içmeyenlerin ölüm oranları üzerine elle hazırlanmış kurallar oluşturabilir.

Ancak denkleme başka birçok değişken eklendiğinde, geçmiş sağlık kayıtlarına dayanarak gelecekteki ölüm oranlarını tahmin etmede bir ML modeli daha verimli olabilir. Daha iç açıcı bir örnek olarak, enlem, boylam, iklim değişikliği, okyanusa yakınlık, jet akımı örüntüleri ve daha fazlasını içeren verilere dayanarak belirli bir yerde nisan ayı için hava tahmini yapmak verilebilir.

✅ Bu [slayt sunumu](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) hava durumu modelleri üzerine olan bu sunum, hava analizinde ML kullanımına tarihsel bir bakış sunuyor.  

## Model oluşturmadan önce yapılacaklar

Modelinizi oluşturmaya başlamadan önce tamamlamanız gereken birkaç görev var. Sorunuzu sınamak ve bir modelin tahminlerine dayalı bir hipotez oluşturmak için birkaç unsuru belirleyip yapılandırmanız gerekir.

### Veriler

Sorunuzu herhangi bir kesinlikle yanıtlayabilmek için doğru türde yeterli miktarda veriye ihtiyacınız var. Bu aşamada yapmanız gereken iki şey var:

- **Verileri toplayın**. Veri analizinde adalet konusunu ele alan önceki dersi göz önünde bulundurarak verilerinizi dikkatle toplayın. Verilerin kaynaklarının ve içerebilecekleri önyargıların farkında olun ve kaynağını belgeleyin.
- **Verileri hazırlayın**. Veri hazırlama sürecinde birkaç adım bulunur. Veriler farklı kaynaklardan geliyorsa onları bir araya getirmeniz ve normalleştirmeniz gerekebilir. Dizeleri sayılara dönüştürmek gibi çeşitli yöntemlerle verilerin kalitesini ve miktarını artırabilirsiniz (tıpkı ... dersinde yaptığımız gibi [Kümeleme](../../5-Clustering/1-Visualize/README.md)). Ayrıca orijinal verilere dayanarak yeni veriler de oluşturabilirsiniz (tıpkı ... dersinde yaptığımız gibi [Sınıflandırma](../../4-Classification/1-Introduction/README.md)). Verileri temizleyip düzenleyebilirsiniz (... öncesinde yapacağımız gibi [Web Uygulaması](../../3-Web-App/README.md) dersinde). Son olarak, kullandığınız eğitim tekniklerine bağlı olarak verileri rastgeleleştirmeniz ve karıştırmanız da gerekebilir.

✅ Verilerinizi topladıktan ve işledikten sonra, verilerin biçiminin amaçladığınız soruyu yanıtlamanıza olanak tanıyıp tanımadığını görmek için biraz zaman ayırın. Kümeleme derslerimizde göreceğimiz gibi, veriler belirli görevinizde iyi sonuç vermeyebilir: [Kümeleme](../../5-Clustering/1-Visualize/README.md) derslerimizde!

### Özellikler ve Hedef

Bir [özellik](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) verilerinizin ölçülebilir bir niteliğidir. Birçok veri kümesinde 'tarih', 'boyut' veya 'renk' gibi bir sütun başlığıyla ifade edilir. Genellikle şu şekilde gösterilen özellik değişkeniniz, `X` kodda, bir modeli eğitmek için kullanılacak girdi değişkenini temsil eder.

Hedef, tahmin etmeye çalıştığınız şeydir. Genellikle şu şekilde gösterilen hedef, `y` kodda, verilerinize sormaya çalıştığınız sorunun yanıtını ifade eder: Aralık ayında hangi **renk** kabaklar en ucuz olacak? San Francisco'da hangi mahallelerde en iyi gayrimenkul **fiyatları**? Hedef bazen etiket niteliği olarak da adlandırılır.

### Özellik değişkeninizi seçme

🎓 **Özellik Seçimi ve Özellik Çıkarımı** Bir model oluştururken hangi değişkeni seçeceğinizi nasıl bilebilirsiniz? En iyi performans gösteren model için doğru değişkenleri seçmek amacıyla muhtemelen özellik seçimi veya özellik çıkarımı sürecinden geçeceksiniz. Ancak bunlar aynı şey değildir: “Özellik çıkarımı, orijinal özelliklerin fonksiyonlarından yeni özellikler oluştururken özellik seçimi, özelliklerin bir alt kümesini döndürür.” ([kaynak](https://wikipedia.org/wiki/Feature_selection))

### Verilerinizi görselleştirin

Bir veri bilimcisinin araç setinin önemli bir parçası, Seaborn veya MatPlotLib gibi çeşitli mükemmel kütüphaneleri kullanarak verileri görselleştirme becerisidir. Verilerinizi görsel olarak sunmak, yararlanabileceğiniz gizli korelasyonları ortaya çıkarmanızı sağlayabilir. Görselleştirmeleriniz önyargıları veya dengesiz verileri fark etmenize de yardımcı olabilir (... dersinde gördüğümüz gibi [Sınıflandırma](../../4-Classification/2-Classifiers-1/README.md)).

### Veri kümenizi bölün

Eğitimden önce, veri kümenizi verileri hâlâ iyi temsil eden, ancak eşit olmayan büyüklükte iki veya daha fazla parçaya ayırmanız gerekir.

- **Eğitim**. Veri kümesinin bu bölümü modeli eğitmek için modele uydurulur. Bu küme, orijinal veri kümesinin çoğunluğunu oluşturur.
- **Test**. Test veri kümesi, genellikle orijinal verilerden alınan bağımsız bir veri grubudur ve oluşturulan modelin performansını doğrulamak için kullanılır.
- **Doğrulama**. Doğrulama kümesi, modelin hiperparametrelerini veya mimarisini ayarlayıp iyileştirmek için kullandığınız daha küçük, bağımsız bir örnek grubudur. Verilerinizin boyutuna ve sorduğunuz soruya bağlı olarak bu üçüncü kümeyi oluşturmanız gerekmeyebilir (... dersinde belirttiğimiz gibi [Zaman Serisi Tahmini](../../7-TimeSeries/1-Introduction/README.md)).

## Model oluşturma

Eğitim verilerinizi kullanarak amacınız, çeşitli algoritmalar yardımıyla bir model, yani verilerinizin istatistiksel bir temsilini oluşturmak ve onu **eğitmektir** . Bir modeli eğitmek, onu verilerle tanıştırır ve keşfettiği algılanan örüntüler hakkında varsayımlarda bulunmasını, bunları doğrulamasını ve kabul ya da reddetmesini sağlar.

### Bir eğitim yöntemi seçin

Sorunuza ve verilerinizin niteliğine bağlı olarak modeli eğitmek için bir yöntem seçersiniz. [Scikit-learn belgelerini](https://scikit-learn.org/stable/user_guide.html) adım adım inceleyerek — bu kursta kullandığımız kütüphane — bir modeli eğitmenin birçok yolunu keşfedebilirsiniz. Deneyiminize bağlı olarak en iyi modeli oluşturmak için birkaç farklı yöntemi denemeniz gerekebilir. Veri bilimcilerin model performansını değerlendirmek için modele daha önce görmediği verileri verip doğruluğunu, önyargısını ve kaliteyi düşüren diğer sorunları kontrol ettiği ve eldeki göreve en uygun eğitim yöntemini seçtiği bir süreçten geçmeniz muhtemeldir.

### Bir modeli eğitin

Eğitim verileriniz hazır olduğuna göre, bir model oluşturmak için verileri modele 'uydurabilirsiniz'. Birçok ML kütüphanesinde 'model.fit' kodunu göreceksiniz; bu aşamada özellik değişkeninizi bir değerler dizisi olarak gönderirsiniz (genellikle 'X') ve bir hedef değişkeni (genellikle 'y').

### Modeli değerlendirin

Eğitim süreci tamamlandığında (büyük bir modeli eğitmek için çok sayıda yineleme veya 'dönem' gerekebilir), performansını ölçmek için test verilerini kullanarak modelin kalitesini değerlendirebilirsiniz. Bu veriler, modelin daha önce analiz etmediği orijinal verilerin bir alt kümesidir. Modelinizin kalitesiyle ilgili ölçütleri içeren bir tablo yazdırabilirsiniz.

🎓 **Model uydurma**

Makine öğrenimi bağlamında model uydurma, modelin aşina olmadığı verileri analiz etmeye çalışırken temelindeki fonksiyonun ne kadar doğru olduğunu ifade eder.

🎓 **Yetersiz uyum** ve **aşırı uyum** modelin kalitesini düşüren yaygın sorunlardır. Model, veriye ya yeterince iyi ya da gereğinden fazla iyi uyar. Bu durum, modelin eğitim verileriyle ya çok yakından ya da yeterince yakından örtüşmeyen tahminler yapmasına yol açar. Aşırı uyumlu bir model, verilerin ayrıntılarını ve gürültüsünü gereğinden fazla öğrendiği için eğitim verilerini çok iyi tahmin eder. Yetersiz uyumlu bir model ise ne eğitim verilerini ne de henüz 'görmediği' verileri doğru biçimde analiz edebildiğinden isabetli değildir.

![aşırı uyumlu model](../../../../translated_images/tr/overfitting.1c132d92bfd93cb6.webp)
> İnfografik: [Jen Looper](https://twitter.com/jenlooper)

## Parametre ayarı

İlk eğitiminiz tamamlandığında modelin kalitesini gözlemleyin ve 'hiperparametrelerini' değiştirerek modeli iyileştirmeyi değerlendirin. Süreç hakkında daha fazla bilgi edinin [belgelerde](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Tahmin

Bu aşamada, modelinizin doğruluğunu sınamak için tamamen yeni veriler kullanabilirsiniz. Modeli üretimde kullanmak üzere web varlıkları oluşturduğunuz 'uygulamalı' bir ML ortamında bu süreç, kullanıcı girdisi toplamayı içerebilir (örneğin bir düğmeye basılması) bir değişkeni ayarlamak ve çıkarım ya da değerlendirme için modele göndermek üzere.

Bu derslerde, 'tam yığın' ML mühendisi olma yolculuğunuzda ilerlerken bir veri bilimcisinin tüm becerilerini ve daha fazlasını edinmek için bu adımları verileri hazırlama, oluşturma, test etme, değerlendirme ve tahmin yapma süreçlerinde nasıl kullanacağınızı keşfedeceksiniz.

---

## 🚀Görev

Bir ML uygulayıcısının izlediği adımları gösteren bir akış şeması çizin. Sürecin şu anda hangi aşamasında olduğunuzu düşünüyorsunuz? Hangi aşamada zorlanacağınızı tahmin ediyorsunuz? Size kolay görünen neler var?

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Gözden Geçirme ve Bireysel Çalışma

Veri bilimcilerin günlük işlerini anlattığı röportajları çevrimiçi arayın. İşte [bir](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Ödev

[Bir veri bilimciyle röportaj yapın](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->