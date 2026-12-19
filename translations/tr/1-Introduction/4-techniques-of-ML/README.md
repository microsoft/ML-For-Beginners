# Makine Öğrenimi Teknikleri

Makine öğrenimi modellerini ve kullandıkları verileri oluşturma, kullanma ve sürdürme süreci, diğer birçok geliştirme iş akışından oldukça farklıdır. Bu derste süreci anlaşılır hâle getirecek ve bilmeniz gereken temel teknikleri ana hatlarıyla açıklayacağız. Şunları yapacaksınız:

- Makine öğreniminin temelindeki süreçleri genel hatlarıyla anlayacaksınız.
- 'Modeller', 'tahminler' ve 'eğitim verileri' gibi temel kavramları keşfedeceksiniz.

## [Ders öncesi sınav](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Yeni başlayanlar için makine öğrenimi - Makine Öğrenimi Teknikleri](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Bu dersi ele alan kısa videoyu izlemek için yukarıdaki görsele tıklayın.

## Giriş

Genel olarak, makine öğrenimi (ML) süreci, birkaç adımdan oluşur:

1. **Soruyu belirleyin**. Çoğu ML süreci, basit bir koşullu programla veya kural tabanlı bir sistemle yanıtlanamayan bir soruyla başlar. Bu sorular genellikle bir veri koleksiyonuna dayalı tahminlerle ilgilidir.
2. **Verileri toplayın ve hazırlayın**. Sorunuzu yanıtlayabilmek için verilere ihtiyacınız var. Verilerinizin kalitesi ve bazen de miktarı, ilk sorunuzu ne kadar iyi yanıtlayabileceğinizi belirler. Verileri görselleştirmek bu aşamanın önemli bir parçasıdır. Bu aşamada ayrıca model oluşturmak için verilerin eğitim ve test gruplarına ayrılması da yer alır.
3. **Bir eğitim yöntemi seçin**. Sorunuza ve verilerinizin niteliğine bağlı olarak, verilerinizi en iyi şekilde yansıtacak ve bunlara ilişkin doğru tahminler yapacak bir modeli nasıl eğiteceğinizi seçmeniz gerekir. Bu, ML sürecinizin özel uzmanlık ve çoğu zaman kayda değer miktarda deneme gerektiren bölümüdür.
4. **Modeli eğitin**. Eğitim verilerinizi kullanarak, verilerdeki örüntüleri tanıması için bir modeli çeşitli algoritmalarla eğitirsiniz. Model, daha iyi bir model oluşturmak amacıyla verilerin belirli bölümlerine diğerlerinden daha fazla ağırlık verecek şekilde ayarlanabilen dahili ağırlıklardan yararlanabilir.
5. **Modeli değerlendirin**. Daha önce hiç görülmemiş verileri (test verilerinizi) modelin performansını görmek için topladığınız veri kümesinden kullanırsınız.
6. **Parametre ayarı**. Modelinizin performansına bağlı olarak, modeli eğitmek için kullanılan algoritmaların davranışını denetleyen farklı parametreleri veya değişkenleri kullanarak süreci yeniden gerçekleştirebilirsiniz.
7. **Tahmin edin**. Modelinizin doğruluğunu test etmek için yeni girdiler kullanın.

## Hangi soruyu sormalı?

Bilgisayarlar, verilerdeki gizli örüntüleri keşfetme konusunda özellikle başarılıdır. Bu özellik, belirli bir alanla ilgili olup koşullu kurallara dayalı bir sistem oluşturarak kolayca yanıtlanamayan soruları olan araştırmacılar için çok yararlıdır. Örneğin aktüeryal bir görevde, bir veri bilimci sigara içenlerle içmeyenlerin ölüm oranları üzerine elle hazırlanmış kurallar oluşturabilir.

Ancak denkleme başka birçok değişken eklendiğinde, geçmiş sağlık kayıtlarına dayanarak gelecekteki ölüm oranlarını tahmin etmede bir ML modeli daha verimli olabilir. Daha iç açıcı bir örnek olarak, enlem, boylam, iklim değişikliği, okyanusa yakınlık, jet akımı örüntüleri ve daha fazlasını içeren verilere dayanarak belirli bir konumda nisan ayının hava durumunu tahmin etmek verilebilir.

✅ Bu [slayt destesi](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) hava durumu modelleri hakkındaki içerik, hava durumu analizinde ML kullanımına tarihsel bir bakış sunuyor.  

## Ön hazırlık görevleri

Modelinizi oluşturmaya başlamadan önce tamamlamanız gereken birkaç görev var. Sorunuzu sınamak ve bir modelin tahminlerine dayalı bir hipotez oluşturmak için birkaç unsuru belirleyip yapılandırmanız gerekir.

### Veriler

Sorunuzu herhangi bir kesinlikle yanıtlayabilmek için doğru türde yeterli miktarda veriye ihtiyacınız var. Bu aşamada yapmanız gereken iki şey var:

- **Veri toplama**. Veri analizinde adaletle ilgili önceki dersi göz önünde bulundurarak verilerinizi dikkatle toplayın. Verilerin kaynaklarının farkında olun, taşıyabilecekleri içsel yanlılıkları göz önünde bulundurun ve kökenlerini belgeleyin.
- **Verileri hazırlama**. Veri hazırlama sürecinde birkaç adım vardır. Veriler farklı kaynaklardan geliyorsa bunları bir araya getirmeniz ve normalleştirmeniz gerekebilir. Dizeleri sayılara dönüştürmek gibi çeşitli yöntemlerle verilerin kalitesini ve miktarını artırabilirsiniz (burada yaptığımız gibi [Kümeleme](../../5-Clustering/1-Visualize/README.md)). Ayrıca orijinal verilere dayanarak yeni veriler de oluşturabilirsiniz (burada yaptığımız gibi [Sınıflandırma](../../4-Classification/1-Introduction/README.md)). Verileri temizleyip düzenleyebilirsiniz (öncesinde yapacağımız gibi [Web Uygulaması](../../3-Web-App/README.md) dersinde). Son olarak, kullandığınız eğitim tekniklerine bağlı olarak verileri rastgeleleştirmeniz ve karıştırmanız da gerekebilir.

✅ Verilerinizi topladıktan ve işledikten sonra, biçimlerinin amaçladığınız soruyu yanıtlamaya uygun olup olmadığını kontrol etmek için biraz zaman ayırın. Verilerin, verilen görevde iyi sonuç vermediğini görebilirsiniz; tıpkı [Kümeleme](../../5-Clustering/1-Visualize/README.md) derslerimizde göreceğimiz gibi!!

### Özellikler ve hedef

Bir [özellik](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) verilerinizin ölçülebilir bir niteliğidir. Birçok veri kümesinde 'tarih', 'boyut' veya 'renk' gibi bir sütun başlığıyla ifade edilir. Genellikle şu şekilde gösterilen özellik değişkeniniz `X` kodda, bir modeli eğitmek için kullanılacak girdi değişkenini temsil eder.

Hedef, tahmin etmeye çalıştığınız şeydir. Genellikle şu şekilde gösterilen hedef `y` kodda, verilerinize sormaya çalıştığınız sorunun yanıtını temsil eder: Aralık ayında hangi **renk** balkabakları en ucuz olacak? San Francisco'da hangi mahallelerin gayrimenkul **fiyatı**? en iyi olacak? Hedef bazen etiket niteliği olarak da adlandırılır.

### Özellik değişkeninizi seçme

🎓 **Özellik Seçimi ve Özellik Çıkarımı** Model oluştururken hangi değişkeni seçeceğinizi nasıl anlarsınız? En iyi performans gösteren model için doğru değişkenleri seçmek amacıyla muhtemelen özellik seçimi veya özellik çıkarımı sürecinden geçersiniz. Ancak bunlar aynı şey değildir: "Özellik çıkarımı, özgün özelliklerin işlevlerinden yeni özellikler oluştururken özellik seçimi özelliklerin bir alt kümesini döndürür." ([kaynak](https://wikipedia.org/wiki/Feature_selection))

### Verilerinizi görselleştirin

Veri bilimcisinin araç setinin önemli bir parçası, Seaborn veya MatPlotLib gibi birçok mükemmel kitaplığı kullanarak verileri görselleştirme olanağıdır. Verilerinizi görsel olarak sunmak, yararlanabileceğiniz gizli korelasyonları ortaya çıkarmanızı sağlayabilir. Görselleştirmeleriniz, yanlılığı veya dengesiz verileri fark etmenize de yardımcı olabilir (burada gördüğümüz gibi [Sınıflandırma](../../4-Classification/2-Classifiers-1/README.md)).

### Veri kümenizi bölün

Eğitime başlamadan önce, veri kümenizi verileri iyi temsil etmeye devam eden, ancak boyutları eşit olmayan iki veya daha fazla parçaya bölmeniz gerekir.

- **Eğitim**. Veri kümesinin bu bölümü, modeli eğitmek üzere modele uydurulur. Bu küme, özgün veri kümesinin büyük çoğunluğunu oluşturur.
- **Test**. Test veri kümesi, genellikle özgün verilerden derlenen ve oluşturulan modelin performansını doğrulamak için kullandığınız bağımsız bir veri grubudur.
- **Doğrulama**. Doğrulama kümesi, modelin hiperparametrelerini veya mimarisini ayarlayarak modeli iyileştirmek için kullandığınız, bağımsız ve daha küçük bir örnek grubudur. Verilerinizin boyutuna ve sorduğunuz soruya bağlı olarak bu üçüncü kümeyi oluşturmanız gerekmeyebilir (burada belirttiğimiz gibi [Zaman Serisi Tahmini](../../7-TimeSeries/1-Introduction/README.md)).

## Model oluşturma

Eğitim verilerinizi kullanarak, çeşitli algoritmalarla bir model, yani verilerinizin istatistiksel bir temsilini oluşturmayı ve onu **eğitmeyi** amaçlarsınız. Bir modeli eğitmek, onu verilerle tanıştırır ve keşfettiği algılanan örüntüler hakkında varsayımlarda bulunmasına, bunları doğrulamasına ve kabul ya da reddetmesine olanak tanır.

### Bir eğitim yöntemi seçin

Sorunuza ve verilerinizin niteliğine bağlı olarak, modeli eğitmek için bir yöntem seçersiniz. [Scikit-learn belgelerini](https://scikit-learn.org/stable/user_guide.html) adım adım inceleyerek - bu kursta bu kitaplığı kullanıyoruz - bir modeli eğitmenin birçok yolunu keşfedebilirsiniz. Deneyiminize bağlı olarak en iyi modeli oluşturmak için birkaç farklı yöntemi denemeniz gerekebilir. Veri bilimcilerin, modele daha önce görmediği verileri sunarak, doğruluğu ve yanlılığı kontrol ederek ve kaliteyi düşüren diğer sorunları inceleyerek modelin performansını değerlendirdiği ve eldeki görev için en uygun eğitim yöntemini seçtiği bir süreçten geçmeniz olasıdır.

### Bir modeli eğitin

Eğitim verileriniz hazır olduğunda, bir model oluşturmak için bu verileri modele 'uydurabilirsiniz'. Birçok ML kitaplığında 'model.fit' kodunu göreceksiniz; bu aşamada özellik değişkeninizi bir değerler dizisi olarak gönderirsiniz (genellikle 'X') ve bir hedef değişkeni (genellikle 'y').

### Modeli değerlendirin

Eğitim süreci tamamlandığında (büyük bir modeli eğitmek çok sayıda yineleme veya 'epoch' gerektirebilir), modelin performansını ölçmek için test verilerini kullanarak modelin kalitesini değerlendirebilirsiniz. Bu veriler, modelin daha önce analiz etmediği özgün verilerin bir alt kümesidir. Modelinizin kalitesine ilişkin ölçümleri bir tabloda görüntüleyebilirsiniz.

🎓 **Model uydurma**

Makine öğrenimi bağlamında model uydurma, modelin aşina olmadığı verileri analiz etmeye çalışırken kullandığı temel işlevin doğruluğunu ifade eder.

🎓 **Eksik öğrenme** ve **aşırı öğrenme** modelin kalitesini düşüren yaygın sorunlardır; çünkü model veriye ya yeterince iyi ya da gereğinden fazla uyar. Bu durum, modelin eğitim verileriyle ya gereğinden fazla ya da yetersiz ölçüde örtüşen tahminler yapmasına neden olur. Aşırı öğrenmiş bir model, verilerin ayrıntılarını ve gürültüsünü çok iyi öğrendiği için eğitim verilerini aşırı başarılı biçimde tahmin eder. Eksik öğrenmiş bir model ise eğitim verilerini veya henüz 'görmediği' verileri doğru bir şekilde analiz edemediğinden isabetli değildir.

![aşırı öğrenmiş model](../../../../translated_images/tr/overfitting.1c132d92bfd93cb6.webp)
> İnfografik: [Jen Looper](https://twitter.com/jenlooper)

## Parametre ayarı

İlk eğitim tamamlandıktan sonra modelin kalitesini inceleyin ve 'hiperparametrelerini' değiştirerek modeli iyileştirmeyi değerlendirin. Süreç hakkında daha fazla bilgiyi [belgelerde bulabilirsiniz](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Tahmin

Bu aşamada modelinizin doğruluğunu test etmek için tamamen yeni veriler kullanabilirsiniz. Modeli üretimde kullanmak üzere web varlıkları oluşturduğunuz 'uygulamalı' bir ML ortamında bu süreç, kullanıcı girdisi toplamayı içerebilir (örneğin bir düğmeye basılması) bir değişken ayarlayıp çıkarım veya değerlendirme için modele göndermek üzere.

Bu derslerde, bir veri bilimcisinin tüm uygulamalarını ve daha fazlasını yerine getirerek 'tam yığın' ML mühendisi olma yolunda ilerlerken bu adımları verileri hazırlamak, oluşturmak, test etmek, değerlendirmek ve tahminlerde bulunmak için nasıl kullanacağınızı keşfedeceksiniz.

---

## 🚀Meydan okuma

Bir ML uygulayıcısının adımlarını yansıtan bir akış şeması çizin. Sürecin şu anda hangi aşamasındasınız? Hangi aşamada zorlanacağınızı düşünüyorsunuz? Size kolay görünen ne?

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Gözden geçirme ve bireysel çalışma

Günlük işlerini anlatan veri bilimcilerle yapılan röportajları çevrimiçi olarak arayın. İşte [bir örnek](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Ödev

[Bir veri bilimciyle röportaj yapın](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->