# Sonsöz: Gerçek dünyada makine öğrenimi


![Gerçek dünyada makine öğreniminin sketchnote özeti](../../../../translated_images/tr/ml-realworld.26ee274671615577.webp)
> Sketchnote: [Tomomi Imura](https://www.twitter.com/girlie_mac)

Bu müfredatta, verileri eğitime hazırlamanın ve makine öğrenimi modelleri oluşturmanın birçok yolunu öğrendiniz. Klasik regresyon, kümeleme, sınıflandırma, doğal dil işleme ve zaman serisi modellerinden oluşan bir dizi model geliştirdiniz. Tebrikler! Şimdi, bütün bunların ne işe yaradığını merak ediyor olabilirsiniz... Bu modellerin gerçek dünyadaki uygulamaları neler?

Sektörde genellikle derin öğrenimden yararlanan yapay zekâya büyük ilgi gösterilse de klasik makine öğrenimi modellerinin hâlâ değerli uygulamaları var. Hatta bu uygulamalardan bazılarını bugün kullanıyor olabilirsiniz! Bu derste, sekiz farklı sektörün ve konu alanının uygulamalarını daha yüksek performanslı, güvenilir, akıllı ve kullanıcılar için değerli hâle getirmek amacıyla bu tür modelleri nasıl kullandığını keşfedeceksiniz.

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finans

Finans sektörü, makine öğrenimi için pek çok fırsat sunar. Bu alandaki birçok problem, makine öğrenimi kullanılarak modellenmeye ve çözülmeye uygundur.

### Kredi kartı dolandırıcılığını tespit etme

Daha önce derste [k-means kümelemesini](../../5-Clustering/2-K-Means/README.md) öğrendik; peki bu yöntem kredi kartı dolandırıcılığıyla ilgili sorunları çözmek için nasıl kullanılabilir?

K-means kümeleme, kredi kartı dolandırıcılığını tespit etme tekniği olan **aykırı değer tespiti**. sırasında işe yarar. Bir veri kümesindeki gözlemlerdeki aykırı değerler veya sapmalar, kredi kartının olağan biçimde mi kullanıldığını, yoksa olağandışı bir durum mu olduğunu gösterebilir. Aşağıda bağlantısı verilen makalede gösterildiği gibi, kredi kartı verilerini k-means kümeleme algoritmasıyla sıralayabilir ve her işlemi ne kadar aykırı göründüğüne göre bir kümeye atayabilirsiniz. Ardından, dolandırıcılık içeren ve meşru işlemler bakımından en riskli kümeleri değerlendirebilirsiniz.
[Kaynak](https://ijariie.com/manuscript/4783)

### Varlık yönetimi

Varlık yönetiminde bir kişi ya da şirket, müşterileri adına yatırımları yönetir. Görevleri, uzun vadede serveti korumak ve büyütmektir; bu nedenle iyi performans gösteren yatırımları seçmek çok önemlidir.

Belirli bir yatırımın performansını değerlendirmenin bir yolu istatistiksel regresyondur. [Doğrusal regresyon](../../2-Regression/1-Tools/README.md) bir fonun belirli bir kıyas ölçütüne göre nasıl performans gösterdiğini anlamak için değerli bir araçtır. Regresyon sonuçlarının istatistiksel olarak anlamlı olup olmadığını ya da müşterinin yatırımlarını ne ölçüde etkileyeceğini de çıkarabiliriz. Ek risk faktörlerini hesaba katabileceğiniz çoklu regresyonla analizinizi daha da genişletebilirsiniz. Bunun belirli bir fon için nasıl işlediğine dair bir örnek için, regresyon kullanarak fon performansını değerlendirme hakkındaki aşağıdaki makaleye göz atın.
[Kaynak](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Eğitim

Eğitim sektörü de makine öğreniminin uygulanabileceği çok ilgi çekici bir alandır. Sınavlarda veya ödevlerde kopya çekildiğini tespit etmek ya da düzeltme sürecindeki kasıtlı veya kasıtsız önyargıları yönetmek gibi ele alınabilecek ilginç sorunlar vardır.

### Öğrenci davranışını tahmin etme

[Coursera](https://www.coursera.org/), çevrimiçi açık kurslar sunan bir platform olarak, birçok mühendislik kararını ele aldığı harika bir teknoloji bloguna sahip. Bu vaka çalışmasında, düşük bir NPS (Net Tavsiye Skoru) puanı ile kursu sürdürme veya bırakma arasında bir ilişki olup olmadığını araştırmak için bir regresyon doğrusu çizdiler.
[Kaynak](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Önyargıyı azaltma

[Grammarly](https://grammarly.com), yazım ve dil bilgisi hatalarını denetleyen bir yazma asistanı olarak, ürünlerinde gelişmiş [doğal dil işleme sistemleri](../../6-NLP/README.md) kullanıyor. Makine öğreniminde cinsiyet önyargısıyla nasıl başa çıktıklarını ele alan ilginç bir vaka çalışmasını teknoloji bloglarında yayımladılar. Bu konuyu bizim [adalet ve tarafsızlık dersimize giriş](../../1-Introduction/3-fairness/README.md).
[Kaynak](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Perakende

Perakende sektörü, daha iyi bir müşteri yolculuğu oluşturmaktan envanteri en uygun şekilde stoklamaya kadar pek çok konuda makine öğreniminden kesinlikle yararlanabilir.

### Müşteri yolculuğunu kişiselleştirme

Ev eşyaları ve mobilya satan Wayfair'de müşterilerin zevklerine ve ihtiyaçlarına uygun ürünleri bulmalarına yardımcı olmak son derece önemlidir. Bu makalede şirketin mühendisleri, müşterilere "doğru sonuçları sunmak" için makine öğrenimi ve doğal dil işlemeyi nasıl kullandıklarını anlatıyor. Özellikle, Sorgu Niyeti Motorları; varlık çıkarımı, sınıflandırıcı eğitimi, nitelik ve görüş çıkarımı ve müşteri yorumlarında duygu etiketlemesi kullanacak şekilde geliştirilmiş. Bu, doğal dil işlemenin çevrimiçi perakendede nasıl kullanıldığına dair klasik bir örnektir.
[Kaynak](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Envanter yönetimi

Şu şirketler gibi yenilikçi ve çevik şirketler [StitchFix](https://stitchfix.com), tüketicilere kıyafet gönderen bir kutu abonelik hizmeti, öneriler ve envanter yönetimi için büyük ölçüde makine öğrenimine dayanıyor. Stil ekipleri, ürün ekipleriyle birlikte çalışıyor. Hatta şöyle diyorlar: "Veri bilimcilerimizden biri genetik bir algoritmayı denedi ve bugün henüz var olmayan başarılı bir kıyafet parçasının nasıl görüneceğini tahmin etmek için bunu giysilere uyguladı. Bu fikri ürün ekibine sunduk; artık bunu bir araç olarak kullanabiliyorlar."
[Kaynak](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Sağlık Hizmetleri

Sağlık sektörü; araştırma görevlerini optimize etmek, hastaların yeniden hastaneye yatması veya hastalıkların yayılmasının durdurulması gibi lojistik sorunları çözmek için makine öğreniminden yararlanabilir.

### Klinik deneyleri yönetme

Klinik deneylerdeki toksisite, ilaç üreticileri için önemli bir kaygıdır. Ne kadar toksisite kabul edilebilir? Bu çalışmada, çeşitli klinik deney yöntemlerinin incelenmesi klinik deney sonuçlarının olasılığını tahmin etmek için yeni bir yaklaşımın geliştirilmesini sağladı. Özellikle, bir [sınıflandırıcı](../../4-Classification/README.md) oluşturmak için rastgele orman yöntemini kullanabildiler; bu sınıflandırıcı ilaç gruplarını birbirinden ayırt edebiliyor.
[Kaynak](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Hastaların yeniden hastaneye yatışını yönetme

Hastane bakımı, özellikle hastaların yeniden yatırılması gerektiğinde, pahalıdır. Bu makalede, hastaların yeniden hastaneye yatma olasılığını [kümeleme](../../5-Clustering/README.md) algoritmalarıyla tahmin eden bir şirket ele alınıyor. Bu kümeler, analistlerin "ortak bir nedeni paylaşabilecek yeniden yatış gruplarını keşfetmesine" yardımcı oluyor.
[Kaynak](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Hastalık yönetimi

COVID-19 salgını sırasında araştırmacılar, vaka sayılarını tahmin etmek için SIR, doğrusal regresyon, lojistik fonksiyon ve ARIMA modellerini karşılaştırdı.
[Kaynak](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ekoloji ve Yeşil Teknoloji

Doğa ve ekoloji; hayvanlarla doğa arasındaki etkileşimin ön plana çıktığı pek çok hassas sistemden oluşur. Bu sistemleri doğru bir şekilde ölçmek ve orman yangını ya da hayvan popülasyonunda düşüş gibi bir durum yaşandığında uygun şekilde harekete geçmek önemlidir.

### Orman yönetimi

Daha önceki derslerde [Pekiştirmeli Öğrenmeyi](../../8-Reinforcement/README.md) öğrendiniz. Doğadaki örüntüleri tahmin etmeye çalışırken çok yararlı olabilir. Özellikle orman yangınları ve istilacı türlerin yayılması gibi ekolojik sorunları izlemek için kullanılabilir. Kanada'daki bir grup araştırmacı, uydu görüntülerinden orman yangını dinamik modelleri oluşturmak için Pekiştirmeli Öğrenmeyi kullandı. Yenilikçi bir "mekânsal yayılma süreci (SSP)" kullanarak orman yangınını "arazideki herhangi bir hücredeki etmen" olarak modellediler. "Yangının herhangi bir anda bulunduğu konumdan gerçekleştirebileceği eylemler arasında kuzeye, güneye, doğuya veya batıya yayılmak ya da yayılmamak vardır."

Bu yaklaşım, alışılagelmiş pekiştirmeli öğrenme düzenini tersine çevirir; çünkü karşılık gelen Markov Karar Sürecinin dinamikleri (MDP) anlık yangın yayılımını belirleyen bilinen bir fonksiyondur." Bu grubun kullandığı klasik algoritmalar hakkında daha fazlasını aşağıdaki bağlantıdan okuyun.
[Kaynak](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Hayvanların hareketlerini algılama

Derin öğrenme, hayvan hareketlerini görsel olarak izleme alanında devrim yaratsa da (kendi [kutup ayısı takip sisteminizi](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) buradan)oluşturabilirsiniz; bu görevde klasik makine öğreniminin de hâlâ bir yeri var.

Çiftlik hayvanlarının hareketlerini izleyen sensörler ve IoT bu tür görsel işlemlerden yararlanır; ancak verileri ön işlemek için daha temel makine öğrenimi teknikleri de kullanışlıdır. Örneğin bu makalede, koyunların duruşları çeşitli sınıflandırıcı algoritmaları kullanılarak izlendi ve analiz edildi. 335. sayfadaki ROC eğrisini tanıyabilirsiniz.
[Kaynak](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Enerji Yönetimi
  
Derslerimizde [zaman serisi tahmini](../../7-TimeSeries/README.md)konusunu işlerken, arz ve talebi anlayarak bir kasaba için gelir elde etmek üzere akıllı park sayaçları kavramını kullandık. Bu makalede, akıllı sayaçlardan elde edilen veriler temel alınarak İrlanda'nın gelecekteki enerji kullanımını tahmin etmeye kümeleme, regresyon ve zaman serisi tahmininin birlikte nasıl yardımcı olduğu ayrıntılı olarak ele alınıyor.
[Kaynak](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Sigorta

Sigorta sektörü, uygulanabilir finansal ve aktüeryal modeller oluşturmak ve optimize etmek için makine öğrenimi kullanan bir başka sektördür. 

### Volatilite yönetimi

Bir hayat sigortası sağlayıcısı olan MetLife, finansal modellerindeki volatiliteyi nasıl analiz edip azalttığını açıkça paylaşıyor. Bu makalede ikili ve sıralı sınıflandırma görselleştirmelerini fark edeceksiniz. Tahmin görselleştirmelerini de göreceksiniz.
[Kaynak](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (arşivlenmiş kopya)

## 🎨 Sanat, Kültür ve Edebiyat

Örneğin gazetecilik gibi sanat alanlarında pek çok ilginç sorun vardır. Sahte haberleri tespit etmek büyük bir sorundur; çünkü bunların insanların görüşlerini etkilediği, hatta demokrasileri yıkabildiği kanıtlanmıştır. Müzeler de eserler arasındaki bağlantıları bulmaktan kaynak planlamasına kadar pek çok konuda makine öğreniminden yararlanabilir.

### Sahte haber tespiti

Günümüz medyasında sahte haberleri tespit etmek bir kedi-fare oyununa dönüştü. Bu makalede araştırmacılar, incelediğimiz makine öğrenimi tekniklerinden birkaçını birleştiren bir sistemin denenmesini ve en iyi modelin kullanıma alınmasını öneriyor: "Bu sistem, verilerden özellikler çıkarmak için doğal dil işlemeye dayanır; ardından bu özellikler Naive Bayes, Destek Vektör Makinesi gibi makine öğrenimi sınıflandırıcılarını eğitmek için kullanılır (SVM), Rastgele Orman (RF), Stokastik Gradyan İnişi (SGD)ve Lojistik Regresyon(LR)."
[Kaynak](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Bu makale, farklı makine öğrenimi alanlarını birleştirmenin, sahte haberlerin yayılmasını ve gerçek zararlara yol açmasını önlemeye yardımcı olabilecek ilginç sonuçlar verebileceğini gösteriyor. Bu örnekte çıkış noktası, kalabalık şiddetini kışkırtan COVID tedavileri hakkındaki söylentilerin yayılmasıydı.

### Müzelerde makine öğrenimi

Müzeler, yapay zekâ devriminin eşiğinde. Teknoloji ilerledikçe koleksiyonları kataloglamak ve dijitalleştirmek, ayrıca eserler arasındaki bağlantıları bulmak kolaylaşıyor. Şu tür projeler [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) Vatikan Arşivleri gibi erişilemeyen koleksiyonların gizemlerini çözmeye yardımcı oluyor. Ancak müzelerin işleyişi de makine öğrenimi modellerinden yararlanıyor.

Örneğin Chicago Sanat Enstitüsü, izleyicilerin nelerle ilgilendiğini ve sergileri ne zaman ziyaret edeceklerini tahmin etmek için modeller oluşturdu. Amaç, kullanıcı müzeyi her ziyaret ettiğinde kişiselleştirilmiş ve en iyi hâle getirilmiş bir deneyim sunmak. "Chicago Sanat Enstitüsü kıdemli başkan yardımcısı Andrew Simnick'e göre model, 2017 mali yılında katılımı ve ziyaretçi sayısını yüzde 1'lik hata payıyla tahmin etti."
[Kaynak](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Pazarlama

### Müşteri segmentasyonu

En etkili pazarlama stratejileri, çeşitli gruplandırmalara dayanarak müşterileri farklı şekillerde hedefler. Kümeleme analizi, daha hedefli pazarlama için müşteri gruplarını belirlemeye yardımcı olabilir. Pazarlamada kümeleme analizi hakkındaki bu [genel bakıştan](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Görev

Bu müfredatta öğrendiğiniz tekniklerden bazılarından yararlanan başka bir sektör belirleyin ve bu sektörün makine öğrenimini nasıl kullandığını keşfedin.

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Gözden Geçirme ve Bireysel Çalışma

Wayfair'in veri bilimi ekibinin, şirketlerinde makine öğrenimini nasıl kullandıklarını anlattığı birkaç ilginç videosu var. Bir göz [atmaya değer](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Ödev

[Makine öğrenimi keşif görevi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->