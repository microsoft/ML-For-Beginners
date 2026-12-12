# Sonsöz: Gerçek dünyada makine öğrenmesi


![Gerçek dünyada makine öğrenmesinin sketchnote özeti](../../../../translated_images/tr/ml-realworld.26ee274671615577.webp)
> Sketchnote: [Tomomi Imura](https://www.twitter.com/girlie_mac)

Bu müfredatta, verileri eğitime hazırlamanın ve makine öğrenmesi modelleri oluşturmanın birçok yolunu öğrendiniz. Bir dizi klasik regresyon, kümeleme, sınıflandırma, doğal dil işleme ve zaman serisi modeli oluşturdunuz. Tebrikler! Şimdi, bütün bunların ne işe yaradığını merak ediyor olabilirsiniz... Bu modellerin gerçek dünyadaki uygulamaları neler?

Sektördeki ilginin büyük bölümü, genellikle derin öğrenmeden yararlanan yapay zekâya yönelmiş olsa da klasik makine öğrenmesi modellerinin hâlâ değerli uygulamaları var. Hatta bugün bu uygulamalardan bazılarını kullanıyor olabilirsiniz! Bu derste, sekiz farklı sektörün ve konu alanının; uygulamalarını daha yüksek performanslı, güvenilir, akıllı ve kullanıcılar için değerli hâle getirmek amacıyla bu tür modelleri nasıl kullandığını keşfedeceksiniz.

## [Ders öncesi sınav](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finans

Finans sektörü, makine öğrenmesi için pek çok fırsat sunar. Bu alandaki birçok problem, makine öğrenmesi kullanılarak modellenmeye ve çözülmeye uygundur.

### Kredi kartı dolandırıcılığını tespit etme

Kursun önceki bölümlerinde [k-means kümeleme](../../5-Clustering/2-K-Means/README.md) hakkında bilgi edinmiştik; peki kredi kartı dolandırıcılığıyla ilgili sorunları çözmek için bundan nasıl yararlanılabilir?

K-means kümeleme, kredi kartı dolandırıcılığını tespit etme tekniklerinden biri olan **aykırı değer tespiti**. sırasında kullanışlıdır. Aykırı değerler ya da bir veri kümesindeki gözlemlerden sapmalar, kredi kartının olağan biçimde kullanılıp kullanılmadığını veya olağandışı bir durum olup olmadığını gösterebilir. Aşağıda bağlantısı verilen makalede gösterildiği gibi, kredi kartı verilerini bir k-means kümeleme algoritmasıyla sıralayabilir ve her işlemi ne ölçüde aykırı göründüğüne göre bir kümeye atayabilirsiniz. Ardından, dolandırıcılık içeren ve meşru işlemler bakımından en riskli kümeleri değerlendirebilirsiniz.
[Kaynak](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf)

### Varlık yönetimi

Varlık yönetiminde bir kişi veya şirket, müşterileri adına yatırımları yönetir. Amaçları, uzun vadede varlığı koruyup artırmaktır; bu nedenle iyi performans gösteren yatırımları seçmek büyük önem taşır.

Belirli bir yatırımın performansını değerlendirme yollarından biri istatistiksel regresyondur. [Doğrusal regresyon](../../2-Regression/1-Tools/README.md) bir fonun belirli bir kıyas ölçütüne göre nasıl performans gösterdiğini anlamak için değerli bir araçtır. Ayrıca regresyon sonuçlarının istatistiksel olarak anlamlı olup olmadığını veya müşterinin yatırımlarını ne ölçüde etkileyeceğini de çıkarabiliriz. Ek risk faktörlerinin hesaba katılabildiği çoklu regresyonu kullanarak analizini daha da genişletebilirsin. Bunun belirli bir fon için nasıl işlediğine dair bir örnek için regresyon kullanarak fon performansını değerlendirme konulu aşağıdaki makaleye göz at.
[Kaynak](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Eğitim

Eğitim sektörü de makine öğrenmesinin uygulanabileceği çok ilginç bir alandır. Sınavlarda veya kompozisyonlarda kopya çekildiğini tespit etmek ya da düzeltme sürecindeki kasıtlı veya kasıtsız yanlılıkları yönetmek gibi ele alınması gereken ilginç sorunlar vardır.

### Öğrenci davranışlarını tahmin etme

[Coursera](https://coursera.com), çevrimiçi açık kurslar sunan bir platform olarak, pek çok mühendislik kararını ele aldıkları harika bir teknoloji bloguna sahip. Bu vaka çalışmasında, düşük bir NPS (Net Tavsiye Skoru) puanı ile kursu sürdürme veya bırakma arasında bir korelasyon olup olmadığını araştırmak için bir regresyon doğrusu çizdiler.
[Kaynak](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Yanlılığı azaltma

[Grammarly](https://grammarly.com), yazım ve dilbilgisi hatalarını denetleyen bir yazma asistanıdır ve ürünlerinde gelişmiş [doğal dil işleme sistemleri](../../6-NLP/README.md) kullanır. Teknoloji bloglarında, makine öğrenmesinde cinsiyet yanlılığıyla nasıl başa çıktıklarına dair ilginç bir vaka çalışması yayımladılar. Bu konuyu [adalete giriş dersimizde](../../1-Introduction/3-fairness/README.md).
[Kaynak](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Perakende

Perakende sektörü, daha iyi bir müşteri yolculuğu oluşturmaktan envanteri en uygun şekilde stoklamaya kadar birçok konuda makine öğrenmesinden kesinlikle yararlanabilir.

### Müşteri yolculuğunu kişiselleştirme

Ev eşyaları ve mobilya satan Wayfair'de müşterilerin zevklerine ve ihtiyaçlarına uygun ürünleri bulmalarına yardımcı olmak büyük önem taşır. Şirketin mühendisleri bu makalede, müşterilere “doğru sonuçları sunmak” için makine öğrenmesi ve doğal dil işlemeyi nasıl kullandıklarını anlatıyor. Özellikle Sorgu Niyeti Motorları; varlık çıkarımı, sınıflandırıcı eğitimi, ürün ve görüş çıkarımı ile müşteri yorumlarına duygu etiketi eklemek için tasarlanmıştır. Bu, doğal dil işlemenin çevrimiçi perakendede nasıl kullanıldığına dair klasik bir örnektir.
[Kaynak](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Envanter yönetimi

Girişimci ve çevik şirketler, örneğin [StitchFix](https://stitchfix.com), tüketicilere kıyafet kutuları gönderen bir hizmet olarak, öneriler ve envanter yönetimi için büyük ölçüde makine öğrenmesine güvenir. Stil ekipleri aslında ürün ekipleriyle birlikte çalışıyor: “Veri bilimcilerimizden biri genetik algoritmayla denemeler yaptı ve bunu giyim ürünlerine uygulayarak bugün henüz üretilmemiş hangi kıyafetin başarılı olacağını tahmin etti. Bu fikri ürün ekibine sunduk ve artık bunu bir araç olarak kullanabiliyorlar.”
[Kaynak](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Sağlık

Sağlık sektörü, araştırma görevlerini ve hastaların yeniden hastaneye yatırılması ya da hastalıkların yayılmasının önlenmesi gibi lojistik sorunları optimize etmek için makine öğrenmesinden yararlanabilir.

### Klinik deneyleri yönetme

Klinik deneylerdeki toksisite, ilaç üreticileri için büyük bir endişe kaynağıdır. Ne kadar toksisite kabul edilebilir? Bu çalışmada, çeşitli klinik deney yöntemlerinin analizi, klinik deney sonuçlarının olasılığını tahmin etmek için yeni bir yaklaşımın geliştirilmesini sağladı. Özellikle, rastgele orman yöntemini kullanarak bir [sınıflandırıcı](../../4-Classification/README.md) oluşturmayı ve bu sınıflandırıcının ilaç gruplarını birbirinden ayırt etmesini başardılar.
[Kaynak](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Hastaların yeniden hastaneye yatırılmasını yönetme

Hastane hizmetleri, özellikle de hastaların yeniden yatırılması gerektiğinde, maliyetlidir. Bu makalede, hastaların yeniden hastaneye yatırılma olasılığını tahmin etmek için makine öğrenmesi kullanan bir şirket ele alınıyor. Şirket, [kümeleme](../../5-Clustering/README.md) algoritmalarından yararlanıyor. Bu kümeler, analistlerin “ortak bir nedeni olabilecek yeniden yatış gruplarını keşfetmesine” yardımcı oluyor.
[Kaynak](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Hastalık yönetimi

Yakın dönemde yaşanan pandemi, makine öğrenmesinin hastalıkların yayılmasını durdurmaya nasıl yardımcı olabileceğini açıkça gösterdi. Bu makalede ARIMA, lojistik eğriler, doğrusal regresyon ve SARIMA kullanıldığını göreceksiniz. “Bu çalışma, virüsün yayılma hızını hesaplamayı ve böylece ölüm, iyileşme ve doğrulanmış vaka sayılarını tahmin etmeyi amaçlıyor; böylece daha iyi hazırlanmamıza ve hayatta kalmamıza yardımcı olabilir.”
[Kaynak](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7979218/)

## 🌲 Ekoloji ve Yeşil Teknoloji

Doğa ve ekoloji; hayvanlarla doğanın etkileşiminin öne çıktığı pek çok hassas sistemden oluşur. Bu sistemleri doğru ölçebilmek ve orman yangını ya da hayvan popülasyonunda azalma gibi bir durum yaşanırsa uygun şekilde harekete geçebilmek önemlidir.

### Orman yönetimi

Önceki derslerde [Pekiştirmeli Öğrenme](../../8-Reinforcement/README.md) hakkında bilgi edindiniz. Doğadaki örüntüleri tahmin etmeye çalışırken çok yararlı olabilir. Özellikle orman yangınları ve istilacı türlerin yayılması gibi ekolojik sorunları takip etmek için kullanılabilir. Kanada'daki bir araştırmacı grubu, uydu görüntülerinden orman yangını dinamiklerini modellemek için Pekiştirmeli Öğrenme kullandı. Yenilikçi bir “mekânsal yayılma süreci (SSP)” yaklaşımıyla orman yangınını “arazideki herhangi bir hücrede bulunan bir ajan” olarak tasarladılar. “Yangının herhangi bir zamanda bulunduğu konumdan gerçekleştirebileceği eylemler arasında kuzeye, güneye, doğuya veya batıya yayılmak ya da hiç yayılmamak vardır.”

Bu yaklaşım, olağan pekiştirmeli öğrenme kurulumunu tersine çevirir; çünkü karşılık gelen Markov Karar Süreci'nin dinamikleri (MDP) anında gerçekleşen orman yangını yayılımı için bilinen bir işlevdir.” Bu grubun kullandığı klasik algoritmalar hakkında daha fazla bilgiye aşağıdaki bağlantıdan ulaşabilirsiniz.
[Kaynak](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Hayvanların hareketlerini algılama

Derin öğrenme, hayvan hareketlerini görsel olarak izleme alanında devrim yaratmış olsa da, (kendi [kutup ayısı takip sisteminizi](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) burada)oluşturabilirsiniz. Klasik makine öğrenmesinin de bu görevde hâlâ yeri var.

Çiftlik hayvanlarının hareketlerini izleyen sensörler ve Nesnelerin İnterneti bu tür görsel işlemeden yararlanır; ancak verileri ön işlemek için daha temel makine öğrenmesi teknikleri de kullanışlıdır. Örneğin, bu makalede koyunların duruşları çeşitli sınıflandırıcı algoritmaları kullanılarak izlendi ve analiz edildi. 335. sayfadaki ROC eğrisini tanıyabilirsiniz.
[Kaynak](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Enerji Yönetimi
  
Derslerimizde [zaman serisi tahmini](../../7-TimeSeries/README.md)konusunu işlerken, arz ve talebi anlayarak bir kasabaya gelir sağlamak için akıllı park sayaçları kavramından söz ettik. Bu makalede, akıllı sayaç verilerine dayanarak İrlanda'nın gelecekteki enerji kullanımını tahmin etmeye yardımcı olmak için kümeleme, regresyon ve zaman serisi tahmininin nasıl bir araya getirildiği ayrıntılı biçimde ele alınıyor.
[Kaynak](https://www-cdn.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Sigorta

Sigorta sektörü de uygulanabilir finansal ve aktüeryal modeller oluşturmak ve optimize etmek için makine öğrenmesinden yararlanır. 

### Oynaklık yönetimi

Bir hayat sigortası sağlayıcısı olan MetLife, finansal modellerindeki oynaklığı analiz etme ve azaltma yöntemlerini açıkça paylaşıyor. Bu makalede ikili ve sıralı sınıflandırma görselleştirmelerini fark edeceksiniz. Ayrıca tahmin görselleştirmelerini de keşfedeceksiniz.
[Kaynak](https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf)

## 🎨 Sanat, Kültür ve Edebiyat

Örneğin gazetecilik gibi sanat alanlarında çözülmesi gereken pek çok ilginç sorun var. Sahte haberleri tespit etmek büyük bir sorun; çünkü bunların insanların görüşlerini etkilediği ve hatta demokrasileri devirdiği kanıtlandı. Müzeler de eserler arasındaki bağlantıları bulmaktan kaynak planlamasına kadar pek çok konuda makine öğrenmesinden yararlanabilir.

### Sahte haber tespiti

Günümüz medyasında sahte haberleri tespit etmek, kedi-fare oyununa dönüştü. Bu makalede araştırmacılar, incelediğimiz makine öğrenmesi tekniklerinden birkaçını bir araya getiren bir sistemin denenebileceğini ve en iyi modelin kullanıma alınabileceğini öne sürüyor: “Bu sistem, verilerden özellikler çıkarmak için doğal dil işlemeye dayanır. Ardından bu özellikler; Naive Bayes, Destek Vektör Makinesi (SVM), Rastgele Orman (RF), Stokastik Gradyan İnişi (SGD)ve Lojistik Regresyon(LR)."
[Kaynak](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Bu makale, farklı makine öğrenmesi alanlarını birleştirmenin sahte haberlerin yayılmasını ve gerçek zararlara yol açmasını önlemeye yardımcı olabilecek ilginç sonuçlar üretebileceğini gösteriyor. Bu örnekte, COVID tedavileri hakkındaki söylentilerin yayılması kalabalık şiddetini tetiklemişti.

### Müzelerde makine öğrenmesi

Müzeler, kataloglama ve koleksiyonları dijitalleştirme ile eserler arasındaki bağlantıları bulma işlemlerinin teknoloji ilerledikçe kolaylaştığı bir yapay zekâ devriminin eşiğinde. Şu tür projeler: [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) Vatikan Arşivleri gibi erişilmesi güç koleksiyonların sırlarını açığa çıkarmaya yardımcı oluyor. Ancak müzelerin işleyişi de makine öğrenmesi modellerinden yararlanıyor.

Örneğin, Chicago Sanat Enstitüsü, ziyaretçilerin hangi sergilerle ne zaman ilgileneceğini tahmin etmek için modeller geliştirdi. Amaç, kullanıcı müzeyi her ziyaret ettiğinde kişiselleştirilmiş ve en uygun ziyaret deneyimleri sunmak. “2017 mali yılında model, ziyaretçi ve giriş sayılarını yüzde 1 hata payıyla tahmin etti,” diyor Chicago Sanat Enstitüsü kıdemli başkan yardımcısı Andrew Simnick.
[Kaynak](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Pazarlama

### Müşteri segmentasyonu

En etkili pazarlama stratejileri, çeşitli gruplandırmalara göre müşterileri farklı biçimlerde hedefler. Bu makalede, farklılaştırılmış pazarlamayı desteklemek için kümeleme algoritmalarının kullanımı ele alınıyor. Farklılaştırılmış pazarlama, şirketlerin marka bilinirliğini artırmasına, daha fazla müşteriye ulaşmasına ve daha çok para kazanmasına yardımcı olur.
[Kaynak](https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/)

## 🚀 Görev

Bu müfredatta öğrendiğiniz tekniklerden bazılarından yararlanan başka bir sektör belirleyin ve bu sektörün makine öğrenmesini nasıl kullandığını keşfedin.

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Gözden geçirme ve bireysel çalışma

Wayfair'in veri bilimi ekibinin şirketlerinde makine öğrenmesini nasıl kullandıklarına ilişkin birkaç ilginç videosu var. Bir göz [atmaya değer](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Ödev

[Makine öğrenmesi keşif görevi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->