# Son söz: Sorumlu Yapay Zekâ panosu bileşenlerini kullanarak makine öğrenmesinde model hata ayıklama
 

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/)
 
## Giriş

Makine öğrenimi günlük yaşamımızı etkiliyor. Yapay zekâ; sağlık, finans, eğitim ve istihdam gibi hem bireyler hem de toplum olarak bizi etkileyen en önemli sistemlerden bazılarında yerini alıyor. Örneğin sistemler ve modeller; sağlık teşhisleri koymak veya dolandırıcılığı tespit etmek gibi günlük karar verme süreçlerinde kullanılıyor. Bunun sonucunda, yapay zekâdaki ilerlemeler ve hızlanan benimsenme süreci, değişen toplumsal beklentilerle ve buna karşılık giderek artan düzenlemelerle karşılanıyor. Yapay zekâ sistemlerinin beklentileri karşılayamadığı alanları sürekli görüyoruz; bu sistemler yeni zorlukları açığa çıkarıyor ve hükümetler yapay zekâ çözümlerini düzenlemeye başlıyor. Bu nedenle, herkes için adil, güvenilir, kapsayıcı, şeffaf ve hesap verebilir sonuçlar sunmak üzere bu modellerin incelenmesi önemlidir.

Bu müfredatta, bir modelde sorumlu yapay zekâ sorunları olup olmadığını değerlendirmek için kullanılabilecek pratik araçlara bakacağız. Geleneksel makine öğrenimi hata ayıklama teknikleri genellikle toplu doğruluk veya ortalama hata kaybı gibi nicel hesaplamalara dayanır. Bu modelleri oluşturmak için kullandığınız verilerde ırk, cinsiyet, siyasi görüş veya din gibi belirli demografik grupların bulunmadığını ya da bu grupların orantısız biçimde temsil edildiğini düşünün. Peki ya modelin çıktısı bazı demografik grupları kayıracak biçimde yorumlanırsa? Bu durum, bu hassas özellik gruplarının gereğinden fazla veya az temsil edilmesine yol açarak modelde adalet, kapsayıcılık veya güvenilirlik sorunları yaratabilir. Bir diğer etken de makine öğrenimi modellerinin kara kutu olarak görülmesidir; bu da modelin tahminini neyin yönlendirdiğini anlamayı ve açıklamayı zorlaştırır. Veri bilimcileri ve yapay zekâ geliştiricileri, bir modelin adilliğini veya güvenilirliğini hata ayıklamak ve değerlendirmek için yeterli araçlara sahip olmadıklarında tüm bu zorluklarla karşılaşırlar.

Bu derste, modellerinizde hata ayıklamayı şu araçları kullanarak öğreneceksiniz:

-	**Hata Analizi**: veri dağılımınızın hangi bölümlerinde modelin hata oranlarının yüksek olduğunu belirlemek.
-	**Modele Genel Bakış**: modelinizin performans ölçümlerindeki farklılıkları ortaya çıkarmak için farklı veri kohortları arasında karşılaştırmalı analiz yapmak.
-	**Veri Analizi**: modelinizin bir veri demografisini diğerine kıyasla kayırmasına yol açabilecek, verilerinizin aşırı veya yetersiz temsil edildiği alanları incelemek.
-	**Özellik Önem Düzeyi**: modelinizin tahminlerini genel veya yerel düzeyde hangi özelliklerin yönlendirdiğini anlamak.

## Ön koşul

Ön koşul olarak lütfen şu inceleme yazısını okuyun: [Geliştiriciler için Sorumlu Yapay Zekâ araçları](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![Sorumlu Yapay Zekâ Araçları GIF'i](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Hata Analizi

Doğruluğu ölçmek için kullanılan geleneksel model performansı ölçümleri, çoğunlukla doğru ve yanlış tahminlere dayalı hesaplamalardır. Örneğin, hata kaybı 0.001 olan bir modelin %89 doğruluk sağladığını belirlemek iyi bir performans sayılabilir. Hatalar, temel veri kümenize genellikle eşit biçimde dağılmaz. Modeliniz %89 doğruluk puanı alabilir, ancak verilerinizin farklı bölgelerinde modelin %42 oranında başarısız olduğunu keşfedebilirsiniz. Belirli veri gruplarındaki bu başarısızlık örüntüleri adalet veya güvenilirlik sorunlarına yol açabilir. Modelin iyi performans gösterdiği veya gösteremediği alanları anlamak çok önemlidir. Modelinizde çok sayıda hatanın bulunduğu veri bölgelerinin önemli bir veri demografisini temsil ettiği ortaya çıkabilir.  

![Model hatalarını analiz etme ve hata ayıklama](../../../../translated_images/tr/ea-error-distribution.117452e1177c1dd8.webp)

RAI panosundaki Hata Analizi bileşeni, model başarısızlıklarının çeşitli kohortlara nasıl dağıldığını ağaç görselleştirmesiyle gösterir. Bu, veri kümenizde hata oranının yüksek olduğu özellikleri veya alanları belirlemekte yararlıdır. Model hatalarının çoğunun nereden kaynaklandığını görerek temel nedeni araştırmaya başlayabilirsiniz. Analiz yapmak için veri kohortları da oluşturabilirsiniz. Bu veri kohortları, model performansının bir kohortta iyi, diğerindeyse hatalı olmasının nedenini belirlemenize yardımcı olarak hata ayıklama sürecini destekler.   

![Hata Analizi](../../../../translated_images/tr/ea-error-cohort.6886209ea5d438c4.webp)

Ağaç haritasındaki görsel göstergeler, sorunlu alanların daha hızlı bulunmasına yardımcı olur. Örneğin, bir ağaç düğümünün kırmızı tonu ne kadar koyuysa hata oranı da o kadar yüksektir.  

Isı haritası, kullanıcıların tüm veri kümesi veya kohortlar genelinde model hatalarına katkıda bulunan etkenleri bulmak için bir ya da iki özelliği kullanarak hata oranını inceleyebilecekleri başka bir görselleştirme işlevidir.

![Hata Analizi Isı Haritası](../../../../translated_images/tr/ea-heatmap.8d27185e28cee383.webp)

Şu durumlarda hata analizini kullanın:

* Model başarısızlıklarının bir veri kümesine ve çeşitli girdi ve özellik boyutlarına nasıl dağıldığını derinlemesine anlamak.
* Hedefli azaltma adımlarınızı belirlemeye yardımcı olması için toplu performans ölçümlerini parçalara ayırarak hatalı kohortları otomatik olarak keşfetmek.

## Modele Genel Bakış

Bir makine öğrenimi modelinin performansını değerlendirmek, davranışının bütünsel olarak anlaşılmasını gerektirir. Bu, hata oranı, doğruluk, duyarlılık, kesinlik veya MAE gibi birden fazla ölçümü inceleyerek yapılabilir (Ortalama Mutlak Hata) performans ölçümleri arasındaki farklılıkları bulmak için. Bir performans ölçümü çok iyi görünebilir, ancak başka bir ölçümde hatalar ortaya çıkabilir. Ayrıca, tüm veri kümesi veya kohortlar genelindeki farklılıkları saptamak üzere ölçümleri karşılaştırmak, modelin nerede iyi performans gösterdiğini veya gösteremediğini aydınlatır. Bu, modelin hassas ve hassas olmayan özellikler arasındaki performansını görmek açısından özellikle önemlidir (ör. hastanın ırkı, cinsiyeti veya yaşı) modeldeki olası adaletsizlikleri ortaya çıkarmak için. Örneğin, hassas özelliklere sahip bir kohortta modelin daha fazla hata yaptığını keşfetmek, modeldeki olası adaletsizlikleri açığa çıkarabilir.

RAI panosunun Modele Genel Bakış bileşeni, yalnızca bir kohorttaki veri temsilinin performans ölçümlerini analiz etmeye yardımcı olmakla kalmaz, kullanıcılara model davranışını farklı kohortlar arasında karşılaştırma olanağı da sunar.

![Veri kümesi kohortları - RAI panosunda modele genel bakış](../../../../translated_images/tr/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Bileşenin özellik tabanlı analiz işlevi, kullanıcıların belirli bir özellik içindeki veri alt gruplarını daraltarak anormallikleri ayrıntılı düzeyde belirlemesine olanak tanır. Örneğin, pano kullanıcı tarafından seçilen bir özellik için otomatik olarak kohortlar oluşturacak yerleşik zekâya sahiptir (ör. *"time_in_hospital < 3"* veya *"time_in_hospital >= 7"*). Böylece kullanıcı, modelin hatalı sonuçlarını etkileyen önemli bir etken olup olmadığını görmek için daha büyük bir veri grubundan belirli bir özelliği ayırabilir.

![Özellik kohortları - RAI panosunda modele genel bakış](../../../../translated_images/tr/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Modele Genel Bakış bileşeni iki tür farklılık ölçümünü destekler:

**Model performansındaki farklılık**: Bu ölçüm kümeleri, farklılığın (farkını) veri alt gruplarındaki seçili performans ölçümünün değerleri arasında hesaplar. İşte birkaç örnek:

* Doğruluk oranındaki farklılık
* Hata oranındaki farklılık
* Kesinlikteki farklılık
* Duyarlılıktaki farklılık
* Ortalama mutlak hatadaki farklılık (MAE)

**Seçim oranındaki farklılık**: Bu ölçüm, seçim oranındaki farkı içerir (olumlu tahmin) alt gruplar arasında. Buna örnek olarak kredi onay oranlarındaki farklılık verilebilir. Seçim oranı, her sınıfta 1 olarak sınıflandırılan veri noktalarının oranı anlamına gelir (ikili sınıflandırmada) veya tahmin değerlerinin dağılımı (regresyonda).

## Veri Analizi

> “Veriye yeterince uzun süre işkence ederseniz, her şeyi itiraf eder.” - Ronald Coase

Bu ifade abartılı gelebilir, ancak verilerin herhangi bir sonucu destekleyecek biçimde manipüle edilebileceği doğrudur. Bu tür manipülasyonlar bazen kasıt olmadan da gerçekleşebilir. İnsanlar olarak hepimizin önyargıları vardır ve veriye ne zaman önyargı kattığımızı bilinçli olarak fark etmek çoğu zaman zordur. Yapay zekâda ve makine öğreniminde adaleti güvence altına almak karmaşık bir zorluk olmaya devam ediyor. 

Veriler, geleneksel model performansı ölçümlerinde büyük bir kör noktadır. Doğruluk puanlarınız yüksek olabilir, ancak bu durum veri kümenizde bulunabilecek temel veri yanlılığını her zaman yansıtmaz. Örneğin, bir şirketteki çalışanlardan oluşan veri kümesinde yönetici pozisyonlarının %27'sinde kadınlar, aynı düzeydeki pozisyonların %73'ünde ise erkekler varsa, bu verilerle eğitilmiş bir iş ilanı yapay zekâ modeli, üst düzey pozisyonlar için ağırlıklı olarak erkek bir kitleyi hedefleyebilir. Verilerdeki bu dengesizlik, modelin tahminini bir cinsiyeti kayıracak biçimde çarpıtmıştır. Bu durum, yapay zekâ modelinde cinsiyet yanlılığının bulunduğu bir adalet sorununu ortaya koyar.  

RAI panosundaki Veri Analizi bileşeni, veri kümesinde aşırı veya yetersiz temsilin bulunduğu alanları belirlemeye yardımcı olur. Kullanıcıların, veri dengesizliklerinden veya belirli bir veri grubunun temsil edilmemesinden kaynaklanan hata ve adalet sorunlarının temel nedenini teşhis etmesini sağlar. Kullanıcılar böylece veri kümelerini tahmin edilen ve gerçek sonuçlara, hata gruplarına ve belirli özelliklere göre görselleştirebilir. Bazen, yeterince temsil edilmeyen bir veri grubunu keşfetmek, modelin iyi öğrenmediğini ve bu nedenle çok sayıda hata yaptığını da ortaya çıkarabilir. Veri yanlılığı olan bir modele sahip olmak yalnızca bir adalet sorunu değildir; modelin kapsayıcı veya güvenilir olmadığını da gösterir.

![RAI panosundaki Veri Analizi bileşeni](../../../../translated_images/tr/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Şu durumlarda veri analizini kullanın:

* Verilerinizi farklı boyutlara ayırmak için farklı filtreler seçerek veri kümesi istatistiklerinizi incelemek (diğer adıyla kohortlar).
* Veri kümenizin farklı kohortlar ve özellik grupları arasındaki dağılımını anlamak.
* Adalet, hata analizi ve nedensellikle ilgili bulgularınızın (diğer pano bileşenlerinden elde edilen) veri kümenizin dağılımından kaynaklanıp kaynaklanmadığını belirlemek.
* Temsil sorunları, etiket gürültüsü, özellik gürültüsü, etiket yanlılığı ve benzeri etkenlerden kaynaklanan hataları azaltmak için hangi alanlarda daha fazla veri toplanacağına karar vermek.

## Model Yorumlanabilirliği

Makine öğrenimi modelleri genellikle kara kutudur. Bir modelin tahminini yönlendiren temel veri özelliklerini anlamak zor olabilir. Bir modelin belirli bir tahminde bulunma nedenine ilişkin şeffaflık sağlamak önemlidir. Örneğin, bir yapay zekâ sistemi diyabetli bir hastanın 30 günden kısa bir süre içinde hastaneye yeniden yatırılma riski bulunduğunu tahmin ediyorsa, tahminini destekleyen verileri sunabilmelidir. Destekleyici veri göstergeleri, klinisyenlerin veya hastanelerin bilinçli kararlar verebilmesine yardımcı olacak şeffaflığı sağlar. Ayrıca, modelin bir hasta için neden tahminde bulunduğunu açıklayabilmek, sağlık düzenlemeleri kapsamındaki hesap verebilirliği destekler. İnsanların yaşamını etkileyen biçimlerde makine öğrenimi modelleri kullandığınızda, model davranışını nelerin etkilediğini anlamak ve açıklamak çok önemlidir. Model açıklanabilirliği ve yorumlanabilirliği, şu gibi senaryolardaki soruları yanıtlamaya yardımcı olur:

* Model hata ayıklama: Modelim bu hatayı neden yaptı? Modelimi nasıl iyileştirebilirim?
* İnsan-yapay zekâ iş birliği: Modelin kararlarını nasıl anlayabilir ve bunlara güvenebilirim?
* Mevzuata uygunluk: Modelim yasal gereklilikleri karşılıyor mu?

RAI panosundaki Özellik Önem Düzeyi bileşeni, modelinizde hata ayıklamanıza ve modelin nasıl tahminlerde bulunduğunu kapsamlı biçimde anlamanıza yardımcı olur. Ayrıca makine öğrenimi uzmanlarının ve karar vericilerin, mevzuata uygunluk amacıyla model davranışını etkileyen özellikleri açıklayıp kanıtlarla göstermelerine yarayan faydalı bir araçtır. Ardından kullanıcılar, modelin tahminini hangi özelliklerin yönlendirdiğini doğrulamak için hem genel hem de yerel açıklamaları inceleyebilir. Genel açıklamalar, modelin genel tahminini etkileyen en önemli özellikleri listeler. Yerel açıklamalar, belirli bir durum için modelin tahminine hangi özelliklerin yol açtığını gösterir. Yerel açıklamaları değerlendirebilmek, modelin doğru veya yanlış bir tahminde bulunma nedenini daha iyi anlamak ve yorumlamak üzere belirli bir durumun hata ayıklamasını veya denetimini yaparken de faydalıdır. 

![RAI panosundaki Özellik Önem Düzeyi bileşeni](../../../../translated_images/tr/9-feature-importance.cd3193b4bba3fd4b.webp)

* Genel açıklamalar: Örneğin, diyabet nedeniyle hastaneye yeniden yatış modelinin genel davranışını hangi özellikler etkiler?
* Yerel açıklamalar: Örneğin, 60 yaşın üzerinde ve daha önce hastaneye yatmış diyabetli bir hastanın 30 gün içinde hastaneye yeniden yatırılacağı veya yatırılmayacağı neden tahmin edildi?

Bir modelin farklı kohortlardaki performansını inceleyen hata ayıklama sürecinde Özellik Önem Düzeyi, bir özelliğin kohortlar üzerindeki etki düzeyini gösterir. Modelin hatalı tahminlerini yönlendirmede özelliğin etkisini karşılaştırırken anormallikleri ortaya çıkarmaya yardımcı olur. Özellik Önem Düzeyi bileşeni, bir özelliğin hangi değerlerinin model sonucunu olumlu veya olumsuz etkilediğini gösterebilir. Örneğin, model hatalı bir tahminde bulunduysa bileşen, tahmini hangi özelliklerin veya özellik değerlerinin yönlendirdiğini ayrıntılı olarak inceleyip belirlemenizi sağlar. Bu ayrıntı düzeyi yalnızca hata ayıklamaya yardımcı olmakla kalmaz, denetim durumlarında şeffaflık ve hesap verebilirlik de sağlar. Son olarak bileşen, adalet sorunlarını belirlemenize yardımcı olabilir. Örneğin, etnik köken veya cinsiyet gibi hassas bir özellik modelin tahminini yönlendirmede çok etkiliyse, bu durum modelde ırk veya cinsiyet yanlılığının işareti olabilir.

![Özellik önem düzeyi](../../../../translated_images/tr/9-features-influence.3ead3d3f68a84029.webp)

Şu durumlarda yorumlanabilirliği kullanın:

* Tahminler için en önemli özellikleri anlayarak yapay zekâ sisteminizin tahminlerinin ne kadar güvenilir olduğunu belirlemek.
* Önce modelinizi anlayıp ardından modelin sağlıklı özellikleri mi yoksa yalnızca sahte korelasyonları mı kullandığını belirleyerek modelinizde hata ayıklamak.
* Modelin tahminlerini hassas özelliklere mi yoksa bunlarla yüksek korelasyon gösteren özelliklere mi dayandırdığını anlayarak olası adaletsizlik kaynaklarını ortaya çıkarmak.
* Sonuçlarını göstermek üzere yerel açıklamalar oluşturarak kullanıcıların modelinizin kararlarına güvenmesini sağlamak.
* Modelleri doğrulamak ve model kararlarının insanlar üzerindeki etkisini izlemek için bir yapay zekâ sisteminin mevzuat denetimini tamamlamak.

## Sonuç

Tüm RAI panosu bileşenleri, topluma daha az zarar veren ve daha güvenilir makine öğrenimi modelleri oluşturmanıza yardımcı olan pratik araçlardır. Bu araçlar, insan haklarına yönelik tehditlerin; belirli grupların yaşam fırsatlarından ayrımcılık yoluyla dışlanmasının ve fiziksel ya da psikolojik zarar riskinin önlenmesini iyileştirir. Ayrıca, sonuçlarını göstermek üzere yerel açıklamalar oluşturarak modelinizin kararlarına güven duyulmasına yardımcı olur. Olası zararların bazıları şu şekilde sınıflandırılabilir:

- **Tahsis**, örneğin bir cinsiyet veya etnik kökenin diğerine tercih edilmesi.
- **Hizmet kalitesi**. Verileri tek bir belirli senaryo için eğitir, ancak gerçekliğin çok daha karmaşık olduğunu göz önünde bulundurmazsanız, hizmetin performansı kötü olur.
- **Kalıp yargı**. Belirli bir grubu önceden belirlenmiş özelliklerle ilişkilendirmek.
- **Aşağılama**. Bir şeyi veya birini haksız yere eleştirmek ve etiketlemek.
- **Aşırı veya yetersiz temsil**. Buradaki fikir, belirli bir grubun belirli bir meslekte görülmemesi ve bunu desteklemeyi sürdüren herhangi bir hizmet veya işlevin zarara katkıda bulunmasıdır.

### Azure RAI panosu
 
[Azure RAI panosu](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) önde gelen akademik kurumlar ve Microsoft'un da aralarında bulunduğu kuruluşlar tarafından geliştirilen açık kaynaklı araçlar üzerine kuruludur ve veri bilimcilerinin ve yapay zekâ geliştiricilerinin model davranışını daha iyi anlamalarına, yapay zekâ modellerindeki istenmeyen sorunları keşfedip azaltmalarına yardımcı olur.

- Farklı bileşenleri nasıl kullanacağınızı öğrenmek için RAI panosu [belgelerine göz atın.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Hata ayıklama konusunda daha sorumlu yapay zekâ senaryoları için bazı RAI panosu [örnek not defterlerine](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) Azure Machine Learning'de göz atın. 
  
---
## 🚀 Meydan okuma 
 
İstatistiksel veya veriye dayalı yanlılıkların en başta ortaya çıkmasını önlemek için şunları yapmalıyız: 

- sistemler üzerinde çalışan kişiler arasında farklı geçmişlere ve bakış açılarına yer vermek 
- toplumumuzun çeşitliliğini yansıtan veri kümelerine yatırım yapmak 
- yanlılık oluştuğunda bunu tespit edip düzeltmek için daha iyi yöntemler geliştirmek 

Model oluşturma ve kullanımı sırasında adaletsizliğin açıkça görüldüğü gerçek yaşam senaryolarını düşünün. Başka neleri göz önünde bulundurmalıyız? 

## [Ders sonu sınavı](https://ff-quizzes.netlify.app/en/ml/)
## Gözden geçirme ve bireysel çalışma 
 
Bu derste, makine öğrenimine sorumlu yapay zekâyı dahil etmek için kullanılan bazı pratik araçları öğrendiniz.  

Konuları daha derinlemesine incelemek için bu atölyeyi izleyin: 

- Besmira Nushi ve Mehrnoosh Sameki tarafından hazırlanan Sorumlu Yapay Zekâ Panosu: RAI'yi uygulamada hayata geçirmek için tek durak noktası

[![Sorumlu Yapay Zekâ Panosu: RAI'yi uygulamada hayata geçirmek için tek durak noktası](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Videoyu izlemek için yukarıdaki görsele tıklayın: Besmira Nushi ve Mehrnoosh Sameki tarafından hazırlanan Sorumlu Yapay Zekâ Panosu: RAI'yi uygulamada hayata geçirmek için tek durak noktası
 
Sorumlu yapay zekâ ve daha güvenilir modeller oluşturma hakkında daha fazla bilgi edinmek için aşağıdaki kaynaklara başvurun: 

- ML modellerinde hata ayıklamaya yönelik Microsoft RAI panosu araçları: [Sorumlu Yapay Zekâ araçları kaynakları](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Sorumlu Yapay Zekâ araç setini keşfedin: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Microsoft'un RAI kaynak merkezi: [Sorumlu Yapay Zekâ Kaynakları – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsoft'un FATE araştırma grubu: [FATE: Yapay Zekâda Adalet, Hesap Verebilirlik, Şeffaflık ve Etik - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Ödev

[RAI panosunu keşfedin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->