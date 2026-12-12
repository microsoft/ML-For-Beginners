# Sonsöz: Sorumlu Yapay Z zekâ panosu bileşenlerini kullanarak makine öğrenmesinde model hata ayıklama
 

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/)
 
## Giriş

Makine öğrenimi günlük yaşamımızı etkiler. Yapay zekâ; sağlık, finans, eğitim ve istihdam gibi bireyler olarak bizi ve toplumumuzu etkileyen en önemli sistemlerden bazılarında kendine yer buluyor. Örneğin sistemler ve modeller, sağlık hizmetlerinde tanı koyma veya dolandırıcılığı tespit etme gibi günlük karar alma görevlerinde kullanılıyor. Bunun sonucunda, yapay zekâdaki ilerlemeler ve hızlanan benimsenme, değişen toplumsal beklentilerle ve bunlara yanıt olarak artan düzenlemelerle karşılaşıyor. Yapay zekâ sistemlerinin beklentileri karşılayamadığı alanları sürekli görüyoruz; bu sistemler yeni zorlukları ortaya çıkarıyor ve hükümetler yapay zekâ çözümlerini düzenlemeye başlıyor. Bu nedenle, herkes için adil, güvenilir, kapsayıcı, şeffaf ve hesap verebilir sonuçlar sunmaları amacıyla bu modellerin analiz edilmesi önemlidir.

Bu müfredatta, bir modelde sorumlu yapay zekâ sorunları olup olmadığını değerlendirmek için kullanılabilecek pratik araçları inceleyeceğiz. Geleneksel makine öğrenimi hata ayıklama teknikleri; toplu doğruluk veya ortalama hata kaybı gibi nicel hesaplamalara dayanma eğilimindedir. Bu modelleri oluşturmak için kullandığınız verilerde ırk, cinsiyet, siyasi görüş veya din gibi bazı demografik grupların bulunmadığında ya da bu grupların orantısız biçimde temsil edildiğinde neler olabileceğini düşünün. Peki ya modelin çıktısı bazı demografik grupları kayıracak şekilde yorumlanırsa? Bu durum, bu hassas özellik gruplarının olduğundan fazla veya az temsil edilmesine yol açarak modelde adalet, kapsayıcılık ya da güvenilirlik sorunları oluşturabilir. Bir diğer etken de makine öğrenimi modellerinin kara kutu olarak değerlendirilmesidir; bu da bir modelin tahminini neyin yönlendirdiğini anlamayı ve açıklamayı zorlaştırır. Veri bilimcileri ve yapay zekâ geliştiricileri, bir modelin adilliğini veya güvenilirliğini hata ayıklamak ve değerlendirmek için yeterli araçlara sahip olmadıklarında tüm bu zorluklarla karşılaşırlar.

Bu derste, modellerinizde hata ayıklamak için şunları kullanmayı öğreneceksiniz:

-	**Hata Analizi**: Veri dağılımınızın hangi bölümünde modelin yüksek hata oranlarına sahip olduğunu belirleme.
-	**Modele Genel Bakış**: Model performans ölçümlerinizdeki farklılıkları keşfetmek için farklı veri grupları arasında karşılaştırmalı analiz yapma.
-	**Veri Analizi**: Modelinizin bir demografik grubu diğerine kıyasla kayırmasına yol açabilecek aşırı veya yetersiz veri temsilinin nerelerde olabileceğini araştırma.
-	**Özellik Önem Düzeyi**: Modelinizin tahminlerini genel veya yerel düzeyde hangi özelliklerin yönlendirdiğini anlama.

## Ön koşul

Ön koşul olarak lütfen şu incelemeyi tamamlayın: [Geliştiriciler için Sorumlu Yapay Zekâ araçları](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![Sorumlu Yapay Zekâ Araçları GIF'i](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Hata Analizi

Doğruluğu ölçmek için kullanılan geleneksel model performans ölçümleri çoğunlukla doğru ve yanlış tahminlere dayalı hesaplamalardır. Örneğin, bir modelin %89 doğruluğa ve 0,001 hata kaybına sahip olduğunu belirlemek iyi bir performans olarak değerlendirilebilir. Hatalar genellikle temel veri kümenize eşit biçimde dağılmaz. Modelinizin doğruluk puanı %89 olabilir, ancak verilerinizin farklı bölgelerinde modelin zamanın %42'sinde başarısız olduğunu keşfedebilirsiniz. Bu hata örüntülerinin belirli veri gruplarındaki sonuçları, adalet veya güvenilirlik sorunlarına yol açabilir. Modelin iyi veya kötü performans gösterdiği alanları anlamak çok önemlidir. Modelinizde çok sayıda yanlışlığın bulunduğu veri bölgeleri, önemli bir demografik grup olabilir.  

![Model hatalarını analiz etme ve hata ayıklama](../../../../translated_images/tr/ea-error-distribution.117452e1177c1dd8.webp)

RAI panosundaki Hata Analizi bileşeni, model başarısızlıklarının farklı gruplara nasıl dağıldığını ağaç görselleştirmesiyle gösterir. Bu, veri kümenizde hata oranının yüksek olduğu özellikleri veya alanları belirlemek için kullanışlıdır. Modeldeki yanlışlıkların çoğunun nereden kaynaklandığını görerek temel nedeni araştırmaya başlayabilirsiniz. Ayrıca üzerinde analiz yapmak için veri grupları oluşturabilirsiniz. Bu veri grupları, model performansının bir grupta neden iyi, diğerinde ise hatalı olduğunu belirlemek üzere hata ayıklama sürecine yardımcı olur.   

![Hata Analizi](../../../../translated_images/tr/ea-error-cohort.6886209ea5d438c4.webp)

Ağaç haritasındaki görsel göstergeler, sorunlu alanları daha hızlı bulmaya yardımcı olur. Örneğin, ağaç düğümünün kırmızı tonu ne kadar koyuysa hata oranı da o kadar yüksektir.  

Isı haritası, kullanıcıların tüm veri kümesi veya gruplar genelinde model hatalarına katkıda bulunan etkenleri bulmak için bir ya da iki özelliği kullanarak hata oranını incelemesine olanak tanıyan başka bir görselleştirme işlevidir.

![Hata Analizi Isı Haritası](../../../../translated_images/tr/ea-heatmap.8d27185e28cee383.webp)

Şu durumlarda hata analizini kullanın:

* Model başarısızlıklarının bir veri kümesinde ve çeşitli girdi ve özellik boyutlarında nasıl dağıldığını derinlemesine anlamak.
* Hedefli azaltma adımlarınıza bilgi sağlamak amacıyla hatalı grupları otomatik olarak keşfetmek için toplu performans ölçümlerini ayrıştırmak.

## Modele Genel Bakış

Bir makine öğrenimi modelinin performansını değerlendirmek, davranışını bütünsel olarak anlamayı gerektirir. Bu, hata oranı, doğruluk, duyarlılık, kesinlik veya MAE gibi birden fazla ölçümü inceleyerek başarılabilir (Ortalama Mutlak Hata) performans ölçümleri arasındaki farklılıkları bulmak için. Bir performans ölçümü harika görünebilir, ancak başka bir ölçümde yanlışlıklar ortaya çıkabilir. Ayrıca, tüm veri kümesi veya gruplar genelindeki farklılıkları görmek için ölçümleri karşılaştırmak, modelin nerede iyi veya kötü performans gösterdiğini aydınlatmaya yardımcı olur. Bu, modelin hassas ve hassas olmayan özelliklere sahip gruplardaki performansını görmek açısından özellikle önemlidir (ör. hastanın ırkı, cinsiyeti veya yaşı) ve modelde olası adaletsizlikleri ortaya çıkarmak için. Örneğin, hassas özelliklere sahip bir grupta modelin daha fazla hata yaptığını keşfetmek, modelde olası adaletsizlikleri ortaya çıkarabilir.

RAI panosunun Modele Genel Bakış bileşeni, yalnızca bir gruptaki veri temsilinin performans ölçümlerini analiz etmeye yardımcı olmakla kalmaz, aynı zamanda kullanıcılara modelin davranışını farklı gruplar arasında karşılaştırma olanağı da sunar.

![Veri kümesi grupları - RAI panosunda modele genel bakış](../../../../translated_images/tr/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Bileşenin özellik temelli analiz işlevi, kullanıcıların ayrıntılı düzeyde anormallikleri belirlemek için belirli bir özellik içindeki veri alt gruplarını daraltmasına olanak tanır. Örneğin pano, kullanıcının seçtiği bir özellik için otomatik olarak gruplar oluşturacak yerleşik zekâya sahiptir (örn., *"time_in_hospital < 3"* veya *"time_in_hospital >= 7"*). Bu, kullanıcının daha büyük bir veri grubundan belirli bir özelliği ayırarak modelin hatalı sonuçlarının temel etkeni olup olmadığını görmesini sağlar.

![Özellik grupları - RAI panosunda modele genel bakış](../../../../translated_images/tr/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Modele Genel Bakış bileşeni iki tür farklılık ölçümünü destekler:

**Model performansındaki farklılık**: Bu ölçüm kümeleri, seçilen performans ölçümünün değerleri arasındaki farklılığı hesaplar (farkı) veri alt grupları arasında. İşte birkaç örnek:

* Doğruluk oranındaki farklılık
* Hata oranındaki farklılık
* Kesinlikteki farklılık
* Duyarlılıktaki farklılık
* Ortalama mutlak hatadaki farklılık (MAE)

**Seçim oranındaki farklılık**: Bu ölçüm, seçim oranındaki farkı içerir (olumlu tahmin) alt gruplar arasında. Buna örnek olarak kredi onay oranlarındaki farklılık verilebilir. Seçim oranı, her sınıfta 1 olarak sınıflandırılan veri noktalarının oranı anlamına gelir (ikili sınıflandırmada) veya tahmin değerlerinin dağılımı (regresyonda).

## Veri Analizi

> “Veriye yeterince uzun süre işkence ederseniz, her şeyi itiraf eder.” - Ronald Coase

Bu ifade aşırı görünebilir, ancak verilerin herhangi bir sonucu destekleyecek şekilde manipüle edilebileceği doğrudur. Bu tür manipülasyonlar bazen istemeden gerçekleşebilir. İnsanlar olarak hepimizin önyargıları vardır ve veriye ne zaman önyargı kattığımızı bilinçli olarak fark etmek çoğu zaman zordur. Yapay zekâda ve makine öğreniminde adaleti garanti etmek karmaşık bir sorun olmaya devam ediyor. 

Veriler, geleneksel model performans ölçümlerinin büyük bir kör noktasıdır. Doğruluk puanlarınız yüksek olabilir, ancak bu durum veri kümenizde bulunabilecek temel veri önyargısını her zaman yansıtmaz. Örneğin, bir şirketteki çalışanların %27'sinin üst düzey pozisyonlardaki kadınlardan ve aynı düzeydeki %73'ünün erkeklerden oluştuğu bir veri kümesiyle eğitilen iş ilanı yapay zekâ modeli, üst düzey pozisyonlar için çoğunlukla erkekleri hedefleyebilir. Verideki bu dengesizlik, modelin tahminini bir cinsiyeti kayıracak şekilde çarpıtmıştır. Bu da yapay zekâ modelinde cinsiyet önyargısı bulunduğunu ve adalet sorunu olduğunu gösterir.  

RAI panosundaki Veri Analizi bileşeni, veri kümesinde aşırı ve yetersiz temsil bulunan alanları belirlemeye yardımcı olur. Veri dengesizliklerinden veya belirli bir veri grubunun yeterince temsil edilmemesinden kaynaklanan hata ve adalet sorunlarının temel nedenini teşhis etmeye yardımcı olur. Kullanıcılar böylece veri kümelerini tahmin edilen ve gerçek sonuçlara, hata gruplarına ve belirli özelliklere göre görselleştirebilir. Bazen yetersiz temsil edilen bir veri grubunu keşfetmek, modelin iyi öğrenemediğini ve bu nedenle çok sayıda yanlışlık yaptığını da ortaya çıkarabilir. Veri önyargısı içeren bir modele sahip olmak yalnızca adalet sorunu değildir; aynı zamanda modelin kapsayıcı veya güvenilir olmadığını da gösterir.

![RAI Panosu Veri Analizi bileşeni](../../../../translated_images/tr/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Şu durumlarda veri analizini kullanın:

* Verilerinizi farklı boyutlara ayırmak için farklı filtreler seçerek veri kümesi istatistiklerinizi incelemek (diğer adıyla gruplar).
* Veri kümenizin farklı gruplar ve özellik grupları arasındaki dağılımını anlamak.
* Adalet, hata analizi ve nedensellikle ilgili bulgularınızın (panonun diğer bileşenlerinden elde edilen) veri kümenizin dağılımından kaynaklanıp kaynaklanmadığını belirlemek.
* Temsil sorunları, etiket gürültüsü, özellik gürültüsü, etiket önyargısı ve benzeri etkenlerden kaynaklanan hataları azaltmak için hangi alanlarda daha fazla veri toplayacağınıza karar vermek.

## Model Yorumlanabilirliği

Makine öğrenimi modelleri genellikle kara kutu olma eğilimindedir. Bir modelin tahminini hangi temel veri özelliklerinin yönlendirdiğini anlamak zor olabilir. Bir modelin neden belirli bir tahminde bulunduğu konusunda şeffaflık sağlamak önemlidir. Örneğin, bir yapay zekâ sistemi diyabetli bir hastanın 30 günden kısa süre içinde hastaneye yeniden yatırılma riski olduğunu tahmin ediyorsa, tahminini destekleyen verileri sunabilmelidir. Destekleyici veri göstergeleri, klinisyenlerin veya hastanelerin bilinçli kararlar alabilmesine yardımcı olacak şeffaflığı sağlar. Ayrıca, bir modelin belirli bir hasta için neden tahminde bulunduğunu açıklayabilmek sağlık düzenlemeleri kapsamında hesap verebilirliği mümkün kılar. Makine öğrenimi modellerini insanların yaşamlarını etkileyen biçimlerde kullanırken, modelin davranışını neyin etkilediğini anlamak ve açıklamak çok önemlidir. Modelin açıklanabilirliği ve yorumlanabilirliği şu tür senaryolardaki soruları yanıtlamaya yardımcı olur:

* Modelde hata ayıklama: Modelim neden bu hatayı yaptı? Modelimi nasıl iyileştirebilirim?
* İnsan-yapay zekâ iş birliği: Modelin kararlarını nasıl anlayabilir ve güvenebilirim?
* Mevzuata uyum: Modelim yasal gereklilikleri karşılıyor mu?

RAI panosunun Özellik Önem Düzeyi bileşeni, modelinizde hata ayıklamanıza ve modelin nasıl tahminlerde bulunduğunu kapsamlı biçimde anlamanıza yardımcı olur. Ayrıca makine öğrenimi uzmanları ve karar alıcılar için, mevzuata uyum amacıyla model davranışını etkileyen özellikleri açıklamak ve bunlara ilişkin kanıt sunmak üzere kullanışlı bir araçtır. Ardından kullanıcılar, hangi özelliklerin model tahminini yönlendirdiğini doğrulamak için hem genel hem de yerel açıklamaları inceleyebilir. Genel açıklamalar, modelin genel tahminini etkileyen en önemli özellikleri listeler. Yerel açıklamalar ise belirli bir örnekte modelin tahminine yol açan özellikleri gösterir. Yerel açıklamaları değerlendirebilmek, modelin doğru veya yanlış tahminde bulunma nedenlerini daha iyi anlamak ve yorumlamak amacıyla belirli bir örnekte hata ayıklamak veya denetim yapmak için de yararlıdır. 

![RAI panosunun Özellik Önem Düzeyi bileşeni](../../../../translated_images/tr/9-feature-importance.cd3193b4bba3fd4b.webp)

* Genel açıklamalar: Örneğin, diyabetli hastaların hastaneye yeniden yatırılmasını tahmin eden bir modelin genel davranışını hangi özellikler etkiler?
* Yerel açıklamalar: Örneğin, 60 yaşından büyük, geçmişte hastaneye yatışları bulunan diyabetli bir hastanın 30 gün içinde hastaneye yeniden yatırılacağı veya yatırılmayacağı neden tahmin edildi?

Farklı gruplardaki model performansını inceleme sürecinde Özellik Önem Düzeyi, bir özelliğin gruplar üzerindeki etki düzeyini gösterir. Modelin hatalı tahminlerini yönlendirmede özelliğin ne ölçüde etkili olduğunu karşılaştırırken anormallikleri ortaya çıkarmaya yardımcı olur. Özellik Önem Düzeyi bileşeni, bir özelliğin hangi değerlerinin model sonucunu olumlu veya olumsuz etkilediğini gösterebilir. Örneğin model yanlış bir tahminde bulunduysa bileşen, tahmine yol açan özellikleri veya özellik değerlerini ayrıntılı inceleyip belirlemenizi sağlar. Bu ayrıntı düzeyi yalnızca hata ayıklamaya yardımcı olmakla kalmaz, denetim durumlarında şeffaflık ve hesap verebilirlik de sağlar. Son olarak bileşen, adalet sorunlarını belirlemenize yardımcı olabilir. Örneğin etnik köken veya cinsiyet gibi hassas bir özellik modelin tahminini belirgin biçimde etkiliyorsa bu, modelde ırk veya cinsiyet önyargısı bulunduğunun işareti olabilir.

![Özellik önem düzeyi](../../../../translated_images/tr/9-features-influence.3ead3d3f68a84029.webp)

Şu durumlarda yorumlanabilirliği kullanın:

* Tahminler için en önemli özelliklerin neler olduğunu anlayarak yapay zekâ sisteminizin tahminlerinin ne kadar güvenilir olduğunu belirlemek.
* Önce modelinizi anlayıp sağlıklı özellikleri mi yoksa yalnızca sahte korelasyonları mı kullandığını belirleyerek modelinizdeki hata ayıklama sürecine yaklaşmak.
* Modelin tahminlerini hassas özelliklere veya bunlarla yüksek korelasyona sahip özelliklere dayandırıp dayandırmadığını anlayarak olası adaletsizlik kaynaklarını ortaya çıkarmak.
* Sonuçları açıklamak için yerel açıklamalar oluşturarak kullanıcıların modelinizin kararlarına güvenmesini sağlamak.
* Modelleri doğrulamak ve model kararlarının insanlar üzerindeki etkisini izlemek için bir yapay zekâ sisteminin mevzuata uygunluk denetimini tamamlamak.

## Sonuç

Tüm RAI panosu bileşenleri, topluma daha az zarar veren ve daha güvenilir makine öğrenimi modelleri oluşturmanıza yardımcı olacak pratik araçlardır. İnsan haklarına yönelik tehditlerin; belirli grupların yaşam fırsatlarından ayrımcılıkla yararlandırılmamasının veya dışlanmasının; fiziksel ya da psikolojik zarar riskinin önlenmesini iyileştirir. Ayrıca sonuçları açıklamak üzere yerel açıklamalar oluşturarak modelinizin kararlarına güven duyulmasına yardımcı olur. Olası zararların bazıları şu şekilde sınıflandırılabilir:

- **Kaynak tahsisi**, örneğin, bir cinsiyetin veya etnik kökenin diğerine tercih edilmesi.
- **Hizmet kalitesi**. Verileri belirli bir senaryoya göre eğitirseniz ancak gerçeklik çok daha karmaşıksa, bu durum kötü performans gösteren bir hizmete yol açar.
- **Kalıp yargı**. Belirli bir grubu önceden atanmış özelliklerle ilişkilendirmek.
- **Aşağılama**. Bir şeyi veya birini haksız yere eleştirmek ve etiketlemek.
- **Aşırı veya yetersiz temsil**. Buradaki fikir, belirli bir grubun belirli bir meslekte görülmemesi ve bunu sürdürmeye devam eden herhangi bir hizmetin veya işlevin zarara katkıda bulunmasıdır.

### Azure RAI panosu
 
[Azure RAI panosu](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) Microsoft'un da aralarında bulunduğu önde gelen akademik kurumlar ve kuruluşlar tarafından geliştirilen açık kaynaklı araçlar üzerine kurulu olan bu pano, veri bilimcilerin ve yapay zekâ geliştiricilerinin model davranışını daha iyi anlamalarına, yapay zekâ modellerindeki istenmeyen sorunları keşfetmelerine ve azaltmalarına yardımcı olur.

- RAI panosunun farklı bileşenlerini nasıl kullanacağınızı öğrenmek için [belgelerine](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Azure Machine Learning'de daha sorumlu yapay zekâ senaryolarında hata ayıklamak için bazı RAI panosu [örnek not defterlerine](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) göz atın. 
  
---
## 🚀 Meydan okuma 
 
İstatistiksel veya veri kaynaklı yanlılıkların en başta ortaya çıkmasını önlemek için şunları yapmalıyız: 

- sistemler üzerinde çalışan kişiler arasında farklı geçmişlere ve bakış açılarına yer vermek 
- toplumumuzun çeşitliliğini yansıtan veri kümelerine yatırım yapmak 
- yanlılığı ortaya çıktığında tespit edip düzeltmek için daha iyi yöntemler geliştirmek 

Model oluşturma ve kullanımında adaletsizliğin açıkça görüldüğü gerçek yaşam senaryolarını düşünün. Başka neleri göz önünde bulundurmalıyız? 

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/)
## Gözden geçirme ve bireysel çalışma 
 
Bu derste, makine öğrenimine sorumlu yapay zekâyı dahil etmeye yönelik bazı pratik araçları öğrendiniz.  

Konuları daha derinlemesine incelemek için bu atölyeyi izleyin: 

- Besmira Nushi ve Mehrnoosh Sameki tarafından hazırlanan Sorumlu Yapay Zekâ Panosu: RAI'yi uygulamaya koymak için tek adres

[![Sorumlu Yapay Zekâ Panosu: RAI'yi uygulamaya koymak için tek adres](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Besmira Nushi ve Mehrnoosh Sameki tarafından hazırlanan Sorumlu Yapay Zekâ Panosu: RAI'yi uygulamaya koymak için tek adres videosunu izlemek üzere yukarıdaki görsele tıklayın
 
Sorumlu yapay zekâ ve daha güvenilir modeller oluşturma hakkında daha fazla bilgi edinmek için aşağıdaki kaynaklara başvurun: 

- Microsoft'un ML modellerinde hata ayıklamaya yönelik RAI pano araçları: [Sorumlu Yapay Zekâ araçları kaynakları](https://aka.ms/rai-dashboard)

- Sorumlu Yapay Zekâ araç setini keşfedin: [Github](https://github.com/microsoft/responsible-ai-toolbox)

- Microsoft'un RAI kaynak merkezi: [Sorumlu Yapay Zekâ Kaynakları – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsoft'un FATE araştırma grubu: [FATE: Yapay Zekâda Adalet, Hesap Verebilirlik, Şeffaflık ve Etik - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Ödev

[RAI panosunu keşfedin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->