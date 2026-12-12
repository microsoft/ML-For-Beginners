# Sorumlu yapay zekâ ile makine öğrenimi çözümleri oluşturma
 
![Makine öğreniminde sorumlu yapay zekânın sketchnote özeti](../../../../translated_images/tr/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote: [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Giriş

Bu müfredatta, makine öğreniminin günlük yaşamlarımızı nasıl etkilediğini ve etkileyebileceğini keşfetmeye başlayacaksınız. Sağlık hizmetlerinde teşhis, kredi onayları veya dolandırıcılığı tespit etme gibi günlük karar alma süreçlerinde sistemler ve modeller şimdiden rol oynuyor. Bu nedenle güvenilir sonuçlar sağlamak için bu modellerin iyi çalışması önemlidir. Her yazılım uygulaması gibi yapay zekâ sistemleri de beklentileri karşılayamayabilir veya istenmeyen sonuçlar doğurabilir. Bu yüzden bir yapay zekâ modelinin davranışını anlayabilmek ve açıklayabilmek çok önemlidir. 

Bu modelleri oluşturmak için kullandığınız verilerin ırk, cinsiyet, siyasi görüş veya din gibi belirli demografik grupları içermediğini ya da bu grupları orantısız biçimde temsil ettiğini düşünün. Modelin çıktısı bazı demografik grupları kayıracak şekilde yorumlanırsa ne olur? Bunun uygulama açısından sonucu nedir? Ayrıca, modelin olumsuz bir sonucu olup insanlara zarar vermesi durumunda ne olur? Yapay zekâ sisteminin davranışından kim sorumludur? Bu müfredatta inceleyeceğimiz sorulardan bazıları bunlardır. 

Bu derste: 

- Makine öğreniminde adaletin ve adaletsizlikle ilişkili zararların önemine dair farkındalığınızı artıracaksınız.
- Güvenilirlik ve emniyeti sağlamak için aykırı değerleri ve olağandışı senaryoları inceleme uygulamasını öğreneceksiniz
- Kapsayıcı sistemler tasarlayarak herkesi güçlendirme ihtiyacını anlayacaksınız
- Verilerin ve insanların gizliliğini ve güvenliğini korumanın ne kadar önemli olduğunu keşfedeceksiniz
- Yapay zekâ modellerinin davranışını açıklamak için şeffaf bir yaklaşım benimsemenin önemini göreceksiniz
- Yapay zekâ sistemlerine güven oluşturmak için hesap verebilirliğin ne kadar gerekli olduğunu göz önünde bulunduracaksınız

## Ön koşul

Ön koşul olarak lütfen "Sorumlu Yapay Zekâ İlkeleri" Öğrenme Yolunu tamamlayın ve aşağıdaki videoyu izleyin:

Bu [Öğrenme Yolunu](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Microsoft'un Sorumlu Yapay Zekâ Yaklaşımı](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Videoyu izlemek için yukarıdaki görsele tıklayın: Microsoft'un Sorumlu Yapay Zekâ Yaklaşımı

## Adalet

Yapay zekâ sistemleri herkese adil davranmalı ve benzer insan gruplarını farklı biçimlerde etkilemekten kaçınmalıdır. Örneğin, yapay zekâ sistemleri tıbbi tedavi, kredi başvuruları veya istihdamla ilgili önerilerde bulunurken benzer belirtilere, mali koşullara veya mesleki niteliklere sahip herkese aynı önerileri sunmalıdır. İnsanlar olarak her birimiz kararlarımızı ve eylemlerimizi etkileyen kalıtsal önyargılar taşırız. Bu önyargılar, yapay zekâ sistemlerini eğitmek için kullandığımız verilerde görülebilir. Bu tür bir yönlendirme bazen kasıtsız olarak gerçekleşebilir. Verilere ne zaman önyargı kattığımızı bilinçli olarak fark etmek çoğu zaman zordur. 

**“Adaletsizlik”** ırk, cinsiyet, yaş veya engellilik durumu gibi özelliklerle tanımlanan insan grupları üzerindeki olumsuz etkileri, yani “zararları” kapsar. Adaletle ilişkili başlıca zararlar şu şekilde sınıflandırılabilir: 

- **Kaynak tahsisi**, örneğin bir cinsiyetin veya etnik grubun diğerine tercih edilmesi.
- **Hizmet kalitesi**. Verileri yalnızca belirli bir senaryo için eğitirseniz, oysa gerçeklik çok daha karmaşıksa, hizmetin performansı düşer. Örneğin, koyu tenli insanları algılayamayan bir sıvı sabunluk. [Kaynak](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Aşağılama**. Bir şeyi veya birini haksız yere eleştirip etiketlemek. Örneğin, bir görüntü etiketleme teknolojisi koyu tenli insanların görüntülerini kötü bir şöhretle goril olarak yanlış etiketlemişti.
- **Aşırı veya yetersiz temsil**. Buradaki fikir, belirli bir grubun belli bir meslekte görülmemesidir; bunu teşvik etmeyi sürdüren her hizmet veya işlev zarara katkıda bulunur.
- **Kalıp yargı**. Belirli bir grubu önceden atanmış özelliklerle ilişkilendirmek. Örneğin, İngilizce ile Türkçe arasında çeviri yapan bir dil çeviri sistemi, cinsiyetle ilgili kalıp yargılar içeren sözcükler nedeniyle hatalı sonuçlar verebilir.

![Türkçeye çeviri](../../../../translated_images/tr/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> Türkçeye çeviri

![İngilizceye geri çeviri](../../../../translated_images/tr/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> İngilizceye geri çeviri

Yapay zekâ sistemlerini tasarlarken ve test ederken, yapay zekânın adil olmasını ve insanların da vermesi yasak olan önyargılı veya ayrımcı kararlar verecek şekilde programlanmamasını sağlamamız gerekir. Yapay zekâ ve makine öğreniminde adaleti güvence altına almak, karmaşık bir sosyoteknik zorluk olmaya devam ediyor. 

### Güvenilirlik ve emniyet

Güven oluşturmak için yapay zekâ sistemlerinin normal ve beklenmedik koşullarda güvenilir, emniyetli ve tutarlı olması gerekir. Yapay zekâ sistemlerinin, özellikle aykırı durumlarda, çeşitli koşullarda nasıl davranacağını bilmek önemlidir. Yapay zekâ çözümleri oluştururken, bu çözümlerin karşılaşacağı çok çeşitli koşullarla nasıl başa çıkılacağına büyük ölçüde odaklanılmalıdır. Örneğin, sürücüsüz bir araç insanların güvenliğini en öncelikli konu olarak ele almalıdır. Bu nedenle araca güç veren yapay zekânın gece, gök gürültülü fırtınalar veya tipi, yola fırlayan çocuklar, evcil hayvanlar, yol çalışmaları gibi aracın karşılaşabileceği tüm olası senaryoları hesaba katması gerekir. Bir yapay zekâ sisteminin çok çeşitli koşullarda ne kadar güvenilir ve emniyetli çalışabildiği, veri bilimcisinin veya yapay zekâ geliştiricisinin sistemin tasarımı ya da testi sırasında ne ölçüde öngörüde bulunduğunu yansıtır.  

> [🎥 Videoyu izlemek için buraya tıklayın: Yapay zekâda güvenilirlik ve emniyet](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Kapsayıcılık

Yapay zekâ sistemleri herkesi sürece dahil edecek ve güçlendirecek şekilde tasarlanmalıdır. Veri bilimcileri ve yapay zekâ geliştiricileri, yapay zekâ sistemlerini tasarlayıp uygularken, insanları istemeden dışlayabilecek olası engelleri belirler ve giderir. Örneğin, dünya genelinde 1 milyar engelli insan var. Yapay zekânın gelişmesiyle birlikte bu kişiler, günlük yaşamlarında çok çeşitli bilgi ve fırsatlara daha kolay erişebiliyor. Engelleri ortadan kaldırmak, yenilik yapma ve herkese fayda sağlayan, daha iyi deneyimler sunan yapay zekâ ürünleri geliştirme fırsatları yaratır. 

> [🎥 Videoyu izlemek için buraya tıklayın: Yapay zekâda kapsayıcılık](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Güvenlik ve gizlilik 

Yapay zekâ sistemleri güvenli olmalı ve insanların gizliliğine saygı göstermelidir. Gizliliklerini, bilgilerini veya yaşamlarını riske atan sistemlere insanlar daha az güvenir. Makine öğrenimi modellerini eğitirken en iyi sonuçları elde etmek için verilere güveniriz. Bunu yaparken verilerin kaynağı ve bütünlüğü dikkate alınmalıdır. Örneğin, veriler kullanıcı tarafından mı gönderildi, yoksa herkese açık mıydı? Ayrıca, verilerle çalışırken gizli bilgileri koruyabilen ve saldırılara dayanabilen yapay zekâ sistemleri geliştirmek çok önemlidir. Yapay zekâ yaygınlaştıkça gizliliği korumak ve önemli kişisel ve ticari bilgileri güvence altına almak daha kritik ve karmaşık hâle geliyor. Yapay zekâ sistemlerinin insanlar hakkında doğru ve bilinçli tahmin ve kararlar vermesi için verilere erişim şart olduğundan, gizlilik ve veri güvenliği konuları yapay zekâ için özellikle yakından incelenmelidir. 

> [🎥 Videoyu izlemek için buraya tıklayın: Yapay zekâda güvenlik](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Bir sektör olarak, GDPR gibi düzenlemelerin de büyük ölçüde katkısıyla gizlilik ve güvenlik alanında önemli ilerlemeler kaydettik (Genel Veri Koruma Yönetmeliği). 
- Ancak yapay zekâ sistemlerinde, sistemleri daha kişisel ve etkili kılmak için daha fazla kişisel veriye duyulan ihtiyaç ile gizlilik arasındaki gerilimi kabul etmeliyiz. 
- İnternete bağlı bilgisayarların ortaya çıkışıyla yaşandığı gibi, yapay zekâyla ilgili güvenlik sorunlarının sayısında da büyük bir artış görüyoruz. 
- Aynı zamanda, yapay zekânın güvenliği iyileştirmek için kullanıldığını da gördük. Örneğin, günümüzde modern antivirüs tarayıcılarının çoğu yapay zekâ sezgisel yöntemleriyle çalışıyor. 
- Veri bilimi süreçlerimizin en yeni gizlilik ve güvenlik uygulamalarıyla uyumlu olmasını sağlamalıyız. 


### Şeffaflık
Yapay zekâ sistemleri anlaşılabilir olmalıdır. Şeffaflığın önemli bir parçası, yapay zekâ sistemlerinin ve bileşenlerinin davranışını açıklamaktır. Yapay zekâ sistemlerinin daha iyi anlaşılması için paydaşların bu sistemlerin nasıl ve neden çalıştığını kavraması gerekir; böylece olası performans sorunlarını, güvenlik ve gizlilik kaygılarını, önyargıları, dışlayıcı uygulamaları veya istenmeyen sonuçları belirleyebilirler. Ayrıca yapay zekâ sistemlerini kullananların, bu sistemleri ne zaman, neden ve nasıl kullanmayı seçtikleri konusunda açık ve dürüst olmaları gerektiğine inanıyoruz. Kullandıkları sistemlerin sınırlamalarını da belirtmelidirler. Örneğin, bir banka tüketici kredisi kararlarını desteklemek için yapay zekâ sistemi kullanıyorsa, sonuçları incelemek ve sistemin önerilerini hangi verilerin etkilediğini anlamak önemlidir. Hükûmetler sektörler genelinde yapay zekâyı düzenlemeye başlıyor; bu nedenle veri bilimcileri ve kuruluşlar, özellikle istenmeyen bir sonuç ortaya çıktığında, yapay zekâ sisteminin mevzuat gerekliliklerini karşılayıp karşılamadığını açıklamalıdır. 

> [🎥 Videoyu izlemek için buraya tıklayın: Yapay zekâda şeffaflık](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Yapay zekâ sistemleri çok karmaşık olduğundan nasıl çalıştıklarını anlamak ve sonuçları yorumlamak zordur. 
- Bu anlayış eksikliği, bu sistemlerin yönetilme, işletilme ve belgelenme biçimini etkiler. 
- Daha da önemlisi, bu anlayış eksikliği sistemlerin ürettiği sonuçlar kullanılarak alınan kararları etkiler. 

### Hesap verebilirlik 
 
Yapay zekâ sistemlerini tasarlayan ve kullanıma sunan kişiler, sistemlerinin nasıl çalıştığından sorumlu olmalıdır. Hesap verebilirlik ihtiyacı, yüz tanıma gibi hassas kullanım alanlarında özellikle kritiktir. Son zamanlarda, özellikle kayıp çocukları bulmak gibi kullanım alanlarında teknolojinin potansiyelini gören kolluk kuvvetleri kuruluşlarının yüz tanıma teknolojisine yönelik talebi arttı. Ancak bu teknolojiler, örneğin belirli kişilerin sürekli gözetlenmesini sağlayarak, hükûmetlerin vatandaşlarının temel özgürlüklerini tehlikeye atmak için kullanabileceği bir araca dönüşebilir. Bu nedenle veri bilimcileri ve kuruluşlar, yapay zekâ sistemlerinin bireyleri veya toplumu nasıl etkilediğinden sorumlu olmalıdır.

[![Önde Gelen Yapay Zekâ Araştırmacısı, Yüz Tanıma Yoluyla Kitlesel Gözetim Konusunda Uyarıyor](../../../../translated_images/tr/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Videoyu izlemek için yukarıdaki görsele tıklayın: Yüz Tanıma Yoluyla Kitlesel Gözetim Uyarıları 

Nihayetinde, yapay zekâyı topluma kazandıran ilk nesil olarak neslimizin karşı karşıya olduğu en büyük sorulardan biri, bilgisayarların insanlara karşı hesap verebilir olmayı sürdürmesini ve bilgisayarları tasarlayan kişilerin diğer herkese karşı hesap verebilir olmasını nasıl sağlayacağımızdır.

## Etki değerlendirmesi 

Bir makine öğrenimi modelini eğitmeden önce, yapay zekâ sisteminin amacını; amaçlanan kullanım biçimini; nerede devreye alınacağını ve sistemle kimlerin etkileşim kuracağını anlamak için bir etki değerlendirmesi yapmak önemlidir. Bunlar, sistemi değerlendiren(ler) veya test uzmanlarının olası riskleri ve beklenen sonuçları belirlerken hangi etkenleri dikkate almaları gerektiğini anlamalarına yardımcı olur.

Etki değerlendirmesi yapılırken odaklanılacak alanlar şunlardır:

* **Bireyler üzerindeki olumsuz etki**.  Sistemin performansını engelleyen kısıtlamaların veya gerekliliklerin, desteklenmeyen kullanımların ya da bilinen sınırlamaların farkında olmak, sistemin bireylere zarar verebilecek biçimde kullanılmamasını sağlamak açısından hayati önem taşır.
* **Veri gereksinimleri**.  Sistemin verileri nasıl ve nerede kullanacağını anlamak, değerlendiricilerin göz önünde bulundurmanız gereken veri gereksinimlerini incelemesini sağlar (ör. GDPR veya HIPAA veri düzenlemeleri). Ayrıca, verilerin kaynağının veya miktarının eğitim için yeterli olup olmadığını inceleyin.
* **Etki özeti**.  Sistemi kullanmanın yol açabileceği olası zararların bir listesini oluşturun. Makine öğrenimi yaşam döngüsü boyunca belirlenen sorunların azaltılıp azaltılmadığını veya ele alınıp alınmadığını gözden geçirin.
* **Uygulanabilir hedefler** altı temel ilkenin her biri için. İlkelerin her birine ait hedeflere ulaşılıp ulaşılmadığını ve herhangi bir eksiklik olup olmadığını değerlendirin.


## Sorumlu yapay zekâ ile hata ayıklama  

Bir yazılım uygulamasında hata ayıklamaya benzer şekilde, bir yapay zekâ sisteminde hata ayıklamak da sistemdeki sorunları belirleyip çözmek için gerekli bir süreçtir. Bir modelin beklendiği gibi veya sorumlu biçimde performans göstermemesini etkileyen pek çok etken vardır. Geleneksel model performans ölçütlerinin çoğu, model performansının nicel toplamlarından ibarettir ve bir modelin sorumlu yapay zekâ ilkelerini nasıl ihlal ettiğini çözümlemek için yeterli değildir. Ayrıca makine öğrenimi modeli, sonuçlarını neyin belirlediğini anlamayı veya hata yaptığında açıklama sunmayı zorlaştıran bir kara kutudur. Bu kursun ilerleyen bölümlerinde, yapay zekâ sistemlerinde hata ayıklamaya yardımcı olması için Sorumlu Yapay Zekâ panosunu nasıl kullanacağımızı öğreneceğiz. Pano, veri bilimcileri ve yapay zekâ geliştiricilerinin aşağıdaki işlemleri yapabilmesi için bütüncül bir araç sunar:

* **Hata analizi**.  Sistemin adaletini veya güvenilirliğini etkileyebilecek model hata dağılımını belirlemek için.
* **Model özeti**. Veri grupları arasında model performansındaki farklılıkların nerelerde bulunduğunu keşfetmek için.
* **Veri analizi**.  Veri dağılımını anlamak ve adalet, kapsayıcılık ve güvenilirlik sorunlarına yol açabilecek olası veri önyargılarını belirlemek için.
* **Model yorumlanabilirliği**. Modelin tahminlerini nelerin etkilediğini veya belirlediğini anlamak için. Bu, şeffaflık ve hesap verebilirlik açısından önemli olan model davranışını açıklamaya yardımcı olur.


## 🚀 Meydan okuma 
 
Zararların en başta ortaya çıkmasını önlemek için şunları yapmalıyız: 

- sistemler üzerinde çalışan kişiler arasında farklı geçmişlere ve bakış açılarına yer vermek 
- toplumumuzun çeşitliliğini yansıtan veri kümelerine yatırım yapmak 
- sorumlu olmayan yapay zekâyı ortaya çıktığında tespit edip düzeltmek için makine öğrenimi yaşam döngüsünün her aşamasında daha iyi yöntemler geliştirmek 

Bir modelin güvenilmezliğinin model oluşturma ve kullanım süreçlerinde açıkça görüldüğü gerçek yaşam senaryolarını düşünün. Başka neleri göz önünde bulundurmalıyız? 

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Gözden geçirme ve bireysel çalışma 
 
Bu derste, makine öğreniminde adalet ve adaletsizlik kavramlarının bazı temel unsurlarını öğrendiniz.  
 
Konuları daha derinlemesine incelemek için şu atölyeyi izleyin: 

- Sorumlu yapay zekâ arayışında: İlkeleri uygulamaya dönüştürmek — Besmira Nushi, Mehrnoosh Sameki ve Amit Sharma

[![Sorumlu Yapay Zekâ Araç Kutusu: Sorumlu yapay zekâ geliştirmek için açık kaynaklı bir çerçeve](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Video için yukarıdaki görsele tıklayın: Besmira Nushi, Mehrnoosh Sameki ve Amit Sharma tarafından hazırlanan Sorumlu Yapay Zekâ Araç Kutusu: Sorumlu yapay zekâ geliştirmek için açık kaynaklı bir çerçeve

Ayrıca okuyun: 

- Microsoft’un Sorumlu Yapay Zekâ kaynak merkezi: [Sorumlu Yapay Zekâ Kaynakları – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsoft’un FATE araştırma grubu: [FATE: Yapay Zekâda Adalet, Hesap Verebilirlik, Şeffaflık ve Etik - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Sorumlu Yapay Zekâ Araç Kutusu GitHub deposu](https://github.com/microsoft/responsible-ai-toolbox)

Adaleti sağlamak için Azure Machine Learning araçları hakkında bilgi edinin:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Ödev

[RAI Toolbox’ı keşfedin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->