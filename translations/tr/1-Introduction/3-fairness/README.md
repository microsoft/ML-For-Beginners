# Sorumlu yapay zekâyla makine öğrenimi çözümleri geliştirme
 
![Makine öğreniminde sorumlu yapay zekânın özeti — görsel not](../../../../translated_images/tr/ml-fairness.ef296ebec6afc98a.webp)
> Görsel not: [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Giriş

Bu müfredatta, makine öğreniminin gündelik hayatımızı nasıl etkilediğini ve etkileyebileceğini keşfetmeye başlayacaksınız. Sağlık hizmetlerindeki teşhisler, kredi başvurularının onaylanması veya dolandırıcılığın tespiti gibi günlük karar alma süreçlerinde sistemler ve modeller şimdiden rol oynuyor. Bu nedenle, güvenilir sonuçlar sunabilmeleri için bu modellerin iyi çalışması önemlidir. Her yazılım uygulaması gibi yapay zekâ sistemleri de beklentileri karşılamayabilir veya istenmeyen sonuçlar doğurabilir. Bu yüzden bir yapay zekâ modelinin davranışını anlayabilmek ve açıklayabilmek çok önemlidir. 

Bu modelleri oluştururken kullandığınız verilerde ırk, cinsiyet, siyasi görüş veya din gibi belirli demografik grupların yer almadığını ya da bu grupların orantısız biçimde temsil edildiğini düşünün. Modelin çıktısı bazı demografik grupları kayıracak şekilde yorumlanırsa ne olur? Bunun uygulama açısından sonuçları nelerdir? Ayrıca model olumsuz bir sonuç doğurup insanlara zarar verirse ne olur? Yapay zekâ sistemlerinin davranışından kim sorumludur? Bu müfredatta ele alacağımız sorulardan bazıları bunlardır. 

Bu derste: 

- Makine öğreniminde adaletin ve adaletsizlikle ilgili zararların önemine dair farkındalığınızı artıracaksınız.
- Güvenilirliği ve güvenliği sağlamak için aykırı değerleri ve alışılmadık senaryoları inceleme uygulamasını öğreneceksiniz.
- Kapsayıcı sistemler tasarlayarak herkesi güçlendirmenin gerekliliğini anlayacaksınız.
- Verilerin ve insanların gizliliğini ve güvenliğini korumanın ne kadar önemli olduğunu keşfedeceksiniz.
- Yapay zekâ modellerinin davranışını açıklamak için şeffaf bir yaklaşım benimsemenin önemini göreceksiniz.
- Yapay zekâ sistemlerine güven oluşturmak için hesap verebilirliğin ne kadar gerekli olduğunu göz önünde bulunduracaksınız.

## Ön koşul

Ön koşul olarak, lütfen "Sorumlu Yapay Zekâ İlkeleri" Öğrenme Yolunu tamamlayın ve aşağıdaki konuyla ilgili videoyu izleyin:

Şu bağlantıyı izleyerek Sorumlu Yapay Zekâ hakkında daha fazla bilgi edinin: [Öğrenme Yolu](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Microsoft'un Sorumlu Yapay Zekâ Yaklaşımı](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Video için yukarıdaki görsele tıklayın: Microsoft'un Sorumlu Yapay Zekâ Yaklaşımı

## Adalet

Yapay zekâ sistemleri herkese adil davranmalı ve benzer insan gruplarını farklı biçimlerde etkilemekten kaçınmalıdır. Örneğin, yapay zekâ sistemleri tıbbi tedavi, kredi başvuruları veya istihdam konusunda rehberlik sunarken benzer belirtilere, mali koşullara veya mesleki niteliklere sahip herkese aynı önerileri sunmalıdır. Her birimiz, kararlarımızı ve eylemlerimizi etkileyen kalıtsal önyargılar taşırız. Bu önyargılar, yapay zekâ sistemlerini eğitmek için kullandığımız verilerde belirgin olabilir. Bu tür bir yönlendirme bazen kasıtsız olarak gerçekleşebilir. Verilere ne zaman önyargı kattığınızı bilinçli olarak fark etmek çoğu zaman zordur. 

**“Adaletsizlik”** ırk, cinsiyet, yaş veya engellilik durumu açısından tanımlananlar gibi bir grup insan üzerindeki olumsuz etkileri veya “zararları” kapsar. Adaletle ilgili başlıca zararlar şu şekilde sınıflandırılabilir: 

- **Kaynakların dağıtımı**, örneğin bir cinsiyetin veya etnik kökenin diğerine tercih edilmesi.
- **Hizmet kalitesi**. Verileri tek bir özel senaryo için eğitirseniz ancak gerçeklik çok daha karmaşıksa hizmetin performansı düşer. Örneğin, koyu tenli insanları algılayamayan bir sıvı sabunluk. [Kaynak](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Aşağılama**. Bir şeyi veya birini haksız yere eleştirmek ve etiketlemek. Örneğin, bir görüntü etiketleme teknolojisi, koyu tenli insanların görüntülerini yanlışlıkla goril olarak etiketlemesiyle kötü bir üne kavuştu.
- **Aşırı veya yetersiz temsil**. Buradaki fikir, belirli bir grubun belli bir meslekte görülmemesidir. Bunu desteklemeyi sürdüren her hizmet veya işlev zarara katkıda bulunur.
- **Kalıp yargılar**. Belirli bir grubu önceden belirlenmiş özelliklerle ilişkilendirmek. Örneğin, İngilizce ile Türkçe arasında çalışan bir dil çeviri sistemi, cinsiyetle ilgili kalıp yargılar içeren sözcükler nedeniyle hatalı çeviriler yapabilir.

![Türkçeye çeviri](../../../../translated_images/tr/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> Türkçeye çeviri

![İngilizceye geri çeviri](../../../../translated_images/tr/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> İngilizceye geri çeviri

Yapay zekâ sistemlerini tasarlarken ve test ederken, yapay zekânın adil olmasını ve insanlara da yasak olan önyargılı veya ayrımcı kararlar vermek üzere programlanmamasını sağlamalıyız. Yapay zekâ ve makine öğreniminde adaleti güvence altına almak, karmaşık bir sosyoteknik zorluk olmaya devam ediyor. 

### Güvenilirlik ve emniyet

Güven oluşturmak için yapay zekâ sistemlerinin olağan ve beklenmedik koşullarda güvenilir, emniyetli ve tutarlı olması gerekir. Özellikle aykırı durumlar olmak üzere, yapay zekâ sistemlerinin çeşitli koşullarda nasıl davranacağını bilmek önemlidir. Yapay zekâ çözümleri geliştirirken, bu çözümlerin karşılaşacağı çok çeşitli koşullarla nasıl başa çıkılacağına özellikle odaklanmak gerekir. Örneğin, sürücüsüz bir araç insanların güvenliğini en öncelikli konu olarak ele almalıdır. Bu nedenle araca güç veren yapay zekâ; gece, gök gürültülü fırtınalar veya tipi, yola fırlayan çocuklar, evcil hayvanlar, yol çalışmaları gibi aracın karşılaşabileceği tüm senaryoları hesaba katmalıdır. Bir yapay zekâ sisteminin çok çeşitli koşullarla güvenilir ve emniyetli biçimde başa çıkabilmesi, veri bilimcisinin veya yapay zekâ geliştiricisinin sistemi tasarlarken ya da test ederken ne ölçüde öngörüde bulunduğunu gösterir.  

> [🎥 Video için buraya tıklayın: Yapay zekâda güvenilirlik ve emniyet](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Kapsayıcılık

Yapay zekâ sistemleri herkesi sürece dahil edecek ve güçlendirecek şekilde tasarlanmalıdır. Veri bilimcileri ve yapay zekâ geliştiricileri, yapay zekâ sistemlerini tasarlarken ve uygularken, insanları istemeden dışlayabilecek olası engelleri belirleyip ortadan kaldırmalıdır. Örneğin, dünya genelinde 1 milyar engelli insan var. Yapay zekânın ilerlemesiyle bu kişiler gündelik yaşamlarında çok çeşitli bilgi ve fırsatlara daha kolay erişebilir. Engelleri ortadan kaldırmak, herkese yarar sağlayacak daha iyi deneyimler sunan yapay zekâ ürünlerini yenilemek ve geliştirmek için fırsatlar yaratır. 

> [🎥 Video için buraya tıklayın: Yapay zekâda kapsayıcılık](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Güvenlik ve gizlilik 

Yapay zekâ sistemleri güvenli olmalı ve insanların gizliliğine saygı göstermelidir. Gizliliklerini, bilgilerini veya yaşamlarını riske atan sistemlere insanlar daha az güvenir. Makine öğrenimi modellerini eğitirken en iyi sonuçları elde etmek için verilere dayanırız. Bunu yaparken verilerin kaynağını ve bütünlüğünü göz önünde bulundurmalıyız. Örneğin, verileri kullanıcı mı gönderdi, yoksa veriler herkese açık mıydı? Ayrıca verilerle çalışırken, gizli bilgileri koruyabilen ve saldırılara karşı koyabilen yapay zekâ sistemleri geliştirmek çok önemlidir. Yapay zekâ yaygınlaştıkça gizliliği korumak ve önemli kişisel ve ticari bilgileri güvence altına almak daha kritik ve karmaşık hale geliyor. Yapay zekâ sistemlerinin insanlar hakkında doğru ve bilgilendirilmiş tahminlerde ve kararlarda bulunabilmesi için verilere erişim gerektiğinden, yapay zekâda gizlilik ve veri güvenliği konularına özellikle dikkat edilmelidir. 

> [🎥 Video için buraya tıklayın: Yapay zekâda güvenlik](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Bir sektör olarak, büyük ölçüde GDPR gibi düzenlemelerin etkisiyle gizlilik ve güvenlik alanlarında önemli ilerlemeler kaydettik (Genel Veri Koruma Tüzüğü). 
- Ancak yapay zekâ sistemleri söz konusu olduğunda, sistemleri daha kişisel ve etkili hale getirmek için daha fazla kişisel veriye duyulan ihtiyaç ile gizlilik arasındaki gerilimi kabul etmeliyiz. 
- İnternete bağlı bilgisayarların ortaya çıkışında olduğu gibi, yapay zekâyla ilgili güvenlik sorunlarının sayısında da büyük bir artış görüyoruz. 
- Aynı zamanda, yapay zekânın güvenliği artırmak için kullanıldığını da gördük. Örneğin, günümüzde modern antivirüs tarayıcılarının çoğu yapay zekâ sezgiselleriyle çalışıyor. 
- Veri bilimi süreçlerimizin en güncel gizlilik ve güvenlik uygulamalarıyla uyum içinde olmasını sağlamalıyız. 


### Şeffaflık
Yapay zekâ sistemleri anlaşılabilir olmalıdır. Şeffaflığın temel bir parçası, yapay zekâ sistemlerinin ve bileşenlerinin davranışını açıklamaktır. Yapay zekâ sistemlerini daha iyi anlamak için paydaşların bu sistemlerin nasıl ve neden çalıştığını kavraması gerekir; böylece olası performans sorunlarını, güvenlik ve gizlilikle ilgili kaygıları, önyargıları, dışlayıcı uygulamaları veya istenmeyen sonuçları belirleyebilirler. Ayrıca yapay zekâ sistemlerini kullananların, bu sistemleri ne zaman, neden ve nasıl kullanmayı seçtikleri konusunda dürüst ve açık olmaları gerektiğine inanıyoruz. Kullandıkları sistemlerin kısıtlamalarını da açıklamalılar. Örneğin, bir banka tüketicilere kredi verme kararlarını desteklemek için bir yapay zekâ sistemi kullanıyorsa, sonuçları incelemek ve sistemin önerilerini hangi verilerin etkilediğini anlamak önemlidir. Hükümetler sektörler genelinde yapay zekâyı düzenlemeye başlıyor; bu nedenle veri bilimcileri ve kuruluşlar, özellikle istenmeyen bir sonuç ortaya çıktığında, bir yapay zekâ sisteminin düzenleyici gereklilikleri karşılayıp karşılamadığını açıklamalıdır. 

> [🎥 Video için buraya tıklayın: Yapay zekâda şeffaflık](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Yapay zekâ sistemleri çok karmaşık olduğundan, nasıl çalıştıklarını anlamak ve sonuçları yorumlamak zordur. 
- Bu anlayış eksikliği, bu sistemlerin yönetilme, işletilme ve belgelenme biçimini etkiler. 
- Daha da önemlisi, bu anlayış eksikliği bu sistemlerin ürettiği sonuçlara dayanılarak alınan kararları etkiler. 

### Hesap verebilirlik 
 
Yapay zekâ sistemlerini tasarlayan ve devreye alan kişiler, sistemlerinin nasıl çalıştığından sorumlu olmalıdır. Hesap verebilirlik ihtiyacı, yüz tanıma gibi hassas teknolojilerin kullanımında özellikle kritiktir. Son zamanlarda, özellikle kayıp çocukları bulmak gibi alanlarda teknolojinin potansiyelini gören kolluk kuvvetleri kuruluşlarının yüz tanıma teknolojisine yönelik talebi artıyor. Ancak bu teknolojiler, örneğin belirli kişilerin sürekli gözetlenmesini sağlayarak, bir hükümet tarafından vatandaşların temel özgürlüklerini tehlikeye atmak için kullanılabilir. Bu nedenle veri bilimcileri ve kuruluşlar, yapay zekâ sistemlerinin bireyler veya toplum üzerindeki etkilerinden sorumlu olmalıdır.

[![Önde Gelen Yapay Zekâ Araştırmacısı Yüz Tanıma Yoluyla Kitlesel Gözetim Konusunda Uyarıyor](../../../../translated_images/tr/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Video için yukarıdaki görsele tıklayın: Yüz Tanıma Yoluyla Kitlesel Gözetim Uyarıları 

Sonuçta, yapay zekâyı topluma kazandıran ilk nesil olarak kuşağımızın karşı karşıya olduğu en büyük sorulardan biri, bilgisayarların insanlara karşı hesap verebilir kalmasını ve bilgisayarları tasarlayan kişilerin diğer herkese karşı hesap verebilir olmasını nasıl sağlayacağımızdır.

## Etki değerlendirmesi 

Bir makine öğrenimi modelini eğitmeden önce, yapay zekâ sisteminin amacını, kullanım amacının ne olduğunu, nerede devreye alınacağını ve sistemle kimlerin etkileşim kuracağını anlamak için bir etki değerlendirmesi yapmak önemlidir. Bunlar, olası riskleri ve beklenen sonuçları belirlerken hangi faktörleri göz önünde bulundurmaları gerektiğini anlamaları için incelemeci(ler) veya test uzmanlarına yardımcı olur.

Etki değerlendirmesi yapılırken odaklanılacak alanlar şunlardır:

* **Bireyler üzerindeki olumsuz etkiler**.  Sistemin performansını engelleyen kısıtlamaların, gerekliliklerin, desteklenmeyen kullanım biçimlerinin veya bilinen sınırlamaların farkında olmak, sistemin bireylere zarar verebilecek şekilde kullanılmamasını sağlamak açısından hayati önem taşır.
* **Veri gereksinimleri**.  Sistemin verileri nasıl ve nerede kullanacağını anlamak, incelemecilerin göz önünde bulundurmanız gereken veri gereksinimlerini araştırmasına olanak tanır (ör. GDPR veya HIPAA veri düzenlemeleri). Ayrıca, veri kaynağının veya miktarının eğitim için yeterli olup olmadığını inceleyin.
* **Etkinin özeti**.  Sistemin kullanımından kaynaklanabilecek olası zararların bir listesini çıkarın. Makine öğrenimi yaşam döngüsü boyunca, belirlenen sorunların azaltılıp azaltılmadığını veya ele alınıp alınmadığını gözden geçirin.
* **Uygulanabilir hedefler** altı temel ilkenin her biri için. Her ilkenin hedeflerine ulaşılıp ulaşılmadığını ve herhangi bir eksiklik olup olmadığını değerlendirin.


## Sorumlu yapay zekâyla hata ayıklama  

Bir yazılım uygulamasında hata ayıklamaya benzer şekilde, bir yapay zekâ sisteminde hata ayıklamak da sistemdeki sorunları belirleyip çözmek için gerekli bir süreçtir. Bir modelin beklendiği gibi veya sorumlu biçimde çalışmamasına yol açabilecek pek çok etken vardır. Geleneksel model performansı ölçütlerinin çoğu, model performansını sayısal olarak özetler ve bu, bir modelin sorumlu yapay zekâ ilkelerini nasıl ihlal ettiğini incelemek için yeterli değildir. Ayrıca, makine öğrenimi modeli bir kara kutudur; bu nedenle modelin sonuçlarını neyin belirlediğini anlamak veya hata yaptığında açıklama sunmak zordur. Bu kursun ilerleyen bölümlerinde, yapay zekâ sistemlerinde hata ayıklamaya yardımcı olması için Sorumlu Yapay Zekâ panosunu nasıl kullanacağımızı öğreneceğiz. Pano, veri bilimcilerinin ve yapay zekâ geliştiricilerinin aşağıdaki işlemleri yapmasını sağlayan bütünsel bir araç sunar:

* **Hata analizi**.  Sistemin adaletini veya güvenilirliğini etkileyebilecek model hata dağılımını belirlemek için.
* **Modele genel bakış**. Veri grupları arasında model performansında hangi farklılıkların bulunduğunu keşfetmek için.
* **Veri analizi**.  Veri dağılımını anlamak ve adalet, kapsayıcılık ve güvenilirlik sorunlarına yol açabilecek olası veri önyargılarını belirlemek için.
* **Model yorumlanabilirliği**. Modelin tahminlerini nelerin etkilediğini anlamak için. Bu, şeffaflık ve hesap verebilirlik açısından önemli olan model davranışını açıklamaya yardımcı olur.


## 🚀 Meydan okuma 
 
Zararların en başta ortaya çıkmasını önlemek için şunları yapmalıyız: 

- sistemler üzerinde çalışan kişiler arasında farklı geçmişlere ve bakış açılarına yer vermek 
- toplumumuzun çeşitliliğini yansıtan veri kümelerine yatırım yapmak 
- sorumsuz yapay zekâ ortaya çıktığında onu tespit etmek ve düzeltmek için makine öğrenimi yaşam döngüsü boyunca daha iyi yöntemler geliştirmek 

Bir modelin güvenilmezliğinin model geliştirme ve kullanım aşamalarında açıkça görüldüğü gerçek yaşam senaryolarını düşünün. Başka neleri göz önünde bulundurmalıyız? 

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Gözden geçirme ve bireysel çalışma 
 
Bu derste, makine öğreniminde adalet ve adaletsizlik kavramlarının bazı temel yönlerini öğrendiniz.  
 
Konuları daha derinlemesine incelemek için bu atölyeyi izleyin: 

- Sorumlu yapay zekâ arayışında: İlkeleri uygulamaya dönüştürmek — Besmira Nushi, Mehrnoosh Sameki ve Amit Sharma

[![Sorumlu Yapay Zekâ Araç Kutusu: Sorumlu yapay zekâ oluşturmak için açık kaynaklı bir çerçeve](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Video için yukarıdaki görsele tıklayın: Besmira Nushi, Mehrnoosh Sameki ve Amit Sharma tarafından hazırlanan Sorumlu Yapay Zekâ Araç Kutusu: Sorumlu yapay zekâ oluşturmak için açık kaynaklı bir çerçeve

Ayrıca okuyun: 

- Microsoft’un RAI kaynak merkezi: [Sorumlu Yapay Zekâ Kaynakları – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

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