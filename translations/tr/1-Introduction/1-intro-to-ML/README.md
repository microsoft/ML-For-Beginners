# Makine öğrenmesine giriş

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Yeni başlayanlar için makine öğrenmesi - Yeni başlayanlar için makine öğrenmesine giriş](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Bu dersi kısaca anlatan videoyu izlemek için yukarıdaki görsele tıklayın.

Yeni başlayanlar için klasik makine öğrenmesi kursuna hoş geldiniz! Bu konuya tamamen yeni olsanız da belirli bir konuda bilgilerini tazelemek isteyen deneyimli bir makine öğrenmesi uygulayıcısı olsanız da aramıza katılmanızdan mutluluk duyarız! Makine öğrenmesi çalışmalarınız için samimi bir başlangıç noktası oluşturmak istiyoruz; sizin geri bildiriminizi değerlendirmekten, yanıtlamaktan ve [geri bildiriminizi](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Makine öğrenmesine giriş](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Bir video izlemek için yukarıdaki görsele tıklayın: MIT'den John Guttag makine öğrenmesini tanıtıyor

---
## Makine öğrenmesine başlarken

Bu müfredata başlamadan önce bilgisayarınızı ayarlamanız ve not defterlerini yerel olarak çalıştırmaya hazır hâle getirmeniz gerekir.

- **Bu videolarla bilgisayarınızı yapılandırın**. Öğrenmek için aşağıdaki bağlantıları kullanın [Python'ı nasıl yükleyeceğinizi](https://youtu.be/CXZYvNRIAKM) sisteminize [bir metin düzenleyiciyi nasıl kuracağınızı](https://youtu.be/EU8eayHWoZg) geliştirme için.
- **Python öğrenin**. Ayrıca temel düzeyde bilgi sahibi olmanız da önerilir: [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), bu kursta kullandığımız ve veri bilimciler için yararlı bir programlama dili.
- **Node.js ve JavaScript öğrenin**. Web uygulamaları geliştirirken bu kursta birkaç kez JavaScript de kullanıyoruz, bu nedenle [node](https://nodejs.org) ve [npm](https://www.npmjs.com/) ile birlikte [Visual Studio Code'un](https://code.visualstudio.com/) hem Python hem de JavaScript geliştirme için kullanılabilir olması gerekir.
- **Bir GitHub hesabı oluşturun**. Bizi burada bulduğunuza göre [GitHub'da](https://github.com)zaten bir hesabınız olabilir; yoksa bir hesap oluşturun ve ardından bu müfredatı kendi kullanımınız için çatallayın. (Bize yıldız vermekten de çekinmeyin 😊)
- **Scikit-learn'i keşfedin**. Bu derslerde başvurduğumuz bir makine öğrenmesi kütüphaneleri kümesi olan [Scikit-learn'i](https://scikit-learn.org/stable/user_guide.html)tanıyın.

---
## Makine öğrenmesi nedir?

'Makine öğrenmesi' terimi günümüzde en popüler ve sık kullanılan terimlerden biridir. Teknolojiye az çok aşinaysanız, hangi alanda çalıştığınızdan bağımsız olarak bu terimi en az bir kez duymuş olma ihtimaliniz yüksektir. Ancak makine öğrenmesinin nasıl işlediği çoğu insan için bir muammadır. Makine öğrenmesine yeni başlayanlar için konu bazen bunaltıcı gelebilir. Bu nedenle makine öğrenmesinin gerçekte ne olduğunu anlamak ve pratik örneklerle adım adım öğrenmek önemlidir.

---
## Abartı eğrisi

![makine öğrenmesi abartı eğrisi](../../../../translated_images/tr/hype.07183d711a17aafe.webp)

> Google Trends, 'makine öğrenmesi' teriminin yakın zamandaki 'abartı eğrisini' gösteriyor

---
## Gizemlerle dolu bir evren

Büyüleyici gizemlerle dolu bir evrende yaşıyoruz. Stephen Hawking, Albert Einstein ve daha pek çok büyük bilim insanı, çevremizdeki dünyanın gizemlerini açığa çıkaran anlamlı bilgiler aramak için hayatlarını adadı. Öğrenme, insan olmanın bir parçasıdır: İnsan yavrusu yeni şeyler öğrenir ve yetişkinliğe doğru büyürken dünyasının yapısını her yıl biraz daha keşfeder.

---
## Çocuğun beyni

Çocuğun beyni ve duyuları çevresindeki gerçekleri algılar ve zamanla yaşamın gizli örüntülerini öğrenir; bu örüntüler, çocuğun öğrendiği kalıpları belirlemek için mantıklı kurallar oluşturmasına yardımcı olur. İnsan beyninin öğrenme süreci, insanı bu dünyadaki en gelişmiş canlı hâline getirir. Gizli örüntüleri keşfederek sürekli öğrenmek ve ardından bu örüntüler üzerinde yenilikler yapmak, yaşamımız boyunca kendimizi giderek geliştirmemizi sağlar. Bu öğrenme kapasitesi ve gelişme yeteneği, şu kavramla ilişkilidir: [beyin plastisitesi](https://www.simplypsychology.org/brain-plasticity.html). Yüzeysel olarak bakıldığında, insan beyninin öğrenme süreciyle makine öğrenmesi kavramları arasında motive edici bazı benzerlikler kurabiliriz.

---
## İnsan beyni

İnsan [beyni](https://www.livescience.com/29365-human-brain.html) gerçek dünyadaki şeyleri algılar, algıladığı bilgileri işler, mantıklı kararlar verir ve koşullara göre belirli eylemlerde bulunur. Buna akıllı davranmak diyoruz. Akıllı davranış sürecinin bir kopyasını bir makineye programladığımızda buna yapay zekâ denir (YZ).

---
## Bazı terimler

Terimler birbiriyle karıştırılabilse de makine öğrenmesi (MÖ) yapay zekânın önemli bir alt kümesidir. **Makine öğrenmesi, algılanan verilerden anlamlı bilgiler çıkarmak ve gizli örüntüleri bulmak için özel algoritmalar kullanarak mantıklı karar verme sürecini desteklemeye odaklanır**.

---
## YZ, makine öğrenmesi, derin öğrenme

![YZ, makine öğrenmesi, derin öğrenme, veri bilimi](../../../../translated_images/tr/ai-ml-ds.537ea441b124ebf6.webp)

> YZ, makine öğrenmesi, derin öğrenme ve veri bilimi arasındaki ilişkileri gösteren bir diyagram. İnfografik: [Jen Looper](https://twitter.com/jenlooper) şu görselden esinlenilmiştir: [bu görsel](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Ele alınacak kavramlar

Bu müfredatta, yeni başlayanların bilmesi gereken yalnızca temel makine öğrenmesi kavramlarını ele alacağız. Temel bilgileri öğrenmek için pek çok öğrencinin kullandığı mükemmel bir kütüphane olan Scikit-learn'den yararlanarak, öncelikle 'klasik makine öğrenmesi' dediğimiz konuları işleyeceğiz. Yapay zekâ veya derin öğrenme gibi daha geniş kapsamlı kavramları anlamak için makine öğrenmesinin temellerine sağlam biçimde hâkim olmak şarttır; bu nedenle bu bilgileri burada sunmak istiyoruz.

---
## Bu kursta şunları öğreneceksiniz:

- makine öğrenmesinin temel kavramları
- makine öğrenmesinin tarihi
- makine öğrenmesi ve adalet
- makine öğrenmesinde regresyon teknikleri
- makine öğrenmesinde sınıflandırma teknikleri
- makine öğrenmesinde kümeleme teknikleri
- makine öğrenmesinde doğal dil işleme teknikleri
- makine öğrenmesinde zaman serisi tahmin teknikleri
- pekiştirmeli öğrenme
- makine öğrenmesinin gerçek dünyadaki uygulamaları

---
## Ele almayacaklarımız

- derin öğrenme
- sinir ağları
- YZ

Daha iyi bir öğrenme deneyimi sunmak için, sinir ağlarıyla çok katmanlı modeller oluşturma yöntemi olan 'derin öğrenmenin' ve başka bir müfredatta ele alacağımız YZ'nin karmaşıklıklarından kaçınacağız. Ayrıca bu geniş alanın o yönüne odaklanacak bir veri bilimi müfredatını da yakında sunacağız.

---
## Makine öğrenmesini neden öğrenmelisiniz?

Sistemler açısından makine öğrenmesi, akıllı kararlar vermeye yardımcı olmak için verilerdeki gizli örüntüleri öğrenebilen otomatik sistemlerin oluşturulması olarak tanımlanır.

Bu yaklaşım, insan beyninin dış dünyadan algıladığı verilere dayanarak bazı şeyleri öğrenme biçiminden kabaca esinlenmiştir.

✅ Bir işletmenin neden sabit kodlanmış, kurallara dayalı bir motor oluşturmak yerine makine öğrenmesi stratejilerini kullanmayı denemek isteyebileceğini düşünün.

---
## Veri kalitesi neden önemlidir?

Yüksek kaliteli veriler model performansını artırır. Gelişmiş makine öğrenmesi algoritmaları kullanılsa bile, düşük kaliteli veya gürültülü veriler hatalı tahminlere yol açabilir.

---
## Makine öğrenmesinin uygulamaları

Makine öğrenmesinin uygulamaları artık neredeyse her yerde ve akıllı telefonlarımız, bağlantılı cihazlarımız ve diğer sistemlerimiz tarafından üretilerek toplumlarımızda dolaşan veriler kadar yaygın. Son teknoloji makine öğrenmesi algoritmalarının muazzam potansiyelini göz önünde bulunduran araştırmacılar, çok boyutlu ve disiplinler arası gerçek yaşam sorunlarını çözme kapasitelerini olumlu sonuçlar elde edecek şekilde araştırıyor.

---
## Uygulamalı makine öğrenmesi örnekleri

**Makine öğrenmesini pek çok şekilde kullanabilirsiniz**:

- Bir hastanın tıbbi geçmişinden veya raporlarından hastalığa yakalanma olasılığını tahmin etmek için.
- Hava olaylarını tahmin etmek için hava durumu verilerinden yararlanmak.
- Bir metnin duygu tonunu anlamak için.
- Propagandanın yayılmasını durdurmak için sahte haberleri tespit etmek.

Finans, ekonomi, yer bilimi, uzay araştırmaları, biyomedikal mühendisliği, bilişsel bilim ve hatta beşerî bilimler gibi alanlar, kendi alanlarındaki zahmetli ve yoğun veri işleme gerektiren sorunları çözmek için makine öğrenmesini benimsedi.

---
## Sonuç

Makine öğrenmesi, gerçek dünyadan alınan veya üretilen verilerden anlamlı içgörüler bularak örüntü keşfi sürecini otomatikleştirir. Diğerlerinin yanı sıra iş dünyası, sağlık ve finans uygulamalarında da son derece değerli olduğunu kanıtlamıştır.

Yaygın biçimde benimsenmesi nedeniyle yakın gelecekte, makine öğrenmesinin temellerini anlamak her alandan insan için bir gereklilik hâline gelecek.

---
# 🚀 Görev

Yapay zekâ, makine öğrenmesi, derin öğrenme ve veri bilimi arasındaki farkları anladığınızı kâğıda ya da [Excalidraw](https://excalidraw.com/)gibi çevrimiçi bir uygulamaya çizin. Bu tekniklerin her biriyle çözülmeye uygun sorunlara dair birkaç fikir ekleyin.

# [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Gözden geçirme ve bireysel çalışma

Bulutta makine öğrenmesi algoritmalarıyla nasıl çalışabileceğiniz hakkında daha fazla bilgi edinmek için şu [Öğrenme Yolunu](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

şu [Öğrenme Yolunu](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) izleyerek makine öğrenmesinin temelleri hakkında bilgi edinin.

---
# Ödev

[Başlayın](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->