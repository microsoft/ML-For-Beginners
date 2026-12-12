# Makine öğrenimine giriş

## [Ders öncesi sınav](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Yeni başlayanlar için ML - Yeni Başlayanlar İçin Makine Öğrenimine Giriş](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Bu dersi anlatan kısa bir video için yukarıdaki görsele tıklayın.

Yeni başlayanlara yönelik klasik makine öğrenimi kursumuza hoş geldiniz! Bu konuya tamamen yeni olun ya da bir alanı tazelemek isteyen deneyimli bir ML uygulayıcısı olun, bize katılmanızdan mutluluk duyuyoruz! ML öğreniminiz için samimi bir başlangıç noktası oluşturmak istiyoruz; değerlendirmek, yanıtlamak ve içeriğimize dahil etmekten mutluluk duyacağımız [geri bildirimlerinizi](https://github.com/microsoft/ML-For-Beginners/discussions).

[![ML'ye Giriş](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Bir video için yukarıdaki görsele tıklayın: MIT'den John Guttag makine öğrenimini tanıtıyor

---
## Makine öğrenimine başlarken

Bu müfredata başlamadan önce bilgisayarınızı yerel olarak not defterlerini çalıştırmaya hazır hale getirmeniz gerekir.

- **Bu videolarla bilgisayarınızı yapılandırın**. Şunları öğrenmek için aşağıdaki bağlantıları kullanın: [Python'ı yüklemeyi](https://youtu.be/CXZYvNRIAKM) sisteminize ve [bir metin düzenleyici kurmayı](https://youtu.be/EU8eayHWoZg) geliştirme amacıyla.
- **Python öğrenin**. Ayrıca, şu konuda temel bilgi sahibi olmanız önerilir: [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), bu kursta kullandığımız ve veri bilimciler için yararlı olan bir programlama dili.
- **Node.js ve JavaScript öğrenin**. Web uygulamaları oluştururken bu kursta birkaç kez JavaScript de kullanıyoruz; bu nedenle [node](https://nodejs.org) ve [npm'in](https://www.npmjs.com/) yanı sıra [Visual Studio Code'un](https://code.visualstudio.com/) hem Python hem de JavaScript geliştirme için kurulu olması gerekir.
- **Bir GitHub hesabı oluşturun**. Bizi burada [GitHub'da](https://github.com)bulduğunuza göre zaten bir hesabınız olabilir; yoksa bir hesap oluşturun ve bu müfredatı kendiniz kullanmak için çatallayın. (Bize yıldız vermekten de çekinmeyin 😊)
- **Scikit-learn'i keşfedin**. Şunu tanıyın: [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), bu derslerde başvurduğumuz ML kütüphaneleri koleksiyonu.

---
## Makine öğrenimi nedir?

'Makine öğrenimi' terimi günümüzde en popüler ve en sık kullanılan terimlerden biridir. Teknolojiye herhangi bir ölçüde aşinaysanız, hangi alanda çalışıyor olursanız olun bu terimi en az bir kez duymuş olma olasılığınız oldukça yüksektir. Ancak makine öğreniminin işleyişi çoğu insan için bir gizemdir. Makine öğrenimine yeni başlayanlar için konu bazen bunaltıcı gelebilir. Bu nedenle makine öğreniminin gerçekte ne olduğunu anlamak ve pratik örneklerle adım adım öğrenmek önemlidir.

---
## Heyecan eğrisi

![ml heyecan eğrisi](../../../../translated_images/tr/hype.07183d711a17aafe.webp)

> Google Trends, 'makine öğrenimi' teriminin yakın dönemdeki 'heyecan eğrisini' gösteriyor

---
## Gizemli bir evren

Büyüleyici gizemlerle dolu bir evrende yaşıyoruz. Stephen Hawking, Albert Einstein ve daha pek çok büyük bilim insanı, çevremizdeki dünyanın gizemlerini açığa çıkaran anlamlı bilgiler aramaya hayatlarını adadı. Öğrenme, insan olmanın bir parçasıdır: Bir insan çocuğu, yetişkinliğe doğru büyürken her yıl yeni şeyler öğrenir ve dünyasının yapısını keşfeder.

---
## Çocuğun beyni

Çocuğun beyni ve duyuları, çevresindeki olguları algılar ve yaşamın gizli örüntülerini aşamalı olarak öğrenir; bunlar çocuğun, öğrendiği örüntüleri tanımak için mantıksal kurallar oluşturmasına yardımcı olur. İnsan beyninin öğrenme süreci, insanları bu dünyanın en gelişmiş canlısı haline getirir. Gizli örüntüleri keşfederek sürekli öğrenmek ve ardından bu örüntülerden yenilikler üretmek, yaşamımız boyunca kendimizi gittikçe geliştirmemizi sağlar. Bu öğrenme kapasitesi ve gelişme yeteneği, şu kavramla ilişkilidir: [beyin plastisitesi](https://www.simplypsychology.org/brain-plasticity.html). Yüzeysel bir bakışla, insan beyninin öğrenme süreci ile makine öğrenimi kavramları arasında bazı motive edici benzerlikler kurabiliriz.

---
## İnsan beyni

İnsan [beyni](https://www.livescience.com/29365-human-brain.html) gerçek dünyadaki şeyleri algılar, algıladığı bilgileri işler, akılcı kararlar verir ve koşullara göre belirli eylemlerde bulunur. Buna akıllıca davranmak diyoruz. Akıllı davranış sürecinin bir benzerini bir makineye programladığımızda buna yapay zekâ denir (AI).

---
## Bazı terimler

Terimler birbiriyle karıştırılabilse de makine öğrenimi (ML) yapay zekânın önemli bir alt kümesidir. **ML, algılanan verilerden anlamlı bilgiler çıkarmak ve gizli örüntüleri bulmak için özel algoritmalar kullanarak akılcı karar verme sürecini destekler.**.

---
## AI, ML, Derin Öğrenme

![AI, ML, derin öğrenme, veri bilimi](../../../../translated_images/tr/ai-ml-ds.537ea441b124ebf6.webp)

> AI, ML, derin öğrenme ve veri bilimi arasındaki ilişkileri gösteren bir diyagram. Görsel: [Jen Looper](https://twitter.com/jenlooper) şu görselden esinlenilmiştir: [bu grafik](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Ele alınacak kavramlar

Bu müfredatta, yeni başlayanların bilmesi gereken yalnızca makine öğreniminin temel kavramlarını ele alacağız. Temel olarak, birçok öğrencinin temel bilgileri öğrenmek için kullandığı mükemmel bir kütüphane olan Scikit-learn'ü kullanarak 'klasik makine öğrenimi' konusunu işleyeceğiz. Yapay zekâ veya derin öğrenmenin daha geniş kapsamlı kavramlarını anlamak için makine öğreniminin temellerine güçlü biçimde hâkim olmak vazgeçilmezdir; bu nedenle bu müfredatta bunları sunmak istiyoruz.

---
## Bu kursta şunları öğreneceksiniz:

- makine öğreniminin temel kavramları
- ML'nin tarihi
- ML ve adalet
- regresyon için ML teknikleri
- sınıflandırma için ML teknikleri
- kümeleme için ML teknikleri
- doğal dil işleme için ML teknikleri
- zaman serisi tahmini için ML teknikleri
- pekiştirmeli öğrenme
- ML'nin gerçek dünyadaki uygulamaları

---
## Ele almayacaklarımız

- derin öğrenme
- sinir ağları
- AI

Daha iyi bir öğrenme deneyimi sunmak için sinir ağlarının karmaşıklıklarından, 'derin öğrenmeden' (sinir ağları kullanılarak çok katmanlı modeller oluşturulması) ve farklı bir müfredatta ele alacağımız AI'dan kaçınacağız. Ayrıca bu geniş alanın o yönüne odaklanacak bir veri bilimi müfredatını da yakında sunacağız.

---
## Makine öğrenimini neden öğrenmelisiniz?

Sistemler açısından makine öğrenimi, akıllı kararlar vermeye yardımcı olmak amacıyla verilerdeki gizli örüntüleri öğrenebilen otomatik sistemlerin oluşturulması olarak tanımlanır.

Bu yaklaşım, insan beyninin dış dünyadan algıladığı verilere dayanarak bazı şeyleri nasıl öğrendiğinden kabaca esinlenmiştir.

✅ Bir işletmenin neden sabit kodlanmış, kurallara dayalı bir motor oluşturmak yerine makine öğrenimi stratejilerini kullanmak isteyebileceğini bir dakika düşünün.

---
## Veri kalitesi neden önemlidir?

Yüksek kaliteli veriler model performansını artırır. Gelişmiş makine öğrenimi algoritmaları kullanılsa bile, düşük kaliteli veya gürültülü veriler hatalı tahminlere yol açabilir.

---
## Makine öğreniminin uygulamaları

Makine öğrenimi uygulamaları artık neredeyse her yerde; akıllı telefonlarımız, bağlı cihazlarımız ve diğer sistemler tarafından üretilip toplumlarımızda dolaşan veriler kadar yaygınlar. Son teknoloji makine öğrenimi algoritmalarının muazzam potansiyelini göz önünde bulunduran araştırmacılar, çok boyutlu ve disiplinler arası gerçek yaşam sorunlarını çözme yeteneklerini büyük ölçüde olumlu sonuçlar elde ederek araştırıyor.

---
## Uygulamalı ML örnekleri

**Makine öğrenimini birçok şekilde kullanabilirsiniz**:

- Bir hastanın tıbbi geçmişinden veya raporlarından hastalık olasılığını tahmin etmek için.
- Hava olaylarını tahmin etmek için hava durumu verilerinden yararlanmak.
- Bir metnin duygu tonunu anlamak için.
- Propagandanın yayılmasını durdurmak amacıyla sahte haberleri tespit etmek için.

Finans, ekonomi, yer bilimi, uzay araştırmaları, biyomedikal mühendisliği, bilişsel bilim ve hatta beşerî bilimler alanları, kendi alanlarındaki zorlu ve yoğun veri işleme gerektiren sorunları çözmek için makine öğrenimini benimsedi.

---
## Sonuç

Makine öğrenimi, gerçek dünyadan veya üretilmiş verilerden anlamlı içgörüler bularak örüntü keşfi sürecini otomatikleştirir. Diğerlerinin yanı sıra iş dünyası, sağlık ve finans uygulamalarında da son derece değerli olduğunu kanıtlamıştır.

Yakın gelecekte, yaygın biçimde benimsenmesi nedeniyle makine öğreniminin temellerini anlamak her alandan insan için zorunlu hale gelecek.

---
# 🚀 Görev

AI, ML, derin öğrenme ve veri bilimi arasındaki farkları kağıt üzerinde veya şu çevrimiçi uygulamalardan birini kullanarak çizin: [Excalidraw](https://excalidraw.com/). Bu tekniklerin her birinin hangi tür sorunları çözmekte başarılı olduğuna dair bazı fikirler de ekleyin.

# [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Gözden geçirme ve bireysel çalışma

ML algoritmalarıyla bulutta nasıl çalışabileceğiniz hakkında daha fazla bilgi edinmek için şu kaynağı izleyin: [Öğrenme Yolu](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Şu konuyu ele alan bir [Öğrenme Yolu](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) izleyin: ML'nin temelleri.

---
# Ödev

[Başlayın](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->