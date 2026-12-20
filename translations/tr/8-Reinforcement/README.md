# Pekiştirmeli öğrenmeye giriş

Pekiştirmeli öğrenme (RL), denetimli ve denetimsiz öğrenmenin yanı sıra temel makine öğrenmesi paradigmalarından biri olarak görülür. RL tamamen kararlarla ilgilidir: doğru kararları vermek ya da en azından onlardan öğrenmek.

Borsa gibi simüle edilmiş bir ortamınız olduğunu düşünün. Belirli bir düzenleme getirirseniz ne olur? Olumlu ya da olumsuz bir etkisi olur mu? Olumsuz bir şey olursa, bunu _olumsuz pekiştirme olarak ele alıp_, ondan öğrenmeniz ve yön değiştirmeniz gerekir. Olumlu bir sonuç alırsanız, bu _olumlu pekiştirme üzerine inşa etmeniz gerekir_.

![Peter ve Kurt](../../../translated_images/tr/peter.779730f9ba3a8a8d.webp)

> Peter ve arkadaşlarının aç kurttan kaçması gerekiyor! Görsel: [Jen Looper](https://twitter.com/jenlooper)

## Bölgesel konu: Peter ve Kurt (Rusya)

[Peter ve Kurt](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) Rus besteci tarafından yazılmış müzikal bir masaldır [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Cesur genç öncü Peter'ın evinden çıkıp kurdu kovalamak için ormandaki açıklığa gidişini anlatır. Bu bölümde, Peter'a yardımcı olacak makine öğrenmesi algoritmalarını eğiteceğiz:

- **Keşfetmek** çevresini ve en uygun gezinme haritasını oluşturmak
- **Öğrenmek** daha hızlı hareket etmek için kaykay kullanmayı ve üzerinde dengede durmayı.

[![Peter ve Kurt](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Prokofiev'in Peter ve Kurt eserini dinlemek için yukarıdaki görsele tıklayın

## Pekiştirmeli öğrenme

Önceki bölümlerde iki makine öğrenmesi problemi örneği gördünüz:

- **Denetimli**, öğrenmede, çözmek istediğimiz probleme yönelik örnek çözümler sunan veri kümelerine sahibiz. [Sınıflandırma](../4-Classification/README.md) ve [regresyon](../2-Regression/README.md) denetimli öğrenme görevleridir.
- **Denetimsiz**, öğrenmede etiketlenmiş eğitim verimiz yoktur. Denetimsiz öğrenmenin temel örneği [kümeleme](../5-Clustering/README.md).

Bu bölümde, etiketlenmiş eğitim verisi gerektirmeyen yeni bir öğrenme problemi türünü tanıtacağız. Bu tür problemlerin birkaç çeşidi vardır:

- **[Yarı denetimli öğrenme](https://wikipedia.org/wiki/Semi-supervised_learning)**, burada, modeli önceden eğitmek için kullanılabilecek çok sayıda etiketsiz verimiz vardır.
- **[Pekiştirmeli öğrenme](https://wikipedia.org/wiki/Reinforcement_learning)**, bir ajanın, simüle edilmiş bir ortamda deneyler yaparak nasıl davranacağını öğrendiği öğrenme türüdür.

### Örnek - bilgisayar oyunu

Bilgisayara satranç ya da [Super Mario](https://wikipedia.org/wiki/Super_Mario)gibi bir oyunu oynamayı öğretmek istediğinizi varsayalım. Bilgisayarın bir oyunu oynayabilmesi için her oyun durumunda hangi hamleyi yapacağını tahmin etmesi gerekir. Bu bir sınıflandırma problemi gibi görünebilir ama öyle değildir; çünkü elimizde durumları ve bunlara karşılık gelen eylemleri içeren bir veri kümesi yoktur. Mevcut satranç maçları veya Super Mario oynayan oyuncuların kayıtları gibi bazı verilerimiz olsa da, bu verilerin olası durumların yeterince büyük bir bölümünü kapsaması muhtemelen mümkün değildir.

Mevcut oyun verilerine bakmak yerine, **Pekiştirmeli Öğrenme** (RL) şu fikre dayanır: *bilgisayara oyunu birçok kez oynatıp* sonucu gözlemlemeye. Dolayısıyla, Pekiştirmeli Öğrenmeyi uygulamak için iki şeye ihtiyacımız var:

- **Bir ortam** ve **bir simülatör** oyunu birçok kez oynamamıza olanak tanıyan. Bu simülatör, tüm oyun kurallarının yanı sıra olası durumları ve eylemleri de tanımlar.

- **Bir ödül işlevi**, her hamle veya oyun sırasında ne kadar başarılı olduğumuzu bize bildirecek.

Diğer makine öğrenmesi türleriyle RL arasındaki temel fark, RL'de genellikle oyunu bitirene kadar kazanıp kazanmadığımızı bilmememizdir. Dolayısıyla, tek başına belirli bir hamlenin iyi olup olmadığını söyleyemeyiz; yalnızca oyunun sonunda bir ödül alırız. Amacımız, belirsiz koşullar altında bir modeli eğitmemizi sağlayacak algoritmalar tasarlamaktır. Adı **Q-learning**.

## Dersler

1. [Pekiştirmeli öğrenmeye giriş ve Q-learning](1-QLearning/README.md)
2. [Gymnasium simülasyon ortamını kullanma](2-Gym/README.md)

## Teşekkürler

“Pekiştirmeli Öğrenmeye Giriş” başlıklı metni ♥️ ile kaleme alan [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->