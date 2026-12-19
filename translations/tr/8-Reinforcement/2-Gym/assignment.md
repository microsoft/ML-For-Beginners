# Mountain Car Eğitimi

[Gymnasium](https://gymnasium.farama.org/) tüm ortamların aynı API'yi, yani aynı yöntemleri sunacağı şekilde tasarlanmıştır `reset`, `step` ve `render`, ayrıca şu soyutlamalar da aynıdır: **eylem uzayı** ve **gözlem uzayı**. Özellikle, `reset()` döndürür `(observation, info)`, `step(action)` döndürür `(observation, reward, terminated, truncated, info)`, görüntüleme ise şu kullanılırken yapılandırılır: `render_mode` çağrılırken `gym.make(...)`. Böylece aynı pekiştirmeli öğrenme algoritmalarını, kodda en az değişiklik yaparak farklı ortamlara uyarlamak mümkün olmalıdır.

## Bir Mountain Car Ortamı

[Mountain Car ortamı](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) bir vadide mahsur kalmış bir araba içerir:

<img src="../../../../translated_images/tr/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Amaç, aşağıdaki eylemlerden birini her adımda gerçekleştirerek vadiden çıkmak ve bayrağı ele geçirmektir:

| Değer | Anlam |
|---|---|
| 0 | Sola doğru hızlan |
| 1 | Hızlanma |
| 2 | Sağa doğru hızlan |

Ancak bu problemin asıl püf noktası, arabanın motorunun dağı tek seferde tırmanacak kadar güçlü olmamasıdır. Bu nedenle başarılı olmanın tek yolu, hız kazanmak için ileri geri gitmektir.

Gözlem uzayı yalnızca iki değerden oluşur:

| No. | Gözlem  | En Az | En Çok |
|-----|--------------|-----|-----|
|  0  | Araba Konumu | -1.2| 0.6 |
|  1  | Araba Hızı | -0.07 | 0.07 |

Mountain Car için ödül sistemi oldukça inceliklidir:

 * Ajan şu kadar ödül alır: `-1` bölüm sona erene kadar her zaman adımında; bu, bayrağa mümkün olan en az adımda ulaşmasını teşvik eder (kayıtlı ödül eşiği `-110`).

Bölüm, araba şu konuma ulaştığında sona erer: `>= 0.5` (`terminated=True`), ya da 200 adımlık zaman sınırına ulaşıldığında (`truncated=True`).
## Talimatlar

Pekiştirmeli öğrenme algoritmamızı Mountain Car problemini çözecek şekilde uyarlayın. Mevcut [notebook.ipynb](notebook.ipynb) koduyla başlayın, yeni ortamı kullanacak şekilde değiştirin, durum ayrıklaştırma işlevlerini değiştirin ve mevcut algoritmanın kodda en az değişiklikle eğitilmesini sağlamaya çalışın. Hiperparametreleri ayarlayarak sonucu iyileştirin.

> **Not**: Algoritmanın yakınsamasını sağlamak için hiperparametrelerin ayarlanması gerekebilir. 
## Değerlendirme Ölçütleri

| Ölçütler | Üstün | Yeterli | Geliştirilmeli |
| -------- | --------- | -------- | ----------------- |
|          | Q-Learning algoritması, CartPole örneğinden kodda en az değişiklik yapılarak başarıyla uyarlanmış ve 200 adımdan kısa sürede bayrağı ele geçirme problemini çözebilir. | İnternetten yeni bir Q-Learning algoritması alınmış ve iyi belgelenmiştir; veya mevcut bir algoritma uyarlanmış ancak istenen sonuçlara ulaşamamıştır | Öğrenci herhangi bir algoritmayı başarıyla uyarlayamamış, ancak çözüme yönelik önemli ilerleme kaydetmiştir (durum ayrıklaştırmasını, Q-Tablosu veri yapısını vb. uyguladı.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->