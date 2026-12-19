# Daha Gerçekçi Bir Dünya

Bizim senaryomuzda Peter neredeyse yorulmadan veya acıkmadan hareket edebiliyordu. Daha gerçekçi bir dünyada zaman zaman oturup dinlenmesi ve ayrıca beslenmesi gerekir. Aşağıdaki kuralları uygulayarak dünyamızı daha gerçekçi hâle getirelim:

1. Peter bir yerden başka bir yere hareket ettiğinde **enerji** kaybeder ve biraz **yorgunluk**.
2. Peter elma yiyerek daha fazla enerji kazanabilir.
3. Peter ağacın altında veya çimenlerin üzerinde dinlenerek yorgunluğunu giderebilir (yani ağaç veya çimen bulunan bir tahta konumuna, başka bir deyişle yeşil alana yürüyerek)
4. Peter'ın kurdu bulup öldürmesi gerekir
5. Kurdu öldürmek için Peter'ın belirli düzeyde enerjiye ve yorgunluğa sahip olması gerekir; aksi takdirde savaşı kaybeder.
## Yönergeler

Çözümünüz için başlangıç noktası olarak orijinal [notebook.ipynb](notebook.ipynb) notebook dosyasını kullanın.

Yukarıdaki ödül işlevini oyunun kurallarına göre değiştirin, oyunu kazanmak için en iyi stratejiyi öğrenmek üzere pekiştirmeli öğrenme algoritmasını çalıştırın ve kazanılan ve kaybedilen oyun sayısı bakımından rastgele yürüyüşün sonuçlarıyla algoritmanızın sonuçlarını karşılaştırın.

> **Not**: Yeni dünyanızda durum daha karmaşıktır ve insanın konumuna ek olarak yorgunluk ve enerji düzeylerini de içerir. Durumu bir demet olarak göstermeyi seçebilirsiniz: (Board,energy,fatigue)veya durum için bir sınıf tanımlayabilirsiniz (bunu şundan türetmek de isteyebilirsiniz: `Board`)hatta orijinal `Board` sınıfını da değiştirebilirsiniz [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Çözümünüzde, rastgele yürüyüş stratejisinden sorumlu kodu tutun ve sonunda algoritmanızın sonuçlarını rastgele yürüyüşün sonuçlarıyla karşılaştırın.

> **Not**: Çalışması için hiperparametreleri, özellikle de epoch sayısını ayarlamanız gerekebilir. Oyunun başarıyla sonuçlanması (kurtla savaşmak) nadir bir olay olduğundan, eğitim süresinin çok daha uzun olmasını bekleyebilirsiniz.
## Değerlendirme Ölçütleri

| Ölçütler | Üstün                                                                                                                                                                                             | Yeterli                                                                                                                                                                                | Geliştirilmeli                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Yeni dünya kurallarının tanımını, Q-Learning algoritmasını ve bazı metinsel açıklamaları içeren bir notebook sunulmuştur. Q-Learning, rastgele yürüyüşe kıyasla sonuçları önemli ölçüde iyileştirebilmektedir. | Notebook sunulmuş, Q-Learning uygulanmış ve sonuçları rastgele yürüyüşe kıyasla iyileştirmiştir, ancak bu iyileşme önemli ölçüde değildir; ya da notebook yetersiz belgelenmiş ve kod iyi yapılandırılmamıştır. | Dünyanın kurallarını yeniden tanımlamak için bir girişimde bulunulmuştur, ancak Q-Learning algoritması çalışmamaktadır veya ödül işlevi tam olarak tanımlanmamıştır. |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->