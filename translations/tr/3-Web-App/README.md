# ML modelinizi kullanmak için bir web uygulaması oluşturun

Müfredatın bu bölümünde, uygulamalı bir ML konusu ele alınacak: Scikit-learn modelinizi, bir web uygulamasında tahmin yapmak için kullanılabilecek bir dosya olarak kaydetme. Model kaydedildikten sonra, Flask ile oluşturulmuş bir web uygulamasında nasıl kullanacağınızı öğreneceksiniz. Önce UFO gözlemleriyle ilgili bazı verileri kullanarak bir model oluşturacaksınız.! Ardından, bir enlem ve boylam değeriyle birlikte saniye cinsinden bir sayı girerek UFO gördüğünü bildiren ülkeyi tahmin etmenizi sağlayacak bir web uygulaması oluşturacaksınız.

![UFO park yeri](../../../translated_images/tr/ufo.9e787f5161da9d4d.webp)

Fotoğraf: <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> , <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Dersler

1. [Bir Web Uygulaması Oluştur](1-Web-App/README.md)

## Katkıda Bulunanlar

“Bir Web Uygulaması Oluştur” ♥️ ile şu kişi tarafından yazıldı: [Jen Looper](https://twitter.com/jenlooper).

♥️ Sınavlar Rohan Raj tarafından hazırlandı.

Veri kümesi, National UFO Reporting Center'a bildirilen UFO gözlemlerini içerir (NUFORC). İlk olarak şu adreste yayımlandı: [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (arşivlenmiş kopya), ve bu depo onu şu dosya adıyla içeriyor: [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Web uygulamasının mimarisi kısmen şu kişinin çalışmasından esinlenmiştir: [Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->