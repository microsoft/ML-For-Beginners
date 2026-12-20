# Makine öğrenmesi için kümeleme modelleri

Kümeleme, birbirine benzeyen nesneleri bulup bunları küme adı verilen gruplara ayırmayı amaçlayan bir makine öğrenmesi görevidir. Kümelemeyi diğer makine öğrenmesi yaklaşımlarından ayıran şey, işlemlerin otomatik olarak gerçekleşmesidir; hatta bunun denetimli öğrenmenin tam tersi olduğunu söylemek yanlış olmaz.

## Bölgesel konu: Nijeryalı dinleyicilerin müzik zevkine yönelik kümeleme modelleri 🎧

Nijerya'nın çeşitli dinleyici kitlesinin müzik zevkleri de çeşitlidir. Spotify'dan kazınan verileri kullanarak (ilham alarak [bu makaleden](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), Nijerya'da popüler olan bazı müziklere göz atalım. Bu veri kümesinde çeşitli şarkıların “dans edilebilirlik” puanı, “akustiklik” düzeyi, ses yüksekliği, “konuşma içeriği”, popülerliği ve enerjisiyle ilgili veriler bulunuyor. Bu verilerdeki örüntüleri keşfetmek ilginç olacak!

![Bir pikap](../../../translated_images/tr/turntable.f2b86b13c53302dc.webp)

> Fotoğraf: <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> — <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
Bu ders dizisinde, kümeleme tekniklerini kullanarak verileri analiz etmenin yeni yollarını keşfedeceksiniz. Kümeleme, özellikle veri kümenizde etiketler bulunmadığında kullanışlıdır. Etiketler varsa önceki derslerde öğrendiğiniz sınıflandırma teknikleri daha uygun olabilir. Ancak etiketsiz verileri gruplandırmak istediğiniz durumlarda kümeleme, örüntüleri keşfetmek için harika bir yöntemdir.

> Kümeleme modelleriyle çalışmayı öğrenmenize yardımcı olabilecek kullanışlı, az kod gerektiren araçlar var. Bu görev için [Azure ML'yi deneyin](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Dersler

1. [Kümelemeye giriş](1-Visualize/README.md)
2. [K-Means kümeleme](2-K-Means/README.md)

## Katkıda bulunanlar

Bu dersleri 🎶 yazan [Jen Looper](https://www.twitter.com/jenlooper) değerli değerlendirmeleriyle katkıda bulunan [Rishit Dagli](https://twitter.com/rishit_dagli) ve [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

Nijerya'nın [Şarkıları](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) veri kümesi, Spotify'dan kazınan veriler kullanılarak Kaggle'dan alınmıştır.

Bu dersin hazırlanmasına yardımcı olan kullanışlı K-Means örnekleri arasında şu [iris incelemesi](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering)ile şu [giriş not defteri](https://www.kaggle.com/prashant111/k-means-clustering-with-python)ve artık erişilemeyen, Kaggle kullanıcısı ankandash tarafından hazırlanmış varsayımsal bir STK örneği yer alıyor.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->