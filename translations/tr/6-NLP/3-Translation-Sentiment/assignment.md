# Şiirsel özgürlük

## Yönergeler

Bir duygu puanının şiirin tonunu ne kadar iyi yansıttığını incelemek için [PoetryDB'deki Emily Dickinson şiirlerini](https://poetrydb.org/author/Emily%20Dickinson) kullanın. Yanıt, her şiirin başlığını ve dizelerini içerir. Bağlantıdaki JSON dosyasını şu adla kaydedin: `dickinson.json` not defterinizin yanına koyun ve Python'ın standart kütüphanesiyle yükleyin:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Bu tek seferlik indirmeden sonra aşağıdaki numaralı adımları çevrimdışı tamamlayabilirsiniz. TextBlob, [ders gereksinimleriyle](../../../../requirements.txt)yüklenmiş olarak şiirleri ek veri indirmeden yerel olarak puanlar.

1. Üç şiir seçin. Puanlamadan önce her birini okuyun ve tonunu olumlu, olumsuz, karma ya da nötr bulup bulmadığınızı kaydedin. Yorumunuzu destekleyen bir dizeden alıntı yapın.
2. Her şiirin dizelerini bir dizge halinde birleştirin ve dersin `TextBlob(text).sentiment` yöntemini kullanarak kutupluluk ve öznellik puanlarını alın. Bu iki puanı başlık ve yorumunuzla birlikte kaydedin.
3. Yorumlarınızı puanlarla karşılaştırın. Hangi sözcükler puanı açıklayabilir? Şiirin anlamı, puanın gözden kaçırdığı bağlama nerede bağlı?

Azure duygu analizine erişiminiz varsa aynı şiirleri gönderip tahmin edilen etiketlerini yorumlarınız ve TextBlob'ın kutupluluk puanlarıyla da karşılaştırabilirsiniz. Bu isteğe bağlı adım şiirleri harici bir hizmete gönderir; bu nedenle yalnızca yayımlanmış bu şiirleri gönderin, kişisel, özel ya da hassas metinleri asla göndermeyin.

## Değerlendirme ölçütleri

| Ölçütler | Üstün                                                                  | Yeterli                                                | Geliştirilmeli        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Bir yazarın örnek çıktısının sağlam bir analizini içeren bir not defteri sunulmuştur | Not defteri tamamlanmamış ya da analiz yapmıyor | Herhangi bir not defteri sunulmamıştır |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->