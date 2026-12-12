# Oluşturulan R ders HTML dosyalarını güçlendirme

Depoya kaydedilmiş `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
ve `lesson_12.html` Bootstrap 3.3.5 ve jQuery UI 1.11.4 sürümlerini içerir (1–2. dersler) veya
1.13.2 (4, 11–12. dersler). Bunlar yerel ve hedefe yönelik tedarikçi yamalarıdır;
üst kaynak kütüphane yükseltmesi değildir. Mevcut lisans bildirimleri korunur.

Bunlara bitişik `.Rmd` dosyalarından herhangi birini şu araçla işledikten sonra: `rmarkdown::render`, şu komutları çalıştırın:
depo kök dizininden (Node.js 18 veya üstü):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Komut, betikte listelenen beş açık yolu işler. Satır sonlarını,
ders içeriğini, stilleri, gezinmeyi ve gömülü kaynak indirme
verisini korur. Tekrar uygulandığında değişiklik yapmaz. Yazmadan önce
her girdiyi doğrular, beklenmeyen Bootstrap kodunu veya eksik/yinelenen UI yama kalıplarını reddeder
ve değişmiş bir tedarikçi paketini sessizce atlamak yerine başarısızlıkla çıkar.
Oluşturma araçları bu paketleri değiştirdiğinde, beklenen hash değerini veya yama
kalıplarını güncellemeden önce yeni kodu inceleyin. Bootstrap SHA-256 parmak izi,
CRLF satır sonları LF'ye dönüştürüldükten sonra kontrol edilir; böylece hem oluşturma hem de checkout satır sonlarıyla çalışır.

## Yerel yama politikası

- UI sekmeleri ters eğik çizgileri **önce** kaçış karakteriyle korur, ardından noktalama işaretlerini korur. Eski UI radyo gruplaması
  DOM adlarını seçicilere yerleştirmek yerine doğrudan karşılaştırır
  ve mevcut form içi ve form dışı kapsamı korur.
- Bootstrap alert, carousel, collapse, dropdown, modal ve tab hedefleri,
  HTML işleyebilen jQuery dize oluşturma işlemi yerine yalnızca seçiciyle arama kullanır.
  Sekmeler mevcut DOM/jQuery hedeflerini kabul etmeye devam eder.
- Tooltip/popover viewport'ları ve affix hedefleri, dizeleri seçici olarak ele alırken
  DOM, jQuery ve varsayılan window hedeflerini korur. Viewport geri çağrıları
  özgün bağlam ve argümanla bir kez çalışmaya devam eder; dize sonuçları için de
  yalnızca seçiciyle arama kullanılır.
- Eski UI konumlandırması, dize türündeki `of` hedeflerini seçici olarak ele alır ve
  gömülü UI'ın daha yeni sürümüyle eşleşir. Her iki UI sürümü de
  dize türündeki `within` kapsayıcıları için yalnızca seçiciyle arama kullanırken öğe, pencere ve belge
  kapsayıcılarını korur. Eski konumlandırma, pencere/belge
  kapsayıcıları için sıfır ofset kullanarak bu nesnelerde yalnızca öğelere yönelik bir jQuery `offset()` çağrısından kaçınır.
- Tooltip başlıkları ve popover başlıkları/içeriği **yalnızca metindir**, şu değerler de dahil:
  DOM özniteliklerinden veya geri çağrılardan gelen değerler; `html: true` veya `data-html="true"`
  sağlansa bile. İşaretleme olduğu gibi görüntülenir. Bootstrap'in varsayılan tooltip/popover
  şablon oluşturma işlemi korunur; özel şablonlar güvenilir kod olarak kalır.

Bunlar, eksik kaçış karakteri kullanımına ilişkin yedi ve Bootstrap DOM işlemlerine
ilişkin otuz yüksek önem dereceli bulgunun yanı sıra viewport, affix ve eski
konumlandırmayla ilgili on iki orta önem dereceli bulguya yönelik çok katmanlı savunma değişiklikleridir. Bunlarla yakından ilişkili `within`
kapsayıcı işleme de güçlendirilmiştir. Bu statik sayfalarda saldırganın kontrol ettiği
herhangi bir girdi yolu doğrulanmamıştır. Modern UI'ın zaten korumalı olan `of` işleme davranışı ve
yalnızca parça tanımlayıcısıyla konum gezintisi değiştirilmemiştir; bunlara ait sekiz uyarı,
koruyucu kodu kaldırmak için gerekçe değil, hatalı pozitif gibi görünmektedir. Bu kontrolleri geçmek
CodeQL uyarılarının çözüldüğünü göstermez; bunu ayrıca doğrulamak için
CodeQL'i yeniden çalıştırın. Bu komut hiçbir uyarıyı kapatmaz.

## Doğrulama

Bağımlılık gerektirmeyen Node testleri, gerçek satır içi JavaScript'in sözdizimini denetler,
tedarikçi dışı içeriği Git `HEAD`ile karşılaştırır ve tekrar uygulamayı ve
beklenmeyen girdinin reddedilmesini kontrol eder. Chrome veya Edge yüklüyse ayrıca **gerçek
gömülü tedarikçi betiklerini** başsız Chromium'da çalıştırırlar: tehlikeli dizeler, doğrudan kullanılan
seçici/radyo adları, normal hedef gezinmesi, kayan içindekiler tablosu,
tooltip/popover metin politikası, viewport geri çağrıları, affix seçenekleri, konumlandırma
hedefleri/kapsayıcıları ve kaynak indirme dosya adı/verisi.

Testler standart Windows Chrome/Edge kurulumlarını bulur veya
içindeki yürütülebilir dosya yolunu kullanır: `R_HTML_BROWSER`. Hiçbiri bulunamazsa tarayıcı testleri açıkça atlanır;
atlama, tarayıcı doğrulaması değildir. Tarayıcı test düzenekleri ve yalıtılmış profiller
şu konum altında oluşturulur: `.github\tests` ve daha sonra silinir. Çalıştırıcı,
40 saniye içinde tamamlanmış bir tarayıcı raporu gerektirir ve yalnızca kendi
yalıtılmış profilini kullanan işlemleri sonlandırır; böylece arka plandaki tarayıcı/çökme işleyicisi işlemleri
testin süresiz beklemesine neden olamaz. Bu test paketi R, R Markdown oluşturma veya CodeQL'i
çağırmaz.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->