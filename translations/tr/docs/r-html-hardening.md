# Oluşturulan R dersi HTML dosyalarını sağlamlaştırma

Depoya eklenmiş `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
ve `lesson_12.html` Bootstrap 3.3.5 ve jQuery UI 1.11.4'ü içerir (1–2. dersler) veya
1.13.2 (4, 11–12. dersler). Bunlar yerel ve hedefli satıcı yamalarıdır;
üst akış kitaplıklarını yükseltme değildir. Mevcut lisans bildirimleri korunur.

Bitişik dosyalarından herhangi birini `.Rmd` ile `rmarkdown::render`işledikten sonra şu komutları çalıştırın:
bu komutları depo kök dizininden çalıştırın (Node.js 18 veya üzeri):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Komut, betikte açıkça listelenen beş yolu işler. Şunları korur:
satır sonları, ders içeriği, stiller, gezinme ve gömülü kaynak indirme
veri yükü. Komutun yeniden çalıştırılması hiçbir değişiklik yapmaz. Yazmadan önce tüm girdileri
doğrular; beklenmeyen Bootstrap kodunu veya eksik/yinelenen UI yama kalıplarını reddeder
ve değişmiş bir satıcı paketini sessizce atlamak yerine başarısızlıkla sonlanır.
Oluşturma araçları bu paketleri değiştirdiğinde, beklenen özeti veya yama kalıplarını
güncellemeden önce yeni kodu inceleyin. Bootstrap SHA-256 parmak izi
CRLF'yi LF'ye normalleştirdikten sonra denetlenir; böylece hem oluşturma hem de çalışma kopyası satır sonları desteklenir.

## Yerel yama politikası

- UI sekmeleri ters eğik çizgileri **noktalama işaretlerinden** önce kaçış karakterine dönüştürür. Eski UI radyo gruplaması
  DOM adlarını seçicilere eklemek yerine doğrudan karşılaştırır;
  mevcut form ve formsuz kapsamı korur.
- Bootstrap alert, carousel, collapse, dropdown, modal ve tab hedefleri
  HTML işleyebilen jQuery dizeleri oluşturmak yerine yalnızca seçici kullanan aramalardan yararlanır.
  Sekmeler mevcut DOM/jQuery hedeflerini kabul etmeye devam eder.
- Araç ipucu// popover görüntü alanları ve affix hedefleri, dizeleri seçici olarak ele alırken
  DOM, jQuery ve varsayılan window hedeflerini korur. Görüntü alanı geri çağrıları
  özgün bağlam ve bağımsız değişkenle bir kez çalışmaya devam eder; dize sonuçlarında da
  yalnızca seçici kullanan arama yapılır.
- Eski UI konumlandırması, dize `of` hedeflerini daha yeni paketlenmiş UI sürümüyle uyumlu biçimde seçici olarak ele alır. Her iki UI sürümü de
  öğe, window ve document
  dize `within` kapsayıcılarını korurken, dize kapsayıcılar için yalnızca seçici kullanan aramadan yararlanır.
  kapsayıcılarında. Eski konumlandırma window/document
  kapsayıcıları için sıfır ofset kullanır; bu nesnelerde öğelere özgü bir jQuery `offset()` çağrısından kaçınır.
- Araç ipucu başlıkları ve popover başlıkları/içerikleri **yalnızca metindir**, şu kaynaklardan gelen değerler de dahil:
  DOM öznitelikleri veya geri çağrılar; `html: true` veya `data-html="true"`
  belirtilmiş olsa bile. Biçimlendirme aynen metin olarak gösterilir. Bootstrap'in varsayılan araç ipucu/popover
  şablonu oluşturma yöntemi korunur; özel şablonlara güvenilir kod muamelesi yapılır.

Bunlar, tamamlanmamış kaçış işlemine ilişkin yedi bulguya ve Bootstrap DOM işlemesine ilişkin otuz
yüksek önem dereceli bulguya, ayrıca görüntü alanı, affix ve eski konumlandırmayla ilgili on iki orta önem dereceli
bulguya karşı derinlemesine savunma değişiklikleridir. Yakından ilişkili `within`
kapsayıcı işlemesi de sağlamlaştırılır. Bu statik sayfalarda saldırganın denetimindeki bir girdi yolu
doğrulanmamıştır. Zaten korumalı modern UI `of` işlemesi ve
yalnızca parçaya dayalı konum gezinmesi değiştirilmemiştir; bunlara ilişkin sekiz uyarı, koruyucu kodu kaldırmak için bir gerekçe değil, yanlış pozitif gibi görünmektedir. Bu denetimlerden geçmek
CodeQL uyarılarının çözüldüğünü kanıtlamaz; bunu ayrıca doğrulamak için CodeQL'i yeniden çalıştırın.
Komut hiçbir uyarıyı
göz ardı etmez.

## Doğrulama

Bağımlılık gerektirmeyen Node testleri, satır içi JavaScript'in sözdizimini denetler ve gerçek satır içi JavaScript'i
satıcıya ait olmayan içerikle Git `HEAD`aracılığıyla karşılaştırır; ayrıca komutun tekrarlanmasını ve beklenmeyen girdilerin reddedilmesini denetler.
Chrome veya Edge yüklüyse testler ayrıca **gerçek
gömülü satıcı betiklerini** başsız Chromium'da çalıştırır: tehlikeli dizeler, harfiyen kullanılan
seçici/radyo adları, olağan hedef gezinmesi, kayan içindekiler,
araç ipucu/popover metin politikası, görüntü alanı geri çağrıları, affix seçenekleri, konumlandırma
hedefleri/kapsayıcıları ve kaynak indirme dosya adı/veri yükü.

Testler standart Windows Chrome/ve Edge kurulumlarını bulur veya yürütülebilir dosyanın
yolunu kullanır: `R_HTML_BROWSER`. Hiçbiri bulunamazsa tarayıcı testleri açıkça atlanır;
atlama, tarayıcı doğrulaması yapıldığı anlamına gelmez. Tarayıcı düzenekleri ve yalıtılmış profiller
şu dizin altında `.github\tests` oluşturulur ve sonrasında kaldırılır. Çalıştırıcı, tarayıcı raporunun 40 saniye içinde
tamamlanmasını bekler ve yalnızca yalıtılmış profilini kullanan işlemleri sonlandırır; böylece arka plandaki tarayıcı
çökme işleyicisi/işlemleri testin sonsuza kadar beklemesine neden olamaz. Bu test paketi R'yi, R Markdown oluşturmayı veya
CodeQL'i
çalıştırmaz.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->