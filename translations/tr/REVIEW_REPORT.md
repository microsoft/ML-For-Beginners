# Depo sağlığı incelemesi

İnceleme tarihi: **9 Aralık 2026**. İlk durum: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Sonraki düzeltmeler ve aday doğrulamaları aşağıda açıklanan, ayrı ayrı tanımlanmış dallarda yapıldı; bu inceleme **değildir** her öğreticinin düzeltme sonrası tek ve temiz bir sertifikasyonu.

İnceleme şu yönergeleri izledi: `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`ve `TROUBLESHOOTING.md`. Seyrek ödeme alma, oluşturulan `translations/` ve `translated_images/`dosyalarını dışarıda bıraktı. Düzeltmeler yalnızca İngilizce kaynakları hedefler; oluşturulan müfredat çevirileri Co-op Translator aracılığıyla yeniden eşitlenmelidir. Mevcut yazarlar, teşekkürler, lisanslama ve öğrenci alıştırması yer tutucuları korundu.

## 1. Yönetici özeti

**Genel sağlık: 5/10, geçici.** Bu, istatistiksel bir kalite puanı değil, bakım sorumlusunun değerlendirmesidir. Çalıştırma, teknik doğruluk, bağlantılar, güvenlik doğrulaması ve bakım otomasyonu alanlarının her biri 1/2 puan alıyor: kayda değer iyileştirmeler doğrulandı, ancak bu alanların hiçbiri bütünüyle temizlenmiş değil. Bu puan sürüm onayı olarak yorumlanmamalıdır.

İlk çalıştırma kayıtlarında **51 not defteri bulunuyor: 20'si geçti, 22'si başarısız oldu ve 9'u R kullanılamadığı için engellendi**. 42 Python not defterinin 20'si ilk aşamada tamamlandı; boş alıştırmalar bu ham sayılara dahildir. Hedefli yeniden çalıştırmalar daha sonra onarılmış çözümleri, geri yüklenmiş başlangıç yapısını, gerçek Flask tahminlerini, ONNX çıkarımını, sınav uygulamasını ve Docsify gezinmesini doğruladı. Boş bir başlangıç dosyasının geçmesi yalnızca ayrıştırıcı için bir/çalıştırma dumanı kontrolüdür; dersin tamamlandığı anlamına gelmez.

Odaklı dokuz düzeltme PR'ı açıldı. GitHub daha sonra dokuzunun da birleştirildiğini bildirdi; bu birleştirmeler bu oturumdaki birleştirme komutlarının dışında gerçekleşti. Önceden açık olan 25 PR'ın tümü, başlık koruması uygulanarak incelendi; uzun çalıştırmaları tamamlandıktan sonra çalışma zamanı incelemelerinden ikisi güncellendi. İlk yedi sorun, aşağıda belirlenen çözümleri ve taslak yorumlarıyla hâlâ açık.

### Kalan en önemli 10 risk ve karar

1. **Değerlendirme sızıntısı:** sınıflandırma verileri, özgün kaynakta eğitim/test ayrımından önce yeniden örnekleniyor. #1069 esaslı düzeltmedir; #ile birleştirilmiş Python doğrulaması geçti, ancak yine de bakım sorumlusunun incelemesi gerekiyor.
2. **Diller arası yeterlilik eksik:** dokuz R not defteri ve dokuz Rmd kaynağı çalıştırılmadı/ve işlenmedi. R paketi uyumluluğu ve R tarafından oluşturulan HTML, Python çalıştırmalarından sertifikalandırılamaz.
3. **Eski pekiştirmeli öğrenme API'leri:** #1087'nin Gymnasium çözümü çalışıyor, ancak geçiş hâlâ inceleme gerektiren mevcut bir işlevsel PR. Stokastik bir çalıştırmada ortalama ödül 190.17 oldu; bu, CartPole-v1'in çözüldüğünü kanıtlamadı.
4. **Çözülmemiş güvenlik birikimi:** ilk durumda 26 Dependabot ve 60 kod tarama uyarısı vardı. Seçili ortamlarda yerel olarak yapılan temiz denetimler bu uyarıları kapatmaz veya depo genelinde güvenliği kanıtlamaz.
5. **Oluşturulan R HTML'si:** 57 kod tarama uyarısı, oluşturulan R HTML'sindeki/satıcı içeriğiyle ilgili. Desteklenen bir R araç zinciriyle yeniden oluşturup yeniden tarayın; paketlenmiş/küçültülmüş kitaplıkları elle düzenlemeyin.
6. **Harici veri ön koşulları:** Otel incelemesi çözümleri, ayrıca edinilen Kaggle veri kümesini ve türetilmiş dosyaları gerektiriyor. Kimlik doğrulama, lisanslama veya veri kümesi indirme ön koşulu atlanmadı.
7. **ARIMA anlambilimi:** saatlik/tensör uyumluluğu düzeltildi, ancak README ufuk/eksen düzeltmeleri #1072'de ayrı bir inceleme kararı olarak duruyor. Ek hedef tablosunu #1065.
8. **Kalan bağlantı borcu:** 29 benzersiz harici hedef başlangıçta 404/410 döndürdü ve 32'si doğrulanamadı. Kullanımdan kaldırılmış on bir R sınav uç noktası değiştirildi, ancak tüm bağlantı taraması tek bir nihai birleşik revizyonda yeniden çalıştırılmadı.
9. **Otomatik geçitler eksik:** mevcut derleme iş akışları her PR'da tüm Python/ve R çözümlerini, veri kümesi ön koşullarını ve bağlantıları yeterlilik testinden geçirmiyor. Depo otomatik birleştirmesi devre dışı; bu ayar aşılmadı.
10. **Sürüm kökeni hâlâ şablon yapıtlarını kullanıyor:** SLSA çıktı bağlantısı düzeltildi, ancak iş akışı hâlâ yer tutucu yapıtlar oluşturuyor. Bakım sorumlusu gerçek sürüm bileşenlerini seçmeli veya kullanılmayan şablonu kaldırmalı.

### Ortam ve kapsam

| Alan | Ölçülen sonuç |
|---|---|
| Python | Yalıtılmış Python 3.11.14 ortamı; kaynak, geçici kopyalarda çalıştırıldı |
| Test edilen temel yığın | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Test edilen diğer çalışma zamanları | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / kapsayıcı | `Rscript` kullanılamıyor; Docker'ın Linux altyapısı kullanılamıyor. R 4.x veya devcontainer derlemesi yapıldığı iddia edilmiyor |
| Sınav bütünlüğü | 52 İngilizce sınav kimliği, 156 soru, her soru için tam olarak bir yanıt anahtarı |
| Bağlantı envanteri | 1.409 çıkarılmış bağlantı örneği; 570 benzersiz harici URL: 509 başarılı, 29 HTTP 404/410, 32 engellenmiş/doğrulanmamış; gerçekten eksik dört dahili hedef |
| Docsify | 4.13.1 sürümü işlendi; kök kenar çubuğunda 19 bağlantı vardı; regression-tools ders gezinmesi, 15 kenar çubuğu bağlantısı ve 9 sınav kimliğiyle işlendi/10 |
| İçerik incelemesi | Hatalar, API'ler, değerlendirme sırası, tahmin semantiği ve sınavlar için hedefli teknik inceleme yapıldı; her düzyazı ifadesinin, grafiğin veya yazar atfının kapsamlı bağımsız doğrulaması yapılmadı |

Bağımlılık/Envanter; Python yardımcılarını ve not defteri hücrelerini, Python gereksinim bildirimini, her iki npm bildirimini/kilit dosyalarını ve R kitaplık bildirimlerini kapsar. Aşağıdaki sayılar ve kullanımdan kaldırılmış API'ler, bildirilen her bağımlılığın ayrı ayrı sabitlendiği veya test edildiği varsayımından daha güvenilirdir.

## 2. Ders bazında sonuçlar

Tablo, çalıştırılmış bir çözüm ile alıştırmalar içeren bir başlangıç dosyasını birbirinden ayırır. **R engellendi** R not defterinin ve karşılık gelen Rmd'nin yeterlilik testinden geçmediği anlamına gelir. **N/A** bu derste karşılık gelen bir not defteri olmadığı anlamına gelir; düzyazının bağımsız olarak doğrulandığı anlamına gelmez.

Bozuk bağlantı sütunu, özgün anlık görüntüde ilgili ders ağacında 404/410 döndüren benzersiz harici hedefleri sayar. Sıfır olması engellenmiş istekleri, yumuşak 404 içeriğini, genel sınav ana sayfası bağlantılarını veya eksik dahili hedefleri dışlamaz. Değerlendirilen 26 İngilizce ders README sınav çiftinin tümü düzeltildi ve canlı başlıklarla karşılaştırılarak denetlendi: #1097.

| Ders | Çalıştırmalar (Python/R) | Doğruluk sorunları / Sınırlar | Güncelliğini yitirmiş API'ler | Bozuk bağlantılar, başlangıç durumu | Eylem |
|---|---|---|---|---:|---|
| 1. Makine öğrenmesine giriş | N/A / N/A | Üç sınav kavramının daha dar ifade edilmesi gerekiyordu; tüm makine öğrenmesinin beyni simüle ettiğine dair bir iddia yoktu | Hedefli düzyazı incelemesinde doğrulanmış sorun yok | 0 | #1104, İngilizce dört sınav metnini değiştiriyor |
| 2. Makine öğrenmesinin tarihçesi | N/A / N/A | Hedefli bir teknik kusur saptanmadı; tarihsel iddiaların kaynakları kapsamlı biçimde yeniden araştırılmadı | N/A | 0 | Sınav bağlantıları düzeltildi; içerik incelemesi takibi sürdürülsün |
| 3. Adalet | N/A / N/A | Sorumlu yapay zekâ kaynaklarının değiştirilmesi bağımsız olarak sonuçlandı | Kullanımdan kaldırılmış kaynak hedefleri | 0 | #1046 incelendi; otomatik birleştirme depo politikası tarafından reddedildi |
| 4. Makine öğrenmesi teknikleri | N/A / N/A | Hedefli bir kusur saptanmadı; tam doğruluk sertifikasyonu değildir | N/A | 0 | Sınav bağlantıları düzeltildi |
| 5. Regresyon araçları | Çözüm geçti; geri yüklenen başlangıç dosyası duman testi de geçti / R engellendi | Boş başlangıç dosyası kopyalanmış bir çözüm değil, alıştırma olarak kalmalı | Python çözümünü engelleyen sorun yok | 1 | #1096 birleştirildi; R doğrulaması hâlâ gerekli |
| 6. Regresyon verileri | Python başlangıç dosyası/çözümü geçti / R engellendi | Yeni çalıştırma kusuru saptanmadı | Engelleyici Python API'si bulunmadı | 0 | Çözüm çıktısı ile başlangıç düzeyindeki alıştırma arasındaki ayrımı koruyun |
| 7. Doğrusal / polinom regresyonu | Python geçti / R engellendi | Önerilen değişiklik #1057, logaritmik dönüşüm bölümüne işaret ediyor | Model API'si değil, kaynak bağlantısı | 3 | Satır içi polinom bağlantı noktası önerisi paylaşıldı; #1048, çeşitli R bağlantılarını/ve görselleri kapsıyor |
| 8. Lojistik regresyon | Python geçti / R engellendi | Yeni çalıştırma kusuru saptanmadı | Kaldırılmış pandas belge hedefinin, doğru biçimde eşleştirilmiş bir alternatifle değiştirilmesi gerekiyor | 1 | Model semantiğini koruyun; R ve/bağlantı yeterlilik testini tamamlayın |
| 9. UFO web uygulaması | Çözüm geçti; başlangıç dosyası duman testi geçti / N/A | Gerçek tahmin/özellik sırası testleri doğrulama/ve kurulum düzeltmelerinden sonra geçti; doğruluk iddiası yok | Değiştirilmemiş eğitim not defterinde uyarılar sürüyor | 0 | #1096 ve #1100 birleştirildi |
| 10. Sınıflandırmaya giriş | Çözüm geçti; aday düzeltmeleriyle de yeniden çalıştırıldı / R engellendi | SMOTE, özgün veriler bölündükten sonra uygulanmalı; eski dengelenmiş CSV yeniden oluşturulmalı | Yalnızca sözdizimi değil, değerlendirme sırası düzeltmesi | 2 | #1069 incelendi; birleştirilmiş Python çözümünün dört çalıştırması geçti |
| 11. İlk sınıflandırıcılar | Başlangıç durumu başarısız oldu; aday çözüm geçti / R engellendi | Kullanımdan kaldırılmış bağımsız değişkeni kaldırırken açık OvR niyetini koruyun | Kaldırıldı `multi_class` | 3 | #1070 + #1069'un birleşik çalıştırması geçti; bağımsız PR başlığı CI'ı değil |
| 12. Daha fazla sınıflandırıcı | Çözüm geçti; adayla yeniden çalıştırma da geçti / R engellendi | Sınıflandırma verilerindeki/değerlendirme sırası sorununu devralıyor | Ayrı bir engelleyici API saptanmadı | 2 | #1069; R ve kaynak bağlantılarının yeterlilik testinden geçirilmesi gerekiyor |
| 13. Uygulamalı sınıflandırma | Çözüm geçti; yerel ve tarayıcı ONNX çıkarımı geçti / N/A | Aynı veri sızıntısı kaygısı; çıkarım duman testi doğruluk doğrulaması değildir | Mevcut tarayıcı CDN çalışma zamanı da modeli yükledi | 0 | #1069 incelendi; soya sosu vektörü `japanese` her iki çalışma zamanında da üretildi |
| 14. Kümelemeyi görselleştirme | Başlangıç durumu başarısız oldu; onarılmış tam çözüm geçti / R engellendi | Korelasyonu sayısal özelliklerle sınırlandırın | `corr` karma türler; seaborn `FacetGrid(size=...)` | 3 | #1098 birleştirildi; sayısal/grafik değişmezleri geçti |
| 15. K-ortalama | Başlangıç durumu başarısız oldu; onarılmış tam çözüm geçti / R engellendi | Test eden not defteri sürekli bir hedefi yanlış biçimde sınıflandırıyor; kasıtlı olarak yeniden tasarlanmadı | Konumsal seaborn `lineplot`; düzyazı hücresi Python olarak işaretlenmiş | 2 | #1098 birleştirildi; dirsek/küme kontrolleri geçti; test eden için modelleme kararı gerekiyor |
| 16. NLP'ye giriş | N/A / N/A | Python paketlerinin yanı sıra NLTK kaynaklarının da yüklenmesi gerekir | Derlem/kaynak ön koşulları | 0 | Paket kurulumunu derlem kurulumuyla karıştırmayın |
| 17. NLP görevleri | N/A / N/A | Yalnızca düzyazı örnekleri için hedefli çalıştırma iddiası yok | Kullanımdan kaldırılmış harici derlem/kaynak hedefi | 1 | Kaynak alternatifini belirleyin |
| 18. Çeviri / duygu analizi | Başlangıç durumunda yerel metin yoktu; ön koşullar sağlandıktan sonra altı çözüm hücresinin tümü geçti / N/A | Kamu malı kitap + `punkt_tab` gerekiyor; çeviri hizmetinin alternatifi hız sınırlamasına takıldı | Kaldırıldı `TextBlob.translate()` düzyazıda | 0 | #1071/#1062 incelendi; bağımlılık onayı özel olarak çözümlenmedi |
| 19. Otel yorumları 1 | Başlangıç dosyası duman testi geçti; çözümün ön koşulu eksik / N/A | Kaggle veri kümesi gerekli; tam çözüm yeterlilik testinden geçmedi | Veri engelinin ötesinde API sonucu yok | 0 | #1096 birleştirildi; izin verilen veri kümesini edinin ve yeniden çalıştırın |
| 20. Otel yorumları 2 | Başlangıç dosyası duman testi geçti; üç çözümün ön koşulları eksikti / N/A | Kaynak tarafından/filtrelenmiş otel verileri gerekli; çıktı doğruluğu doğrulanmadı | Veri engelinin ötesinde API sonucu yok | 0 | #1096 birleştirildi; izin verilen veri hazırlığından sonra tüm aşamaları çalıştırın |
| 21. Zaman serilerine giriş | Başlangıç durumu başarısız oldu; onarılmış tam çözüm 46.25 saniyede geçti / N/A | Tam 26.304 satırlık girdinin korunması doğrulandı | Büyük harfli saatlik frekans | 0 | #1101 birleştirildi; tüm yardımcı kopyalar kapsandı |
| 22. ARIMA | Başlangıç durumu başarısız oldu; tam uyumluluk çözümü 581.67 saniyede geçti / N/A | Ufuk/düzyazısı/eksen sorunu ayrı duruyor; bildirilen MAPE çalıştırmaya özeldir | `H` frekans, kaldırıldı `as_matrix` | 0 | #1101 birleştirildi; #1072 incelendi, #1065 değişiklik istedi |
| 23. SVR | Başlangıç durumu başarısız oldu; çözüm 45.81 saniyede geçti / N/A | Çalışan not defteri kasıtlı olarak burada duruyor: `x_train, y_train = None`; bu, tamamlanmış çözümde kusur değildir | Kaldırıldı `as_matrix`, varsayılan saatlik değerler | 0 | #1101 birleştirildi; özellik adı uyarısı sürüyor |
| 24. Q-öğrenme | Başlangıç durumu başarısız oldu; aday çözümlerin ikisi de geçti / N/A | Ana çalışma 78.5 saniye, ödev 156.9 saniye; stokastik süreler ve çıktılar deterministik garantiler değildir | Kaldırıldı `np.float`; README girintisi | 0 | #1088, nihai tam çalıştırma kanıtlarıyla incelendi |
| 25. Gym | Başlangıç durumu başarısız oldu; tam aday çözüm 1,207.9 saniyede geçti / N/A | 100.000 eğitim bölümü; ortalama değerlendirme ödülü 190.17/100 bölüm; görevin çözüldüğü iddiası değil | Gym'den Gymnasium'a; reset/step/render API'leri | 1 | #1087 incelendi; birleştirin #1082; masaüstü kullanıcı arayüzü denetlenmedi |
| 26. Gerçek dünya uygulamaları | N/A / N/A | Hedefli bir teknik kusur saptanmadı | Kullanımdan kaldırılmış dağıtım/segmentasyon kaynakları | 2 | Sınav bağlantıları düzeltildi; kaynak düzenleme sürüyor |
| Ek hata ayıklama sonsözü | N/A / N/A | Tanımlı bir İngilizce sınav çifti yok; ilgisiz değerlendirme kimlikleri uydurmayın veya yeniden kullanmayın | N/A | 0 | Müfredat sorumlusu, değerlendirmeye tabi bir ders mi yoksa değerlendirilmemiş bir sonsöz mü olacağına karar vermeli |
| Ek: PyTorch temelleri | Tam not defteri 18,6 sn'de başarıyla çalıştı / N/A | Çalıştırma, pedagojik içeriğin tamamının/onaylandığı anlamına gelmez | Test edilen PyTorch API'lerinde engelleyici sorun yok | Kök envanterine bakın | 26 klasik makine öğrenmesi değerlendirmesinden ayrı tutun |

27 dersin tüm/son söz README dosyalarında ödev/meydan okuma/incelemesi veya bilgi kontrolü işaretleri vardı. Bu yapısal kontrol, her alıştırmanın niteliğini ya da eksiksizliğini kanıtlamaz. Kök gezinme bölümü 25 numaralı ders ve iki son söz listelerken depo, değerlendirilen 26 dersten söz ediyor; yazar katkılarını değiştirmeden veya değerlendirme uydurmadan bu sunumu netleştirin.

### Uygulama kontrolleri

Flask onarımı, geçici bir veri ağacında gerçek çözüm not defterinden eğitilmiş bir modeli kullanan on odaklı test içeriyor. Testler geçerli/yeniden sıralanmış/ondalık özellikleri, tam kardinaliteyi, eksik/fazladan/yinelenen/sayısal olmayan/sonlu olmayan/aralık dışı girdileri, kapsayıcı sınırları, yabancı bir çalışma dizininden model konumunu, model eksik yönergelerini ve hata ayıklama modu olmadan doğrudan başlatmayı kapsıyor. Eski, izlenen pickle dosyası değiştirilmedi ve taşınabilir bir model olarak sunulmadı.

Uygulanan sınıflandırma ONNX modeli ONNX Runtime 1.32.0 altında yüklendi ve `thai` şekilli float32 sıfır vektörü duman testi girdisi için `(1, 380)`döndürdü. Gerçek tarayıcı uygulaması ayrıca CDN çalışma zamanını yükledi/model: soya sosu seçildiğinde `japanese`üretildi; özellik 327 ayarlanmış yerel çıkarımla eşleşti. Boş seçim beklenen doğrulama mesajını verdi ve yakalanan çıkarım hatası olmadı. Bunlar yükleme/girdi/çıktı ve kullanıcı arayüzü duman testleridir; doğruluğu veya tüm girdi bileşimlerini doğrulamaz.

## 3. Sorunların önceliklendirilmesi

Açık olan yedi sorunun tümü `gh issue list --state open --limit 500` ve yapılandırılmış alanlarla alındı. Yedisi de ilgili özgün temel sürümde geçerlidir; hiçbiri eski olduğu gerekçesiyle sessizce kapatılmadı veya aday bir PR mevcut diye düzeltilmiş olarak etiketlenmedi.

Aşağıdaki yorumlar taslaktır, sorunlara gönderilmiş yorumlar değildir. Etiketler öneridir; uygulanmış oldukları iddia edilmiyor. Bu herkese açık sorun yorumlarında güvenlik açığı bilgisine yer verilmemelidir.

| # | Başlık | Kategori | Yeniden oluşturma / durumu | Önerilen eylem |
|---|---|---|---|---|
| #1084 | Ödev veri kümesi bağlantısı çalışmıyor (Poetic license / Emily Dickinson) | Bozuk bağlantı / veri önkoşulu | Geçerli; PoetryDB yedek uç noktası 446 şiir kaydı döndürdü ve yerel duygu analizi duman testi başarılı oldu | Bağlantı #1085; sorumlu incelemesi, ardından birleştirildiğinde kapatın/doğrulandı |
| #1081 | 8-Pekiştirmeli Öğrenme/2-Gym Güncel Değil | Hata / bağımlılık | Eski API hatası geçerli; #1087 adayı tamamen çalışıyor | Birleştirin #1087/#1082; geçişi otomatik olarak birleştirmeyin |
| #1063 | 7-Zaman Serisi/2-ARIMA Hataları | İçerik / tahmin doğruluğu | Geçerli ufuk/pandas uyumluluğu onarımından bağımsız grafik sorunu | İnceleyin #1072'yi; #1065'e tercih edin; anlamsal düzeltme doğrulanana kadar açık tutun |
| #1061 | textblob'da translate işlevi bulunamadı | Hata / kaldırılan API | Mevcut TextBlob sürümünde geçerli; önerilen değişiklik hız sınırlamasına takıldı | Birleştirin #1071/#1062; bağımlılık kararı gizli kalmalı |
| #1059 | multi_class öğreticide kullanılan, sklearn 1.5'te kullanımdan kaldırıldı | Hata / kaldırılan API | Mevcut çözüm başarısız oldu; açık OvR adayı başarılı oldu | İnceleyin #1070'i #1069'la; #1060 |
| #1056 | Polinom regresyonu örneği bağlantısı güncel değil | Bozuk bağlantı | Geçerli; önerilen yeni sayfa sorunu gideriyor ancak yanlış alt bölüme yönlendiriyor | Şu konumdaki satır içi öneriyi uygulayın: #1057; küçük ve uygun bir dokümantasyon işi, hâlihazırda etkin PR'ı var |
| #1055 | Önce SMOTE uygulanması train_test_split değerlendirmeyi kirletiyor | İçerik / değerlendirme doğruluğu | Geçerli; sentetik örnekler test dağılımına girmemeli | İnceleyin #1069'u; veriyi yeniden oluşturun ve ölçümleri inceleyin; modelleme değişikliği için iyi bir ilk sorun değil |

**Şunun için taslak: #1084:** "Bunu bildirdiğiniz için teşekkürler. Ödevin derlem bağlantısının değiştirilmesi gerekiyor. Önerilen PoetryDB uç noktasını #1085'te kontrol ettim: JSON, başlıkları ve şiir dizelerini sunuyor ve kaydedilen dosyadaki/TextBlob duygu analizi örneği çalışıyor. Lütfen bu odaklı değişikliği inceleyin; ödev güncellemesi birleştirilip doğrulanana kadar bu sorun açık kalmalı."

**Şunun için taslak: #1081:** "Mevcut bağımlılıklarla doğrulandı. Tam #1087 çözümü, başsız ortamda 100.000 eğitim bölümü ve GIF çıktısı da dahil olmak üzere Gymnasium ile çalışıyor. Bu, çalıştırılabilirliği doğrular; görevin çözülme puanını veya masaüstü görüntülemeyi değil. Çakışan #1082 değişikliğini birleştirin ve geçiş incelenip birleştirildikten sonra bu sorunu kapatın."

**Şunun için taslak: #1063:** "Doğrulandı. Uyumluluk onarımları #1101'de README'deki tahmin hedefi ve grafik anlambilimini tek başına çözmüyor. #1072 bu kaygıları ele alıyor; #1065 ise üç adımlı bir ufuk için fazladan bir hedef ekliyor. Ufukları 1 ve 3 olarak doğrulayın ve bunu kapatmadan önce README ile çözümün tutarlı olmasını sağlayın."

**Şunun için taslak: #1061:** "Doğrulandı: mevcut TextBlob artık translate(). #sunmuyor. 1071 ayrı bir çeviri bağımlılığı önerirken #1062 eski çağrıyı çalıştırılamaz hâle getiriyor. İnceleme sırasında canlı hizmet isteği hız sınırına takıldı; bu nedenle tamamen nitelikli olduğu bildirilmiyor. Bunu kapatmadan önce desteklenen, isteğe bağlı bir hizmet yaklaşımı belirleyin."

**Şunun için taslak: #1059:** "Mevcut scikit-learn ortamında doğrulandı. Şunlar #1070 ve değerlendirme sırasına ilişkin ayrı düzeltme #1069 birlikte uygulandığında dört Python sınıflandırma çözümünün tümü çalışıyor. Bu, birleştirilmiş yama kanıtıdır; bağımsız PR başlığı CI sonucu değildir. Eski birincil çağrıyı korumak yerine açık OneVsRestClassifier değişikliğini inceleyin."

**Şunun için taslak: #1056:** "Doğrulandı. Önerilen değiştirme sayfası #1057'de mevcut, ancak ilgili bölüm polinom örnekleri yerine logaritmik dönüşümü seçiyor. Satır içi öneri artık çalışır durumdaki polinom-regresyon-örnekleri bölümünü gösteriyor. Lütfen bu odaklı düzeltmeyi uygulayın ve oluşturulan çevirilerin İngilizce kaynaktan yeniden eşitlenmesini sağlayın."

**Şunun için taslak: #1055:** "Doğrulandı. Yeniden örneklemeden sonra bölme yapmak değerlendirme dağılımını bozar. #1069, yeniden örneklemeyi eğitim verisine taşıyor; dört Python çözüm not defterinin tümü bunu ve #1070'i birlikte kullanarak çalışıyor. Daha önce dengelenmiş bir çıktıyı yeniden kullanmak yerine özgün, dengesiz temizlenmiş CSV'yi yeniden oluşturun ve bu sorunu kapatmadan önce ayrılmış test kümesi ölçümlerini inceleyin."

## 4. Çekme isteği incelemesi

Özgün envanterde `gh pr list --state open --limit 200`kullanılmıştı. Mevcut 25 PR'ın tümü kapsam, başlık revizyonu, kontroller, CLA, çakışmalar,/birleştirme durumu, oluşturulan çeviriler ve yaş bakımından incelendi. İncelemeler yalnızca PR'ın incelenen başlıkta hâlâ açık olduğu doğrulandıktan sonra gönderildi; yanlış polinom bağlantısına GitHub'da gerçek bir satır içi öneri eklendi.

Aşağıdaki CI sütununda, alınan anlık görüntüde GitHub'ın bildirdiği kontroller yer alıyor. CLA veya CodeQL kontrolünün başarılı olması, not defterinin çalıştırıldığı anlamına gelmez. Özgün birleştirme meta verilerinde birleştirilebilir olduğu, ancak/inceleme gerektiği için engellendiği belirtilmişti; sonraki liste yanıtlarında bazen `UNKNOWN`döndü; bu, çakışmanın veya inceleme engelinin ortadan kalktığının kanıtı değildir.

Yaş ve etkin olmama süresi, incelemeler gönderilmeden önce kaydedilen oluşturulma/ve güncellenme zamanları kullanılarak 9 Aralık 2026'ya kadar UTC takvim günleri cinsinden hesaplanmıştır. Bunlar geçen saat ölçümleri değildir ve geçerli bir düzeltmenin otomatik olarak kapatılması için gerekçe oluşturmaz.

<!-- PR_TABLE -->

| # | Başlık | Yaş / etkin olunmayan gün | CI anlık görüntüsü | Risk | Karar / gerçek inceleme |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] 1-QLearning'deki np.float kullanımını ve girinti hatasını düzelt | 8 / 8 | lisans/cla: SUCCESS | İşlevsel ders değişikliği | Adayın tamamı başarılı oldu; insan incelemesi; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] 2-Gym dersini eski Gym'den Gymnasium'a taşı | 8 / 8 | lisans/cla: SUCCESS | İşlevsel geçiş; öğrenme deterministik değil | Adayın tamamı başarılı oldu; #1082 ile birleştir; insan incelemesi; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] pandas 3'te saatlik veri yüklemesini düzelt | 8 / 8 | lisans/cla: SUCCESS | Kısmi uyumluluk kapsamı | Kapatılması önerilir; yerine birleştirilen #1101; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | NLP duygu analizi ödevi için indirilebilir şiir derlemesini geri getir | 13 / 13 | lisans/cla: SUCCESS | Küçük veri kaynağı dokümantasyonu değişikliği | Uç nokta/yerel duygu analizi kontrol edildi; sorumlu kararı; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Kümeleme README kodunu güncelle | 19 / 19 | lisans/cla: SUCCESS | İş akışı kapsamı karma; geçersiz not defteri | Değişiklikler istendi; ayırın/ve geçerliliğini yitiren değişiklikleri kaldırın; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Gym örneklerini Gymnasium'a taşı | 31 / 18 | lisans/cla: QUEUED | Çakışan işlevsel geçiş | Şununla birleştir: #1087; ayrı başlık çalıştırılmadı; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | chore(i18n): çevirileri en son kaynak değişiklikleriyle eşitle | 33 / 32 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; lisans/cla: QUEUED; CodeQL: SUCCESS | Oluşturulan çeviriler; düzenleme kapsamı dışında | Çeviri sorumlusu incelemesi; otomatik birleştirme yok; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] ARIMA tahmin hedeflerini ve grafik eksenlerini düzelt | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; lisans/cla: SUCCESS | Tahmin doğruluğu | Önerilen ufuk/grafik doğrulaması; insan incelemesi; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Kaldırılan TextBlob çeviri API'sini değiştir | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; lisans/cla: SUCCESS | Yeni hizmet/bağımlılık; çalışma zamanı hız sınırı | Önerilen değişiklikler; gizli bağımlılık kararı bekleniyor; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Kullanımdan kaldırılan LogisticRegression parametresini değiştir multi_class parametre | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; lisans/cla: SUCCESS | Kaldırılan API; OvR anlambilimini koru | Birleştirilmiş Python çalıştırmaları başarılı; insan incelemesi; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] SMOTE'u yalnızca eğitim ve test verilerini ayırdıktan sonra uygula | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; lisans/cla: SUCCESS | Değerlendirme sızıntısı / ölçümler | Birleştirilmiş Python çalıştırmaları başarılı; insan/incelemesi; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | ARIMA dersi çıktı tablosunu ve grafiğini düzelt | 33 / 33 | lisans/cla: SUCCESS | Dördüncü hedef yanlış | Değişiklikler istendi; tercih edin #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] 3-Translation-Sentiment içindeki TextBlob translate örneğini düzelt | 35 / 33 | lisans/cla: SUCCESS | Alıştırma çalıştırılamaz durumda | Desteklenen yaklaşımı şununla birleştir: #1071; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Düzeltme: multi_class parametre kullanım dışı hatası | 38 / 32 | lisans/cla: SUCCESS | Eski ana çağrı hâlâ mevcut | Değişiklikler istendi; tercih edin #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Bozuk polinom regresyonu örnekleri bağlantısını düzelt (#1056) | 41 / 33 | lisans/cla: SUCCESS | Yanlış alt bölüm hedefi | Değişiklikler istendi; satır içi değiştirme önerisi gönderildi; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | lisans/cla: QUEUED | Entegre edilmemiş, ilgisiz kök proje | Kapatılması veya kapsamı ayrı bir öneriye dönüştürülmesi önerilir; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Geçerli JSON yapısını geri yükleyerek boş not defterini düzelt (#1010) | 62 / 33 | lisans/cla: QUEUED | Çalışılmış çözüm, öğrenici alıştırmasının yerini alıyor | Kapatılması önerilir; yerine şu geçti: #1096; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] R çözüm not defterlerindeki bozuk görsel yollarını ve bağlantıları düzelt | 63 / 33 | lisans/cla: SUCCESS | R kaynaklarındaki dokümantasyon bağlantıları | Yeniden tabanlama önerildi; R oluşturması kullanılamıyor; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | STAT 501 Polinom Regresyonu Örnekleri bağlantısını güncel sayfaya yönlendir | 72 / 33 | lisans/cla: SUCCESS | Oluşturulan çeviriler; yanlış alt bölüm | Değişiklikler istendi; İngilizce düzeltmeyi birleştirin; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Kullanım dışı Microsoft Responsible AI bağlantısını değiştir | 72 / 26 | lisans/cla: SUCCESS | Önemsiz kaynak bağlantısı değişikliği | Korumalı otomatik birleştirme reddedildi; sorumlu kararı; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | kullanımdan kaldırılmış pandas kullanımını as_matrix düzelt | 88 / 33 | lisans/cla: SUCCESS | Kısmi/yinelenen yardımcı işlev değişikliği | Kapatılması önerilir; yerine şu geçti: #1101; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] README'ye GitHub Codespaces hızlı başlangıç kılavuzu ve müfredat izleri yol haritası ekle | 88 / 33 | lisans/cla: BAŞARILI | Önemli kurulum/yol haritası eklemesi | Önerilen ayrım/gereksinimlerin netleştirilmesi; sorumlu incelemesi; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | düzeltme(belgeler): 2-Regression tools not defterindeki metin biçimlendirmesini güncelle | 90 / 33 | lisans/cla: SIRADA | Başlangıç örneği yerine uygulamalı örnek | Kapatılması önerilir; yerini şu aldı: #1096; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Değiştir as_matrix() ile to_numpy() diziler için | 121 / 33 | lisans/cla: BAŞARILI | Merkezi yardımcı işlev değişikliğinin yinelenmesi | Kapatılması önerilir; yerini şu aldı: #1101; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Değiştir as_matrix() ile to_numpy() geriye dönük uyumluluk için | 121 / 33 | lisans/cla: BAŞARILI | Yalnızca tek yerel yardımcı işlev | Kapatılması önerilir; yerini şu aldı: #1101; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Birleştirme işlemleri

Tek birleştirme girişimi, kapsamı ve değiştirme hedefleri kontrol edildikten sonra `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`koruma altına alındı. Bu depo için otomatik birleştirme etkin olmadığından GitHub isteği reddetti. Ardından hemen birleştirme, alternatif birleştirme API'si, zorla gönderim veya korumayı atlama işlemi yapılmadı.

Bu oturumda büyük sürüm geçişi, iş akışı değişikliği, oluşturulmuş çeviri PR'ı veya önemli modelleme değişikliği otomatik olarak birleştirilmedi. GitHub daha sonra yeni açılan düzeltme PR'larının birleştirildiğini bildirdi; bu harici birleştirme işlemleri bu incelemeye atfedilmeden, mevcut durumları aşağıda listelenmiştir.

## 5. Güvenlik bulguları ve sınırlamalar

Hassas tarayıcı kayıtları ve uygulanabilirlik araştırmaları özel oturum yapıtlarında tutuldu. Güvenlik açığı ayrıntıları herkese açık sorunlarda paylaşılmadı. MSRC odaklı özel triyaj taslağı **değildir** gönderilmiş bir güvenlik bildirimi ve tarayıcı bulgularının istismar edilebilir güvenlik açıkları olarak doğrulandığı iddiasında bulunmaz.

Başlangıç durumunda **26 açık Dependabot uyarısı** (3 kritik, 8 yüksek, 13 orta, 2 düşük), **60 açık kod tarama uyarısı** (43 yüksek, 17 orta), ayrıca alınan API yanıtında gizli bilgi tarama uyarısı kaydı yoktu. Farklı tarayıcıların sayıları çakışır ve birbirinden ayrı istismar edilebilir güvenlik açıklarının sayısı olarak toplanmamalıdır. Gizli bilgi tarama yanıtının boş olması, geçmişte hiçbir gizli bilginin bulunmadığını kanıtlamaz.

| Önem derecesi | Alan | Bulgu / kanıt durumu | Düzeltme veya sonraki işlem | PR |
|---|---|---|---|---|
| KRİTİK / YÜKSEK / ORTA / DÜŞÜK, tarayıcı tarafından atandı | Bağımlılık uyarıları | Başlangıçta 26 uyarı; depo genelindeki etkilenme ve kapatılma durumu belirlenmedi | Birleştirilen bağımlılık grafiğini yeniden tara; manifestlere özgü kalan uyarıları özel olarak triyaj et | #1102, her depo bağımlılığını değil, sınav grafiğini değiştiriyor |
| YÜKSEK / ORTA, tarayıcı tarafından atandı | Kod tarama | Başlangıçta 60 uyarı; 57'si oluşturulan R HTML içeriğiyle ilgili/satıcı içeriği | Desteklenen bir R araç zinciriyle yeniden oluşturup tekrar tara; ilk taraf kayıtlarının kalanlarını özel olarak değerlendir | Toplu olarak göz ardı etme veya küçültülmüş kitaplığa elle yama uygulama yok |
| Bağımlılık denetimi bulgusu; istismar iddiası değil | Sınavın npm grafiği | İlk denetim: 41 bulgu; yeni kilitlenmiş grafik: bildirilen bulgu yok | Temiz kurulum, derleme, lint, odaklı testler ve kapsamlı tarayıcı taraması başarılı oldu | #1102 |
| DÜŞÜK düzeyde sağlamlaştırma | Mevcut iş akışı belirteci kapsamları | Kilitleme/SLSA derlemesinde açıkça belirtilmiş asgari kapsamlar yoktu | Sorun kilitleme işi yalnızca sorun yazma izniyle sınırlandırıldı; derlemenin varsayılanı salt okunur yapıldı; mevcut provenans kapsamları korundu | #1103 |
| DÜŞÜK doğruluk / bütünlük | Provenans iş akışı çıktısı | Özet adımı, iş çıktısını kullanan adımın beklediğinden farklı bir anahtar üretti | Üretilen `digests` anahtarı bağla ve gerçek dosya karmalarını doğrula | #1103; gerçek sürüm yapıtlarının ne olacağına hâlâ karar verilmesi gerekiyor |
| Sağlamlaştırma; uzaktan istismar saptanmadı | Yerel Flask öğreticisi | Girdi/kurulum/hata ayıklama davranışı kırılgandı; yalnızca güvenilir yerel model yüklemesi gözlemlendi | Adlandırılmış, sonlu/aralıkları denetlenmiş özellikler, açık hatalar, belirleyici model yolu ve hata ayıklama dışı başlangıç | #1100 |
| Doğrulanmamış uygulanabilirlik | İsteğe bağlı, yalnızca doğrulama amaçlı bağımlılık | Geçmişteki bir güvenlik bildiriminin açık uçlu sürüm aralığı ek bir uyarıya yol açtı; sonraki sürümlerin kötü amaçlı olduğu belirlenmedi | Uyarı bastırılmadan ekleme kaldırıldı; geri yüklenen ortam denetimi sıfır sonuç verdi; özel takip sürdürüldü | Bu inceleme kapsamında söz konusu deneyden yeni bir bağımlılık eklenmedi |
| Doğrulanmamış | Kök PDF araçları | Kök npm denetimi, yapılandırılmış ve doğrudan kayıt defteri denemelerinin ikisinde de "must provide string spec" hatasıyla başarısız oldu | Onar/denetimi yeniden üret/araç zinciri grafiğini ayrı olarak; temiz sonuç değil | Bakım sorumlusu takibi |

İncelenen mevcut beş iş akışının tümü, eylemler için zaten commit-SHA başvuruları kullanıyordu. Sınırlı kaynak incelemesinde, `pull_request_target` kullanımı veya güvenilmeyen olay ifadelerinin kabuk komutlarına doğrudan yerleştirilmesi tespit edilmedi. Bu, gelecekteki iş akışı değişiklikleri veya üçüncü taraf eylemlerinin iç işleyişi için kapsamlı güvence değildir.

Yalıtılmış ortamın nihai `pip-audit` raporları bilinen güvenlik açığı olmadığını gösteriyor **isteğe bağlı, yalnızca doğrulama amaçlı bağımlılık kaldırıldıktan sonra**. Önceki çalıştırmanın güvenli olduğunu kanıtlamaz, yapıt provenansını belirlemez, öğrencilerin olası tüm kurulumlarını denetlemez veya GitHub uyarılarının triyajının yerini tutmaz. Güvenilmeyen bağımlılıklarla yeni çalışmalar yapmadan önce atılabilir doğrulama ortamlarını yeniden oluşturun.

### Güvenlik incelemesi özet biçimi

Aşağıdaki doğrulanmış sağlamlaştırma gözlemi düşük önem derecesindedir; yeni ortaya konmuş istismar edilebilir bir güvenlik açığı değildir. Yalnızca tarayıcı kayıtları, bu kaynak düzeyindeki gözlemden ayrı tutulmuştur.

| # | Önem derecesi | Dosya | Satırlar | Güvenlik açığı | Güven düzeyi |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ DÜŞÜK | `.github/workflows/lock.yml` | 10-11, kapsamı düzeltildi | Açık asgari belirteç kapsamı eksikti; düzeltildi | 10/Yapılandırma gözlemi için 10 |

Bakım sorumlusu inceleme sırasında "Tüm sorunları düzelt" seçeneğini belirledi. Yukarıda belirtilen kapsamlı düzeltmeler uygulandı; çözüme kavuşmamış tarayıcı uygulanabilirliği, R'nin yeniden oluşturulması ve ortam yeterliliği, düzeltilmiş güvenlik açıkları gibi gösterilmek yerine açıkça çözümlenmemiş olarak bırakıldı.

## 6. Açılan düzeltme PR'ları

Her düzeltme ayrı bir dal kullanıyor/tema ve depodaki eksiksiz çeviri PR şablonunu N/A bağlamıyla koruyor. İngilizce sınav kaynağı `quiz-app/src/assets/translations/en.json` altında kök dizinde oluşturulmuş bir çeviri değildir. İngilizce dışındaki sınav kaynak dosyaları düzenlenmedi.

Aşağıdaki durumlar canlı anlık görüntülerdir; gelecekteki durumlar için taahhüt değildir. Kanıtların tamamı ve kalan sınırlamalar her PR'ın gövdesinde yer alır; rapor, depodaki sonraki her değişiklik bu incelemenin parçasıymış gibi sessizce ele alınmak yerine güncellenmelidir.

<!-- FIX_PR_TABLE -->

| PR | Tema | Canlı durum | Doğrulama |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Geçerli, boş dört başlangıç not defterini geri yükle | BİRLEŞTİRİLDİ | Dört nbformat/bağlantı/nbconvert duman testleri |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | İngilizce README'deki 26 sınav çiftini bağla | BİRLEŞTİRİLDİ | 52 canlı başlık/kimliği; yalnızca tam içerik izin listesi |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Kümeleme pandas/seaborn uyumluluğu | BİRLEŞTİRİLDİ | İki eksiksiz çözüm ve grafik/küme değişmezleri |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | İngilizce R kaynaklarındaki eski sınav bağlantılarını düzelt | BİRLEŞTİRİLDİ | 14 dosya / 22 değiştirme; 11 canlı uç nokta başlığı |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask tahmin girdileri ve yerel kurulum | BİRLEŞTİRİLDİ | Gerçek modelle 10 regresyon testi |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Zaman serisi yardımcı işlevi/yükleyici uyumluluğu | BİRLEŞTİRİLDİ | Beş yardımcı işlev, üç odaklı test, üç eksiksiz çözüm |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Sınav Vue/çalışma zamanı/derleme uyumu | BİRLEŞTİRİLDİ | Temiz kurulum, denetim, testler/lint/derleme ve kapsamlı DOM taraması |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | İş akışı kapsamları ve provenans çıktısı | BİRLEŞTİRİLDİ | Gerçek Bash karma işlem hattı ve YAML/sabitleme değişmezleri |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Giriş düzeyinde İngilizce sınav doğruluğu | BİRLEŞTİRİLDİ | Yalnızca dört dize; sınav bütünlüğü/lint/derleme |

Temel sonuç kontrolleri:

- Sıfır baytlık dört başlangıç dosyası geçerli, boş 4. biçim not defterlerine dönüştürüldü. Dördü de nbformat ve nbconvert duman testlerini geçti; alıştırmalara tamamlanmış çözümler veya harici veri kümeleri kopyalanmadı.
- Değerlendirilen İngilizce README sınav uç noktalarının 52'sinin tümü HTTP 200 döndürdü **ve beklenen sınav H1'ini**, yalnızca SPA yedeğini değil. R kaynağı takip çalışmasında 14 dosyada 22 değiştirme yapıldı ve birbirinden farklı 11 uç nokta başlığının tümü kontrol edildi; R'nin çalıştırıldığı iddia edilmedi.
- Sayısal korelasyon, modern seaborn ve hücre türü düzeltmelerinin ardından her iki kümeleme çözümü de çalıştırıldı. Artmayan on dirsek değeri ve üç kümeye eksiksiz atama doğrulandı.
- Beş zaman serisi yükleyici/yardımcı işlevi, birden fazla ufuk da dahil olmak üzere saatlik değerleri ve tensör değişmezlerini aynen korudu. Üç eksiksiz çözüm başarılı oldu; mevcut özellik adı/kovaryans/uyarı filtresi sınırlamaları #1101.
- not edildi. Son sınav üretim DOM taramasında 52 İngilizce sınavın tümü, 156 doğru yanıt tıklaması, 52 yanlış yanıt geri bildirim kontrolü, yedi yerel ayarın her birinde bir sınav, rota sıfırlamaları, doğrudan Fransızca yerel ayar başlatması, devralınan anahtarlarla yerel ayar yedeği ve bilinmeyen rota oluşturma tamamlandı. Alt dizin dağıtımı da doğru yönlendiriciyle Fransızca içeriği görüntüledi/önek.
- Daha sonraki dört dizelik sınav doğruluğu düzeltmesi bütünlük testlerini, lint'i ve derlemeyi geçti. Önceki 52 sınavlık tarayıcı taramasının, sonraki bu ifade değişikliklerinden sonra yapılmış olduğu yanlış biçimde öne sürülmemelidir.

## 7. İnsan bakım sorumlularının kararları ve takip işlemleri

Bu incelemede sorunlar sessizce kapatılmadı, diğer katkıda bulunanların dalları silinmedi, yazarlık/veya lisanslama değiştirilmedi, oluşturulmuş çeviriler elle düzenlenmedi. Kalan maddeler gerçek doğrulama/ve sahiplik sınırlamalarıdır; eksik bir ön koşulun mutlaka kod kusuru olduğu iddiası değildir.

Bir sonraki yeterlilik değerlendirmesi, incelenmiş düzeltmeler birleştirildikten sonra tek bir birleşik revizyon kullanılarak yapılmalıdır. Farklı dallar, ortamlar, veri kümeleri ve yürütme ilkelerinde gerçekleştirilen çalışmaları toplayıp yeni bir tamamen başarılı sonuç çıkarmayın.

| Karar / çalışma | Gerekli sonuç |
|---|---|
| Sınıflandırma modellemesi | İncele #1069/#1070'i birlikte değerlendir, dengesiz kaynak CSV'yi yeniden oluştur, Python ve R'yi yeniden çalıştır ve elde tutulmuş verilerdeki ölçütleri değerlendir |
| ARIMA anlambilimi | İncele #1072'yi #1101 sonrasında değerlendir; 1/ve 3 ufuklarını ve grafikleri test et; yanlış ek hedef alternatifini yalnızca anlaşmaya varıldıktan sonra kapat |
| Pekiştirmeli öğrenme geçişi | Birleştir #1087/#1082'yi, masaüstü görüntülemesini incele, belirleyici olmayan öğrenme performansını belgele; #1088'i ayrıca değerlendir |
| Çeviri alıştırması | Desteklenen isteğe bağlı bir hizmet/özel bağımlılık incelemesi ve hız sınırı işleme sonrasında bağımlılık seç; birleştir #1071/#1062 |
| R araç zinciri | R 4.x, CRAN paketleri ve bir R Jupyter çekirdeği sağla; dokuz R not defterini çalıştır ve dokuz Rmd kaynağının tümünü oluştur |
| Oluşturulmuş R HTML | Yeniden oluşturup tara; tarayıcı uygulanabilirliği kanıtlarını özel olarak sakla |
| Otel veri kümeleri | Koşulları kapsamında veriyi edin, gerekli filtrelenmiş dosyaları oluştur, ardından otel incelemesinin tüm aşamalarını çalıştır |
| Eksik dahili/kaynak bağlantıları | İncele #1048'i, #1057'nin satır içi düzeltmesini uygula ve ekte listelenen kalan harici kaynakları derle |
| Değerlendirme yapısı | Hata ayıklamanın değerlendirmeye tabi olup olmadığına karar ver; numaralandırılmış 25 ders + sonsöz ile 26 değerlendirmelik sunumu uzlaştır; yerelleştirilmiş sınav kaynağını bilinçli olarak eşitle |
| Sürüm/PDF araçları | SLSA yer tutucu öznelerini gerçek yapıtlarla değiştir veya kullanılmayan şablonu kaldır; kök PDF derlemesini/denetimini yeniden üretmeden desteklendiğini iddia etme |
| Birleştirme ilkesi | Mevcut yasağı koru veya deponun olağan ilkesi aracılığıyla otomatik birleştirmeyi açıkça etkinleştir; bunu asla atlama |
| İçerik eksiksizliği | Bağımsız grafik/metni/yazarlığını/ve Python-R kullanılabilirliği incelemesini tamamla; yapısal işaretleyici taramaları ve yürütme, her açıklamanın doğruluğunu belgelemez |

### Önerilen CI; uygulanmadı veya birleştirilmedi

Ayrı bir PR öner/üzerinde haftalık yeterlilik iş akışı `pull_request` ve haftalık zamanlama; varsayılan salt okunur izinlerle, SHA sabitlemeli eylemlerle, sınırlandırılmış eşzamanlılıkla/zaman aşımları ve yüklenen hata kanıtlarıyla. Sınavın temiz kurulumunu çalıştırmalı/testleri/lint'i/derlemeyi, oluşturulmuş varlık kontrollerini, bağlantı kontrollerini, nbconvert aracılığıyla tamamlanmış Python çözümlerini ve R not defterlerini/yapılandırılmış bir R 4.x işinde Rmd'yi çalıştırmalıdır.

Başlangıç yer tutucularını tamamlanmış çözümlerden ayrı sınıflandırın. Harici veri kümesi gereksinimlerini açıkça belirtin ve izin verilen önbelleğe alınmış test verilerini veya özel veri etkin işlerini kullanın; başarısız kod hücrelerini atlayarak, uyarıları genel olarak bastırarak veya sessizce farklı bir veri kümesi kullanarak asla başarılı görünen bir sonuç üretmeyin. Kimlik bilgilerini ve erişim kısıtlamalı veri kümelerini fork PR yürütmelerinin dışında tutun. Bu kapsayıcı iş akışı yalnızca bir öneridir; #1103, önerilen bu yeni denetim kapısını değil, mevcut iki iş akışını düzenliyor.

## Kanıt ve bağımlılık eki

Makine tarafından okunabilir kanıtlar özel oturum yapıtlarında saklanır: başlangıç envanteri, 51 not defteri sonucunun tümü/zamanlamalar/kayıtlar, çıkarılan bağlantı sonuçları, son tarayıcı sonuçları, aday PR çalıştırmaları, iş akışı karma kontrolleri, bağımlılık sürümleri/güncelliğini yitirmiş sonuçlar ve yayımlanan inceleme kimlikleri. Ham güvenlik uyarısı JSON'u, özel danışma notları ve indirilen külliyat verileri **değildir** bu raporla birlikte işlenir.

Aşağıdaki oluşturulmuş bölümlerde hassas olmayan yürütme/bağımlılık/ve bağlantı kanıtları yalnızca gösterilir. Engellenmiş veya başarısız bir kontrol, başarı izlenimi veren bir özetle değiştirilmek yerine kasıtlı olarak korunur.

<!-- GENERATED_EVIDENCE -->

### A. Bağımlılık envanteri ve sürüm kararları

Aşağıdaki Python içe aktarımları, uygun olduğunda dağıtımlarla eşleştirilmiştir. Standart kitaplık ve depoya özgü modüller ayrı tutulmuştur; sözcüksel bir içe aktarma envanteri, dinamik olarak yüklenebilecek tüm bağımlılıkları bulamaz. Yüklü sürümler, taahhüt edilmiş evrensel bir kilit dosyasını değil, yalıtılmış inceleme ortamını tanımlar.

Makine tarafından okunabilir [bağımlılık envanteri](../../REVIEW_DEPENDENCIES.json) kaynak başına içe aktarma eşleştirmelerini/R paketi eşleştirmelerini, her iki npm kilit dosyasındaki tüm girdileri (kayıt defteri kimlik bilgileri olmadan/URL'lerini)doğrudan manifestleri, gereksinimleri ve yalıtılmış doğrulama ortamını içerir. Kilit dosyalarının SHA-256 değerleri, bu envanteri incelenen dosyalara bağlar.

| İçe aktarılan kök | Dağıtım / yüklü sürüm | Kaynak dosyalar |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Python standard library | 1 |
| `collections` | Python standard library | 5 |
| `common` | repository-local module | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Python standard library | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Python standard library | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Python standard library | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Python standard library | 2 |
| `random` | Python standard library | 8 |
| `rlboard` | repository-local module | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Python standard library | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Python standard library | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Python standard library | 4 |
| `zipfile` | Python standard library | 4 |

Kapsamda bulunan izlenen tek Python gereksinim dosyası `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, sürüm kısıtlaması içermiyor. Diğer dersler,/eksiksiz ve ortak bir kilit dosyası yerine yönergelerdeki içe aktarma bildirimlerine dayanıyor.

**R doğrudan paket envanteri:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Sürümler/ve güncellik durumları R olmadan doğrulanmadı; bu meta paketlerin yüklediği geçişli paketler burada ayrıca sürüm kısıtlamasına tabi değil.

| npm bildirimi | Doğrudan bağımlılık | Belirtilen aralık |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Hem kök dizin hem de quiz kilit dosyaları envantere alındı. Kök dizindeki PDF bildirimi docsify-to-pdf 0.0.5 sürümünü belirtiyor; kayıt defteri de 0.0.5 sürümünü en son sürüm olarak bildirdi. Ancak bu, geçişli bağımlılık grafiğinin veya PDF çalıştırmanın güvenli olduğunu göstermez. Denetim başarısızlığı hâlâ çözümlenmedi.

| npm outdated tarafından bildirilen quiz bağımlılığı | Güncel | İstenen | Kayıt defterindeki en son sürüm |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/compiler 3.6 RC ve Vue I18n 12 alpha sürümleri benimsenmedi. Router 5 ve ESLint 10, ek büyük sürüm adayıdır; bunlar sessizce yükseltilmedi ve Router 4 / ESLint 9 doğrulamasıyla test edilmiş gibi sunulmadı. Mevcut tüm belirtilen sürüm aralıkları karşılandı. Güncel olmadığı bildirilen tek yüklü Python paketi mpmath 1.3.0 idi; SymPy 1.4.1 sürümünü gerektiriyor, `mpmath>=1.1.0,<1.4`bu nedenle düşünmeden yükseltmek bu kısıtlamayı ihlal eder.

**Kullanımdan kaldırılmış/arayüzlerin kaldırılmış hâllerinin yeniden üretildiği durumlar:** sklearn `multi_class`; pandas saatlik `H` ve `as_matrix`; NumPy `np.float`; karma tür `corr`; seaborn `FacetGrid(size=...)` ve konumsal `lineplot`; TextBlob `translate`; eski Gym reset/step/render sözleşmeleri. İncelenen İngilizce zaman serisi kaynaklarında `mean_squared_error(squared=...)` çağrısı bulunmadığından, varsayıma dayalı bir değiştirme yapılmadı.

**Tarayıcı/CDN bağımlılıkları:** Çalışma zamanında Docsify 4.13.1 gözlemlendi. Yemek türü HTML dosyası ONNX Runtime Web 1.9.0'a başvuruyor. Gerçek tarayıcı uygulaması bu çalışma zamanını/ve modeli yükledi, boş seçimi reddetti ve yerel ONNX çıkarımıyla eşleşecek şekilde japanese sonucunu döndürdü. Bu duman testleri tüm bileşimleri, doğruluğu, CDN bütünlüğünü veya gelecekteki tarayıcı sürümleriyle uyumluluğu kanıtlamaz.

### B. Özgün not defteri çalıştırma dökümü

Bunlar, bağımsız düzeltmelerden sonra yenilenmiş toplamlar değil, özgün temel sonuçlardır. Süreler her not defterinin ayrı süreçteki ölçümleridir; toplanarak toplam duvar saati süresi elde edilemez.

| Not defteri | Temel sonuç | Saniye |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | başarısız | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | R kullanılamadığı için engellendi | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | başarılı | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | başarılı | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | R kullanılamadığı için engellendi | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | başarılı | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | başarılı | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | R kullanılamadığı için engellendi | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | başarılı | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | başarılı | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | R kullanılamadığı için engellendi | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | başarılı | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | başarısız | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | başarılı | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | başarılı | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | R kullanılamadığı için engellendi | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | başarılı | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | başarılı | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | R kullanılamadığı için engellendi | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | başarısız | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | başarılı | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | R kullanılamadığı için engellendi | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | başarılı | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | başarılı | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | başarılı | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | başarılı | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | R kullanılamadığı için engellendi | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | başarısız | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | başarılı | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | R kullanılamadığı için engellendi | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | başarısız | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | başarısız | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | başarısız | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | başarısız | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | başarısız | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | başarısız | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | başarısız | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | başarısız | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | başarısız | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | başarısız | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | başarılı | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | başarısız | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | başarılı | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | başarısız | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | başarısız | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | başarısız | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | başarısız | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | başarısız | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | başarısız | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | başarısız | 41.7 |
| `PyTorch_Fundamentals.ipynb` | başarılı | 18.6 |

Dokuz Rmd kaynağı da envantere alındı ancak işlenmedi. Ham hatalar, uyarılar ve çalıştırılmış kopyalar gizli tutuluyor. Bazı özgün not defterleri uyarıları kendi içinde bastırıyor; bu nedenle uyarı yakalama eksiksiz değil. Windows/Jupyter olay döngüsü bildirimleri ve ölümcül olmayan model uyarıları, kullanımdan kaldırma sorunlarının başarıyla giderildiği şeklinde etiketlenmedi.

### C. 404 döndüren harici hedefler/Temel durumda 410

HTTP durumu anlık bir görüntüdür; kalıcı olarak kullanımdan kaldırıldığını kanıtlamaz. Bilinen hatalı hedefleri önerilen öğrenme bağlantıları gibi sunmamak için URL'ler kod biçiminde gösterilmiştir. Kullanımdan kaldırılmış on bir R quiz hedefi #1099'da değiştirildi; temel durumdaki diğer hedeflerin seçilip/yeniden doğrulanması gerekiyor.

| Durum | Özgün hedef |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Eksik dört dahili başvurudan ikisi, R notebook'undaki regresyon görseli yollarıydı (`../images/slope.png`, `../images/calculation.png`) ve eksik olan `https://` R notebook ve Rmd'deki janitor URL'sinde #1048 bunları ve önceki derslere ait ilgili yolları kapsıyor; bu kayıt, zaten birleştirilmiş olarak değerlendirilmedi.

### D. Yeniden üretilebilir komut aileleri ve sınırlamalar

Saklanan oturum betikleri, tam bağımsız değişkenleri ve geçici kopyaların hazırlanışını kaydeder. Aşağıdakiler komut aileleridir; her isteğe bağlı çağrının başarıyla tamamlandığı iddiası değildir.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Yukarıdaki quiz komutları yeni graf üzerinde başarıyla çalıştı; üretim varlığı testi iki kez başarıyla geçti. Belgelenen `/ml-test/` base-path derlemesi ve tarayıcı rotası da başarıyla geçti. Eski, dondurulmuş PR-1089 proxy test düzeneği Vite için genel bir test değildir ve yeni uygulamada başarılı olmuş gibi sunulmadı.

Aday sınıflandırması/Pekiştirme çalıştırmalarında geçici kopyalar kullanıldı. Paylaşılan doğrulama ortamını değiştirmemek için kurulum komutları kapsam dışında bırakıldı; kurulum ve içe aktarma adımlarını bir arada içeren/hücrelerdeki içe aktarmalar korundu. Eğitim döngüleri kısaltılmadı. Başlangıçta atlanan içe aktarmadan kaynaklanan Gym hatası ve kısa bütçeli Q-learning zaman aşımı, test düzeneğinin/bütçesiyle ilgili sorunlardı; son tam çalıştırmaların sonuçları ayrıca kaydedilmiştir, silinmemiştir.

Duygu analizi çözümü, yerel kamu malı Project Gutenberg 1342 kitabı hazırlanıp NLTK `punkt_tab` kaynağı yüklendikten sonra altı hücrenin tamamında başarıyla çalıştı. Bu yerel test verisi depoya eklenmedi ve hız sınırına takılan harici çeviri hizmeti isteğinden farklıdır.

Kök dizindeki npm denetimi başarısız oldu; R çıktısı/çekirdek çalıştırmaları, kapsayıcı derlemesi, otel yorumlarına ilişkin çözümlerin tamamı ve düzeltme sonrası tüm içeriği kapsayan tek bir yeniden çalıştırma henüz tamamlanmadı. Bu eksikler, genel olarak her şeyin başarılı olduğunu veya tüm güvenlik sorunlarının giderildiğini söylemeye engel oluyor.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->