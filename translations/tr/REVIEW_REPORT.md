# Depo sağlığı incelemesi

İnceleme tarihi: **9 Aralık 2026**. İlk temel durum: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Sonraki düzeltmeler ve aday doğrulamaları aşağıda ayrı ayrı belirtilen dallarda yapıldı; bu, **değil** her öğreticinin düzeltme sonrası tek ve temiz bir sertifikasyonudur.

İncelemede `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`izlendi ve `TROUBLESHOOTING.md`kullanıldı. Seyrek ödeme alma, oluşturulan `translations/` ve `translated_images/`dosyalarını dışarıda bıraktı. Düzeltmeler yalnızca İngilizce kaynakları hedefler; oluşturulan müfredat çevirileri Co-op Translator aracılığıyla yeniden eşitlenmelidir. Mevcut yazarlar, teşekkürler, lisanslama ve öğrenci alıştırması yer tutucuları korundu.

## 1. Yönetici özeti

**Genel sağlık: 5/10, geçici.** Bu, istatistiksel bir kalite puanı değil, bakım sorumlusunun değerlendirmesidir. Yürütme, teknik doğruluk, bağlantılar, güvenlik doğrulaması ve bakım otomasyonunun her biri 1/2 puan alır: önemli iyileştirmeler doğrulandı, ancak bu alanların hiçbiri tamamen aklanmış değil. Puan, sürüm onayı olarak yorumlanmamalıdır.

İlk yürütme kaydında **51 not defteri vardı: 20'si başarılı, 22'si başarısız oldu ve R kullanılamadığı için 9'u engellendi**. 42 Python not defterinden 20'si başlangıçta tamamlandı; boş alıştırmalar bu ham sayımlara dahildir. Hedefli yeniden çalıştırmalar daha sonra onarılmış çözümleri, geri yüklenmiş başlangıç yapısını, gerçek Flask tahminlerini, ONNX çıkarımını, test uygulamasını ve Docsify gezinmesini doğruladı. Başarılı olan boş bir başlangıç dosyası yalnızca ayrıştırıcı için bir/yürütme duman testidir; dersin tamamlandığı anlamına gelmez.

Dokuz odaklı düzeltme PR'ı açıldı. GitHub daha sonra dokuzunun da birleştirildiğini bildirdi; bu birleştirmeler bu oturumdaki birleştirme komutlarının dışında gerçekleşti. Önceden açık olan 25 PR'ın tümü baş korumalı incelemelerden geçti; uzun süren yürütmeleri tamamlandıktan sonra iki çalışma zamanı incelemesi güncellendi. İlk yedi sorun aşağıdaki durumları ve taslak yorumlarıyla hâlâ açık.

### Kalan en önemli 10 risk ve karar

1. **Değerlendirme sızıntısı:** sınıflandırma verileri, ilk kaynakta eğitim/test bölünmesinden önce yeniden örnekleniyor. #1069, esaslı düzeltmedir; #ile birleştirilmiş Python doğrulaması başarılı oldu, ancak hâlâ bakım sorumlusunun incelemesi gerekiyor.
2. **Diller arası yeterlendirmenin eksikliği:** dokuz R not defteri ve dokuz Rmd kaynağı çalıştırılmadı/ve oluşturulmadı. Python çalıştırmalarından R paketi uyumluluğu ve R tarafından oluşturulan HTML sertifikalandırılamaz.
3. **Eski takviyeli öğrenme API'leri:** #1087'nin Gymnasium çözümü çalışıyor, ancak geçiş hâlâ inceleme bekleyen mevcut bir işlevsel PR. Tek bir stokastik çalıştırmada ortalama ödül 190.17 oldu; bu, CartPole-v1'in çözüldüğünü kanıtlamadı.
4. **Çözülmemiş güvenlik birikimi:** temel durumda 26 Dependabot ve 60 kod tarama uyarısı vardı. Seçili ortamlardaki yerel temiz denetimler bu uyarıları kapatmaz veya deponun genel güvenliğini kanıtlamaz.
5. **Oluşturulan R HTML'i:** 57 kod tarama uyarısı, oluşturulan R HTML'indeki/satıcı içeriğiyle ilgilidir. Desteklenen bir R araç zinciriyle yeniden oluşturup tekrar tarayın; paketlenmiş/küçültülmüş kütüphaneleri elle düzenlemeyin.
6. **Harici veri ön koşulları:** otel değerlendirmesi çözümleri, ayrıca edinilen Kaggle veri kümesini ve türetilmiş dosyaları gerektirir. Kimlik doğrulama, lisanslama veya veri kümesi indirme ön koşulları atlanmadı.
7. **ARIMA semantiği:** saatlik/tensör uyumluluğu düzeltildi, ancak README ufuk/eksen düzeltmeleri #1072'de ayrı bir inceleme kararı olarak duruyor. Ek hedef tablosunu #1065.
8. **Kalan bağlantı borcu:** 29 benzersiz harici hedef başlangıçta 404/410 döndürdü ve 32'si doğrulanamadı. Artık kullanılmayan on bir R test uç noktası değiştirildi, ancak tüm bağlantı taraması tek bir son birleşik sürüm üzerinde yeniden çalıştırılmadı.
9. **Otomatik denetimlerin eksikliği:** mevcut derleme iş akışları her PR'da her Python/ve R çözümünü, veri kümesi ön koşulunu ve bağlantıyı doğrulamıyor. Depoda otomatik birleştirme devre dışıdır; bu kısıtlama aşılmadı.
10. **Sürüm kökeni hâlâ şablon yapıtlarını kullanıyor:** SLSA çıktı bağlantısı düzeltildi, ancak iş akışı hâlâ yer tutucu yapıtlar oluşturuyor. Bakım sorumlusu gerçek sürüm öznelerini seçmeli veya kullanılmayan şablonu kaldırmalıdır.

### Ortam ve kapsam

| Alan | Ölçülen sonuç |
|---|---|
| Python | Yalıtılmış Python 3.11.14 ortamı; kaynak, atılabilir kopyalarda çalıştırıldı |
| Test edilen temel yığın | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Test edilen diğer çalışma zamanları | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / konteyner | `Rscript` kullanılamıyor; Docker'ın Linux altyapısı da kullanılamıyor. R 4.x veya devcontainer derlemesi yapıldığı iddia edilmiyor |
| Test bütünlüğü | 52 İngilizce test kimliği, 156 soru, her soru için tam olarak bir yanıt anahtarı |
| Bağlantı envanteri | Çıkarılan 1.409 bağlantı örneği; 570 benzersiz harici URL: 509 başarılı, 29 HTTP 404/410, 32 engellenmiş/doğrulanamadı; gerçekten eksik dört dahili hedef |
| Docsify | 4.13.1 sürümü oluşturuldu; kök kenar çubuğunda 19 bağlantı vardı; regression-tools ders gezinmesi, 15 kenar çubuğu bağlantısı ve 9 test kimliğiyle oluşturuldu/10 |
| İçerik incelemesi | Hatalar, API'ler, değerlendirme sırası, tahmin semantiği ve testler üzerinde hedefli teknik inceleme yapıldı; her düzyazı ifadesinin, grafiğin veya yazar atfının kapsamlı ve bağımsız doğrulaması yapılmadı |

Bağımlılık/içe aktarma envanteri Python yardımcılarını ve not defteri hücrelerini, Python gereksinimleri bildirimini, her iki npm bildirimini/kilit dosyalarını ve R kütüphane bildirimlerini içerir. Aşağıdaki sayılar ve kullanımdan kaldırılmış API'ler, bildirilmiş her bağımlılığın ayrı ayrı sabitlendiğini veya test edildiğini varsaymaktan daha güvenilirdir.

## 2. Ders bazında sonuçlar

Tablo, çalıştırılmış bir çözümle alıştırmalar içeren bir başlangıç dosyasını birbirinden ayırır. **R engellendi** R not defterinin veya ilgili Rmd'nin yeterlendirilemediği anlamına gelir. **Y/Y** bu derste ilgili not defteri bulunmadığı anlamına gelir; düzyazısının bağımsız olarak doğrulandığı anlamına gelmez.

Bozuk bağlantı sütunu, ilgili ders ağacında ilk anlık görüntüde 404/410 döndüren benzersiz harici hedefleri sayar. Sıfır olması; engellenmiş istekleri, yumuşak 404 içeriğini, genel test ana sayfası bağlantılarını veya eksik dahili hedefleri dışlamaz. Değerlendirilen 26 İngilizce ders README test çifti onarıldı ve canlı başlıklarla karşılaştırılarak denetlendi; #1097.

| Ders | Çalıştırmalar (Python/R) | Doğruluk sorunları / Sınırlamalar | Güncelliğini yitirmiş API'ler | Bozuk bağlantılar, temel durum | Eylem |
|---|---|---|---|---:|---|
| 1. ML'ye giriş | Y/Y / Y/Y | Üç test kavramı daha dar ifadeler gerektiriyordu; tüm ML'nin beyni taklit ettiğine dair iddia yok | Hedefli düzyazı incelemesinde kanıtlanmış bir sorun yok | 0 | #1104, dört İngilizce test ifadesini değiştiriyor |
| 2. ML'nin tarihi | Y/Y / Y/Y | Hedefli bir teknik kusur saptanmadı; tarihsel iddialar kaynaklar açısından kapsamlı biçimde yeniden incelenmedi | Y/Y | 0 | Test bağlantıları onarıldı; içerik incelemesi takibi sürdürülmeli |
| 3. Adalet | Y/Y / Y/Y | Sorumlu AI kaynaklarının değiştirilmesi bağımsız olarak çözüldü | Artık kullanılmayan kaynak hedefleri | 0 | #1046 incelendi; depo politikası otomatik birleştirmeyi reddetti |
| 4. ML teknikleri | Y/Y / Y/Y | Hedefli bir kusur saptanmadı; tam doğruluk sertifikasyonu değildir | Y/Y | 0 | Test bağlantıları onarıldı |
| 5. Regresyon araçları | Çözüm başarılı oldu; geri yüklenen başlangıç dosyasının duman testi başarılı oldu / R engellendi | Boş başlangıç dosyası kopyalanmış bir çözüm değil, alıştırma olarak kalmalı | Python çözümünü engelleyen bir sorun yok | 1 | #1096 birleştirildi; R doğrulaması hâlâ gerekli |
| 6. Regresyon verileri | Python başlangıç dosyası/çözümü başarılı oldu / R engellendi | Yeni bir yürütme kusuru saptanmadı | Engelleyici bir Python API'si bulunmadı | 0 | Çözüm çıktısı ile başlangıç düzeyindeki alıştırma ayrımını koruyun |
| 7. Doğrusal / polinom regresyonu | Python başarılı oldu / R engellendi | Önerilen değişiklik #1057, logaritmik dönüşüm bölümüne yönlendiriyor | Model API'si değil, kaynak bağlantısı | 3 | Satır içi polinom bağlantı noktası önerisi gönderildi; #1048 birkaç R bağlantısını/ve görseli kapsıyor |
| 8. Lojistik regresyon | Python başarılı oldu / R engellendi | Yeni bir yürütme kusuru saptanmadı | Kaldırılmış pandas dokümantasyon hedefinin yerine doğru eşleşen bir hedef konmalı | 1 | Model semantiğini koruyun; R ve/bağlantı doğrulamasını tamamlayın |
| 9. UFO web uygulaması | Çözüm başarılı oldu; başlangıç dosyasının duman testi başarılı oldu / Y/Y | Gerçek tahmin/özellik sırası testleri/kurulum düzeltmelerinden sonra başarılı oldu; doğruluk iddiası yok | Değiştirilmemiş eğitim not defterinde uyarılar sürüyor | 0 | #1096 ve #1100 birleştirildi |
| 10. Sınıflandırmaya giriş | Çözüm başarılı oldu; aday düzeltmelerle de yeniden çalıştırıldı / R engellendi | SMOTE, özgün veriler bölündükten sonra uygulanmalı; eski dengelenmiş CSV yeniden oluşturulmalı | Yalnızca sözdizimi değil, değerlendirme sırası düzeltmesi | 2 | #1069 incelendi; birleştirilmiş dört Python çözüm çalıştırması başarılı oldu |
| 11. İlk sınıflandırıcılar | Temel sürüm başarısız oldu; aday çözüm başarılı oldu / R engellendi | Kullanımdan kaldırılmış bağımsız değişkeni kaldırırken açık OvR niyetini koruyun | Kaldırıldı `multi_class` | 3 | #1070 + #1069 ile birleştirilmiş çalıştırma başarılı oldu; bağımsız PR başı CI'si değil |
| 12. Daha fazla sınıflandırıcı | Çözüm başarılı oldu; aday sürümün yeniden çalıştırması başarılı oldu / R engellendi | Sınıflandırma verilerindeki/değerlendirme sırası sorununu devralır | Ayrı bir engelleyici API saptanmadı | 2 | #1069; R ve kaynak bağlantıları hâlâ doğrulanmalı |
| 13. Uygulamalı sınıflandırma | Çözüm başarılı oldu; yerel ve tarayıcı ONNX çıkarımı başarılı oldu / Y/Y | Aynı veri sızıntısı endişesi; çıkarım duman testi doğruluk doğrulaması değildir | Mevcut tarayıcı CDN çalışma zamanı da modeli yükledi | 0 | #1069 incelendi; soya sosu vektörü üretildi `japanese` her iki çalışma zamanında da |
| 14. Kümelemeyi görselleştirme | Temel sürüm başarısız oldu; onarılmış çözümün tamamı başarılı oldu / R engellendi | Korelasyonu sayısal özelliklerle sınırlandırın | `corr` karışık türler; seaborn `FacetGrid(size=...)` | 3 | #1098 birleştirildi; sayısal/grafik değişmezleri testleri başarılı oldu |
| 15. K-means | Temel sürüm başarısız oldu; onarılmış çözümün tamamı başarılı oldu / R engellendi | Test eden not defteri sürekli bir hedefi yanlışlıkla sınıflandırıyor; kasıtlı olarak yeniden tasarlanmadı | Konumsal seaborn `lineplot`; düzyazı hücresi Python olarak işaretlenmiş | 2 | #1098 birleştirildi; dirsek/küme denetimleri başarılı oldu; test eden not defteri için modelleme kararı gerekiyor |
| 16. NLP'ye giriş | Y/Y / Y/Y | Python paketlerinin yanı sıra NLTK kaynakları da yüklenmeli | Derlem/kaynağı ön koşulları | 0 | Paket kurulumunu derlem kurulumu olarak değerlendirmeyin |
| 17. NLP görevleri | Y/Y / Y/Y | Yalnızca düzyazı örnekleri için hedefli yürütme iddiası yok | Kullanımdan kaldırılmış harici derlem/kaynak hedefi | 1 | Kaynak değişikliğini düzenleyin |
| 18. Çeviri / duygu analizi | Temel sürümde yerel metin yoktu; ön koşullar karşılandıktan sonra çözümün altı hücresinin tümü başarılı oldu / Y/Y | Kamu malı kitap + `punkt_tab` gerekliydi; yeni çeviri hizmeti hız sınırlamasına takıldı | Kaldırıldı `TextBlob.translate()` düzyazıda | 0 | #1071/#1062 incelendi; bağımlılık onayı özel olarak çözümlenmemiş durumda |
| 19. Otel değerlendirmeleri 1 | Başlangıç dosyasının duman testi başarılı oldu; çözüm ön koşullar nedeniyle engellendi / Y/Y | Kaggle veri kümesi gerekli; çözümün tamamı yeterlendirilemedi | Veri engelinin ötesinde API hakkında bir sonuca varılamadı | 0 | #1096 birleştirildi; izin verilen veri kümesini edinip yeniden çalıştırın |
| 20. Otel değerlendirmeleri 2 | Başlangıç dosyasının duman testi başarılı oldu; üç çözüm ön koşullar nedeniyle engellendi / Y/Y | Kaynak/filtrelenmiş otel verileri gerekli; çıktı doğruluğu doğrulanmadı | Veri engelinin ötesinde API hakkında bir sonuca varılamadı | 0 | #1096 birleştirildi; izin verilen veri hazırlığından sonra tüm aşamaları çalıştırın |
| 21. Zaman serilerine giriş | Temel sürüm başarısız oldu; onarılmış çözümün tamamı 46.25 saniyede başarılı oldu / Y/Y | Tam 26.304 satırlık girdinin korunduğu doğrulandı | Büyük harfle yazılan saatlik sıklık | 0 | #1101 birleştirildi; tüm yardımcı kopyalar kapsandı |
| 22. ARIMA | Temel sürüm başarısız oldu; uyumluluk çözümünün tamamı 581.67 saniyede başarılı oldu / Y/Y | Tahmin ufku/düzyazı/eksen sorunu ayrı olarak duruyor; bildirilen MAPE çalıştırmaya özeldir | `H` sıklık, kaldırıldı `as_matrix` | 0 | #1101 birleştirildi; #1072 incelendi, #1065 değişiklik talep edildi |
| 23. SVR | Temel sürüm başarısız oldu; çözüm 45.81 saniyede başarılı oldu / Y/Y | Çalışan not defteri bilerek `x_train, y_train = None`noktasında duruyor; tamamlanmamış çözüm kusuru değil | Kaldırıldı `as_matrix`, saatlik varsayılanlar | 0 | #1101 birleştirildi; özellik adı uyarısı sürüyor |
| 24. Q-learning | Temel sürüm başarısız oldu; aday çözümlerin ikisi de başarılı oldu / Y/Y | Ana çalışma 78.5 saniye, ödev 156.9 saniye sürdü; stokastik süreler ve çıktılar deterministik garantiler değildir | Kaldırıldı `np.float`; README girintilemesi | 0 | #1088, son tam çalıştırma kanıtlarıyla incelendi |
| 25. Gym | Temel sürüm başarısız oldu; aday çözümün tamamı 1,207.9 saniyede başarılı oldu / Y/Y | 100.000 eğitim bölümü; ortalama değerlendirme ödülü 190.17/100 bölüm; görevin çözüldüğü iddia edilmiyor | Gym'den Gymnasium'a; reset/step/render API'leri | 1 | #1087 incelendi; 1082 #birleştirilsin; masaüstü kullanıcı arayüzü denetlenmedi |
| 26. Gerçek dünya uygulamaları | Y/Y / Y/Y | Hedefli bir teknik kusur saptanmadı | Kullanımdan kaldırılmış dağıtım/bölütleme kaynakları | 2 | Test bağlantıları onarıldı; kaynak düzenlemesi sürüyor |
| Ek hata ayıklama son sözü | Y/Y / Y/Y | Tanımlı bir İngilizce test çifti yok; ilgisiz değerlendirme kimlikleri uydurmayın veya yeniden kullanmayın | Y/Y | 0 | Müfredat sorumlusu, bunun değerlendirilen bir ders mi yoksa değerlendirilmeyen bir son söz mü olacağına karar vermeli |
| Ek: PyTorch temelleri | Tüm not defteri 18,6 saniyede başarıyla çalıştı / N/A | Çalıştırma, pedagojik içeriğin tamamının/onaylandığı anlamına gelmez | Test edilen PyTorch API’lerinde engelleyici sorun yok | Kök dizindeki envantere bakın | 26 klasik makine öğrenmesi değerlendirmesinden ayrı tutun |

27 dersin tüm/ek README dosyalarında ödev/meydan okuması/incelemesi veya bilgi kontrolü işaretleri vardı. Bu yapısal kontrol, her alıştırmanın niteliğini veya eksiksizliğini kanıtlamaz. Kök dizindeki gezinme bölümünde numaralandırılmış 25 ders ve iki ek içerik listelenirken depo, değerlendirilen 26 dersten söz ediyor; yazar katkılarını değiştirmeden veya değerlendirme uydurmadan bu sunum farkını netleştirin.

### Uygulama kontrolleri

Flask düzeltmesi, gerçek çözüm not defterinden geçici bir veri ağacında eğitilmiş modeli kullanan, odaklı on test içeriyor. Bu testler geçerli/yeniden sıralanmış/ondalıklı özellikleri, tam kardinaliteyi, eksik/fazladan/yinelenen/sayısal olmayan/sonlu olmayan/aralık dışı girdileri, kapsayıcı sınırları, yabancı bir çalışma dizininden model konumunu, model eksikliği yönergesini ve hata ayıklama kapalıyken doğrudan başlatmayı kapsıyor. İzlenen eski pickle dosyası değiştirilmedi veya taşınabilir bir model olarak sunulmadı.

Uygulanan sınıflandırma ONNX modeli ONNX Runtime 1.32.0 altında yüklendi ve şu değeri döndürdü: `thai` 0 `(1, 380)`./şekilli bir float32 sıfır vektörü deneme girdisi için. Gerçek tarayıcı uygulaması da CDN çalışma zamanını yükledi `japanese`; soya sosu seçildiğinde/girdi/çıktı ve kullanıcı arayüzü denemeleri, doğruluk veya tüm girdi birleşimlerinin doğrulanması anlamına gelmez.

## 3. Sorunların önceliklendirilmesi

Açık olan yedi sorunun tümü `gh issue list --state open --limit 500` ve yapılandırılmış alanlarla birlikte alındı. İlgili özgün temel sürümde yedisi de geçerli; hiçbiri sessizce güncelliğini yitirmiş olarak kapatılmadı veya yalnızca aday bir PR bulunduğu için düzeltilmiş olarak etiketlenmedi.

Aşağıdaki yorumlar taslaktır, sorunlara gönderilmiş yorumlar değildir. Etiketler öneridir; uygulanmış oldukları iddia edilmemektedir. Bu herkese açık sorun yorumlarında güvenlik açığı bilgisine yer verilmemelidir.

| # | Başlık | Kategori | Yeniden üretme / durumu | Önerilen eylem |
|---|---|---|---|---|
| #1084 | Ödev veri kümesinin bağlantısı çalışmıyor (Şiirsel lisans / Emily Dickinson) | Bozuk bağlantı / veri ön koşulu | Geçerli; PoetryDB yedek uç noktası 446 şiir kaydı döndürdü ve yerel duygu analizi denemesi başarılı oldu | Bağlantı #1085; sorumlu tarafından incelensin, ardından birleştirilince kapatılsın/doğrulandı |
| #1081 | 8-Güçlendirmeli Öğrenme/2-Gym Güncel Değil | Hata / bağımlılık | Geçerli eski API hatası; #1087 adayı tamamen çalışıyor | Birleştirin #1087/#1082; geçişi otomatik olarak birleştirmeyin |
| #1063 | 7-Zaman Serisi/2-ARIMA Hataları | İçerik / tahmin doğruluğu | Geçerli ufuk/pandas uyumluluğunun onarılmasından bağımsız grafik sorunu | İnceleyin #1072'yi tercih edin #anlamsal düzeltme doğrulanana kadar açık tutun |
| #1061 | textblob'da translate işlevi bulunamadı | Hata / kaldırılmış API | Geçerli TextBlob sürümünde doğrulandı; önerilen değiştirme isteği hız sınırına takıldı | Birleştirin #1071/#1062; bağımlılık kararı özel olarak ele alınmalı |
| #1059 | multi_class öğreticide kullanılan özellik sklearn 1.5'te kullanımdan kaldırıldı | Hata / kaldırılmış API | Mevcut çözüm başarısız oldu; açık OvR adayı başarılı oldu | İnceleyin #1070'i #1069 ile birleştirin; #1060 |
| #1056 | Polinom regresyonu örneğinin bağlantısı güncel değil | Bozuk bağlantı | Geçerli; önerilen yeni sayfa sorunu çözüyor ancak yanlış alt bölüme yönlendiriyor | Şu konumdaki satır içi öneriyi uygulayın: #1057; etkin PR'ı bulunan, küçük ve uygun bir dokümantasyon görevi |
| #1055 | Önce SMOTE uygulamak train_test_split değerlendirmeyi kirletir | İçerik / değerlendirme doğruluğu | Geçerli; sentetik örnekler test dağılımına girmemeli | İnceleyin #1069; verileri yeniden oluşturup ölçümleri inceleyin; modelleme değişikliği için iyi bir ilk sorun değil |

**Şunun için taslak: #1084:** "Bunu bildirdiğiniz için teşekkürler. Ödevin külliyat bağlantısının değiştirilmesi gerekiyor. Şu adreste önerilen PoetryDB uç noktasını kontrol ettim: #1085: JSON, başlıkları ve şiir dizelerini içeriyor; kaydedilen dosyadaki/TextBlob duygu analizi örneği çalışıyor. Lütfen bu odaklı değişikliği inceleyin; ödev güncellemesi birleştirilip doğrulanana kadar bu sorun açık kalmalı."

**Şunun için taslak: #1081:** "Mevcut bağımlılıklarla doğrulandı. Tam #1087 çözümü, başsız ortamda 100.000 eğitim bölümü ve GIF çıktısı dahil Gymnasium ile artık çalışıyor. Bu, çalıştırılabildiğini doğrular; görevin başarıyla çözüldüğünü veya masaüstünde doğru görüntülendiğini değil. Örtüşen değişiklikleri #1082 ile birleştirin ve geçiş incelenip birleştirildikten sonra bu sorunu kapatın."

**Şunun için taslak: #1063:** "Doğrulandı. Uyumluluk düzeltmeleri #1101, README'deki tahmin hedefi ve çizim anlambilimi sorunlarını tek başına çözmüyor. #1072 bu konuları ele alıyor; #1065 ise üç adımlı bir tahmin ufku için fazladan bir hedef ekliyor. Bu sorunu kapatmadan önce 1 ve 3 ufuklarını doğrulayın ve README ile çözümün tutarlı olduğundan emin olun."

**Şunun için taslak: #1061:** "Doğrulandı: Güncel TextBlob artık translate işlevini sunmuyor(). #1071 ayrı bir çeviri bağımlılığı önerirken, #1062 eski çağrıyı çalıştırılamaz hâle getiriyor. İnceleme sırasında canlı değiştirme isteği hız sınırına takıldı; bu nedenle bütünüyle nitelikli olduğu söylenmiyor. Bu sorunu kapatmadan önce desteklenen, isteğe bağlı bir hizmet yaklaşımı belirleyin."

**Şunun için taslak: #1059:** "Mevcut scikit-learn ortamında doğrulandı. Şu değişiklikler #1070 ve ayrı değerlendirme sırası düzeltmesi #1069 birlikte uygulandığında dört Python sınıflandırma çözümünün tümü çalışıyor. Bu, birleşik yama kanıtıdır; ayrı PR başlıklarında CI çalıştırıldığı anlamına gelmez. Eski ana çağrıyı korumak yerine açık OneVsRestClassifier değişikliğini inceleyin."

**Şunun için taslak: #1056:** "Doğrulandı. Önerilen değiştirme sayfası #1057 mevcut, ancak ilgili bölümü polinom örnekleri yerine logaritmik dönüşüme yönlendiriyor. Satır içi öneri artık güncel polinom-regresyonu-örnekleri bölümüne işaret ediyor. Lütfen bu odaklı düzeltmeyi uygulayın ve oluşturulan çevirilerin İngilizce kaynaktan yeniden eşitlenmesini sağlayın."

**Şunun için taslak: #1055:** "Doğrulandı. Yeniden örneklemeden sonra bölme yapmak değerlendirme dağılımını bozar. #1069, yeniden örneklemeyi eğitim verilerine taşıyor; dört Python çözüm not defterinin tümü bununla ve #1070 ile birlikte çalışıyor. Önceden dengelenmiş bir çıktıyı yeniden kullanmak yerine, orijinal dengesiz temizlenmiş CSV'yi yeniden oluşturun ve bu sorunu kapatmadan önce elde edilen ayırma ölçümlerini inceleyin."

## 4. Çekme isteği incelemesi

Özgün envanterde `gh pr list --state open --limit 200`kullanıldı. Mevcut 25 PR'ın tümü kapsam, başlık revizyonu, kontroller, CLA, çakışmalar,/birleştirme durumu, oluşturulan çeviriler ve yaşı açısından incelendi. İncelemeler yalnızca PR'ın incelenen başlıkta hâlâ açık olduğu doğrulandıktan sonra gönderildi; yanlış polinom bağlantısına gerçek bir satır içi GitHub önerisi eklendi.

Aşağıdaki CI sütunu, alınan anlık görüntüde GitHub'ın bildirdiği kontrolleri içeriyor. Başarılı bir CLA veya CodeQL kontrolü, not defterinin çalıştırıldığı anlamına gelmez. Özgün birleştirme üst verileri, birleştirilebilir olduğunu ancak inceleme gerektiği için engellendiğini bildiriyordu;/daha sonraki liste yanıtlarında zaman zaman `UNKNOWN`döndü; bu, çakışmanın veya inceleme engelinin ortadan kalktığını göstermez.

Yaş ve etkin olmama süresi, bu incelemeler gönderilmeden önce kaydedilen oluşturulma/ve güncellenme zamanlarına göre 9 Aralık 2026'ya kadar olan UTC takvim günü farklarıdır. Bunlar geçen saat ölçümleri değildir ve geçerli bir düzeltmeyi otomatik olarak kapatma gerekçesi oluşturmaz.

<!-- PR_TABLE -->

| # | Başlık | Yaş / etkin olunmayan gün | CI anlık görüntüsü | Risk | Karar / gerçek inceleme |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] 1-QLearning'deki np.float kullanımını ve girinti hatasını düzelt | 8 / 8 | lisans/cla: SUCCESS | İşlevsel ders değişikliği | Adayın tamamı başarıyla çalıştı; insan incelemesi; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] 2-Gym dersini eski Gym'den Gymnasium'a taşı | 8 / 8 | lisans/cla: SUCCESS | İşlevsel geçiş; öğrenme deterministik değil | Adayın tamamı başarıyla çalıştı; birleştir #1082 ile; insan incelemesi; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] pandas 3'te saatlik veri yüklemesini düzelt | 8 / 8 | lisans/cla: SUCCESS | Kısmi uyumluluk kapsamı | Kapatılması önerilir; yerine şu birleştirildi: #1101; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | NLP duygu analizi ödevi için indirilebilir şiir külliyatını yeniden kullanıma sun | 13 / 13 | lisans/cla: SUCCESS | Küçük veri kaynağı dokümantasyonu değişikliği | Uç nokta/ve yerel duygu analizi kontrol edildi; sorumlu kararı; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Kümeleme README kodunu güncelle | 19 / 19 | lisans/cla: SUCCESS | Kapsamı karışık iş akışı; geçersiz not defteri | Değişiklikler istendi; böl/ve güncelliğini yitirmiş değişiklikleri kaldır; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Gym örneklerini Gymnasium'a taşı | 31 / 18 | lisans/cla: QUEUED | Örtüşen işlevsel geçiş | Şununla birleştir: #1087; ayrı başlık çalıştırılmadı; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | düzenleme(yerelleştirme): çevirileri en son kaynak değişiklikleriyle eşitle | 33 / 32 | Analiz et (eylemler): SUCCESS; Analiz et (javascript-typescript): SUCCESS; Analiz et (python): SUCCESS; lisans/cla: QUEUED; CodeQL: SUCCESS | Oluşturulan çeviriler; düzenleme kapsamı dışında | Çeviri sorumlusunun incelemesi; otomatik birleştirme yok; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] ARIMA tahmin hedeflerini ve çizim eksenlerini düzelt | 33 / 0 | Analiz et (eylemler): SUCCESS; Analiz et (javascript-typescript): SUCCESS; Analiz et (python): SUCCESS; CodeQL: SUCCESS; lisans/cla: SUCCESS | Tahmin doğruluğu | Önerilen ufuk/çizim doğrulaması; insan incelemesi; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Kaldırılan TextBlob çeviri API'sini değiştir | 33 / 0 | Analiz et (eylemler): SUCCESS; Analiz et (javascript-typescript): SUCCESS; Analiz et (python): SUCCESS; CodeQL: SUCCESS; lisans/cla: SUCCESS | Yeni hizmet/bağımlılık; çalışma zamanı hız sınırı | Önerilen değişiklikler; özel bağımlılık kararı beklemede; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Kullanımdan kaldırılan LogisticRegression multi_class parametresini değiştir | 33 / 0 | Analiz et (eylemler): SUCCESS; Analiz et (javascript-typescript): SUCCESS; Analiz et (python): SUCCESS; CodeQL: SUCCESS; lisans/cla: SUCCESS | Kaldırılmış API; OvR anlambilimini koru | Birleşik Python çalıştırmaları başarılı; insan incelemesi; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] SMOTE'u yalnızca eğitim ve test verilerini böldükten sonra uygula | 33 / 0 | Analiz et (eylemler): SUCCESS; Analiz et (javascript-typescript): SUCCESS; Analiz et (python): SUCCESS; CodeQL: SUCCESS; lisans/cla: SUCCESS | Değerlendirme verisi sızıntısı / ölçümler | Birleşik Python çalıştırmaları başarılı; insan/incelemesi; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | ARIMA dersi çıktı tablosunu ve çizimini düzelt | 33 / 33 | lisans/cla: SUCCESS | Yanlış dördüncü hedef | Değişiklikler istendi; şunu tercih et: #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] 3-Translation-Sentiment'teki TextBlob translate örneğini düzelt | 35 / 33 | lisans/cla: SUCCESS | Alıştırma hâlâ çalıştırılamıyor | Desteklenen yaklaşımı şununla birleştir: #1071; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Düzeltme: multi_class kullanımdan kaldırılmış parametre hatası | 38 / 32 | lisans/cla: SUCCESS | Eski ana çağrı korunmuş | Değişiklikler istendi; şunu tercih et: #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Bozuk polinom regresyonu örnekleri bağlantısını düzelt (#1056) | 41 / 33 | lisans/cla: SUCCESS | Yanlış alt bölüm hedefi | Değişiklikler istendi; satır içi değiştirme önerisi gönderildi; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | lisans/cla: QUEUED | Bütünleştirilmemiş, ilgisiz kök proje | Kapatılması veya kapsamı ayrılmış ayrı bir öneriye dönüştürülmesi önerilir; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Geçerli JSON yapısını geri yükleyerek boş not defterini düzelt (#1010) | 62 / 33 | lisans/cla: QUEUED | Çalışır durumdaki çözüm, öğrencinin alıştırmasının yerini alıyor | Kapatılması önerilir; yerine şu geçti: #1096; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] R çözüm not defterlerindeki bozuk resim yollarını ve bağlantıları düzelt | 63 / 33 | lisans/cla: SUCCESS | R kaynaklarındaki dokümantasyon bağlantıları | Yeniden tabanlama önerildi; R oluşturma kullanılamıyor; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | STAT 501 Polinom Regresyonu Örnekleri bağlantısını güncel sayfaya yönlendir | 72 / 33 | lisans/cla: SUCCESS | Oluşturulan çeviriler; yanlış alt bölüm | Değişiklikler istendi; İngilizce düzeltmeyi birleştir; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Kullanımdan kaldırılan Microsoft Responsible AI bağlantısını değiştir | 72 / 26 | lisans/cla: SUCCESS | Önemsiz kaynak bağlantısı değişikliği | Koşullu otomatik birleştirme reddedildi; sorumlu kararı; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | Kullanımdan kaldırılmış pandas kullanımını as_matrix düzelt | 88 / 33 | lisans/cla: SUCCESS | Kısmi/yinelenen yardımcı işlev değişikliği | Kapatılması önerilir; yerine şu geçti: #1101; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] README'ye GitHub Codespaces hızlı başlangıcını ve müfredat izleri yol haritasını ekle | 88 / 33 | lisans/cla: BAŞARILI | Önemli kurulum/yol haritası eklemesi | Önerilen ayrım/gereksinimlerin netleştirilmesi; sorumlu incelemesi; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | düzeltme(belgeler): 2-Regression araçları not defterindeki metin biçimlendirmesini güncelle | 90 / 33 | lisans/cla: KUYRUKTA | Başlangıç içeriğinin yerine çalışan örnek | Kapatılması önerilir; yerine geçen #1096; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Değiştir as_matrix() ile to_numpy() diziler için | 121 / 33 | lisans/cla: BAŞARILI | Merkezi yardımcı işlev değişikliğinin kopyası | Kapatılması önerilir; yerine geçen #1101; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Değiştir as_matrix() ile to_numpy() geriye dönük uyumluluk için | 121 / 33 | lisans/cla: BAŞARILI | Yalnızca tek yerel yardımcı işlev | Kapatılması önerilir; yerine geçen #1101; [YORUM](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Birleştirme işlemleri

Tek birleştirme girişimi, dar kapsamı ve yerine geçeceği hedefler kontrol edildikten sonra `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`koşullu olarak denendi. GitHub, bu depo için otomatik birleştirme etkin olmadığından girişimi reddetti. Ardından anında birleştirme, alternatif birleştirme API'si, zorla gönderim veya korumayı atlama yapılmadı.

Bu oturumda ana sürüm geçişi, iş akışı değişikliği, oluşturulmuş çeviri PR'si veya önemli modelleme değişikliği otomatik olarak birleştirilmedi. GitHub daha sonra yeni açılan düzeltme PR'lerinin birleştirildiğini bildirdi; aşağıda, bu harici birleştirme işlemleri bu incelemeye atfedilmeden güncel durumları listelenmiştir.

## 5. Güvenlik bulguları ve sınırlar

Hassas tarayıcı kayıtları ve uygulanabilirlik araştırmaları özel oturum dosyalarında tutuldu. Güvenlik açığı ayrıntıları herkese açık konularda bildirilmedi. MSRC odaklı özel ön inceleme taslağı **değildir** sunulmuş bir güvenlik bildirimi ve tarayıcı bulgularının istismar edilebilir güvenlik açıkları olarak doğrulandığı iddiasını taşımaz.

Temel durumda **26 açık Dependabot uyarısı** (3 kritik, 8 yüksek, 13 orta, 2 düşük), **60 açık kod tarama uyarısı** (43 yüksek, 17 orta), ayrıca alınan API yanıtında gizli bilgi tarama uyarısı kaydı yoktu. Farklı tarayıcıların sayıları örtüşür ve benzersiz istismar edilebilir güvenlik açıklarının sayısı olarak toplanmamalıdır. Gizli bilgi taraması yanıtının boş olması, geçmişte hiçbir gizli bilginin bulunmadığını kanıtlamaz.

| Önem derecesi | Alan | Bulgu / kanıt durumu | Düzeltme veya sonraki işlem | PR |
|---|---|---|---|---|
| KRİTİK / YÜKSEK / ORTA / DÜŞÜK, tarayıcı tarafından atanmış | Bağımlılık uyarıları | Temel durumda 26 uyarı; depo genelindeki etkilenme ve kapatılma durumu belirlenmedi | Birleştirilmiş bağımlılık grafiğini yeniden tarayın; manifest bazında kalan uyarıları özel olarak ön incelemeden geçirin | #1102, anket grafiğinin yerini alıyor; depodaki tüm bağımlılıkların değil |
| YÜKSEK / ORTA, tarayıcı tarafından atanmış | Kod taraması | Temel durumda 60 uyarı; 57'si oluşturulmuş R HTML içeriğiyle ilgili/satıcı içeriği | Desteklenen bir R araç zinciriyle yeniden oluşturup tarayın; birinci taraf kayıtlarını özel olarak değerlendirin | Genel geçer bir ret veya küçültülmüş kitaplığa elle yama yok |
| Bağımlılık denetimi bulgusu; istismar iddiası değil | Anket npm grafiği | İlk denetim: 41 bulgu; yeni kilitli grafik: bildirilen sıfır bulgu | Temiz kurulum, derleme, lint, odaklı testler ve tarayıcıların tamamında inceleme başarılı oldu | #1102 |
| DÜŞÜK sağlamlaştırma | Mevcut iş akışı belirteç kapsamları | Kilit/SLSA derlemesinde açıkça belirtilmiş asgari kapsamlar yoktu | Issue-lock işi yalnızca konu yazımıyla sınırlandırıldı; derlemenin varsayılanı salt okunur yapıldı; mevcut kaynak doğrulama kapsamları korundu | #1103 |
| DÜŞÜK doğruluk / bütünlük | Kaynak doğrulama iş akışı çıktısı | Karma adımı, iş çıktısını kullanan öğeden farklı bir anahtar üretti | Üretilen `digests` anahtarı bağlayın ve gerçek dosya karmalarını doğrulayın | #1103; gerçek sürüm yapıtlarının belirlenmesi hâlâ gerekiyor |
| Sağlamlaştırma; uzaktan istismar saptanmadı | Yerel Flask öğreticisi | Girdi/kurulum/hata ayıklama davranışı kırılgandı; yalnızca güvenilir yerel model yüklemesi gözlemlendi | Adlandırılmış, sonlu/aralık denetimli özellikler, açık hatalar, deterministik model yolu ve hata ayıklama kapalı başlangıç | #1100 |
| Uygulanabilirliği doğrulanmadı | İsteğe bağlı, yalnızca doğrulama amaçlı bağımlılık | Geçmiş bir güvenlik duyurusundaki açık uçlu aralık ek bir uyarı oluşturdu; sonraki sürümlerin kötü amaçlı olduğu belirlenmedi | Duyuruyu bastırmadan ekleme kaldırıldı; geri yüklenen ortam denetiminde sıfır bulgu bildirildi; özel takip sürdürüldü | Bu incelemede deneyden yeni bir bağımlılık eklenmedi |
| Doğrulanmadı | Kök PDF araçları | Kök npm denetimi, yapılandırılmış ve doğrudan kayıt defteri denemelerinin ikisinde de "must provide string spec" hatası verdi | Onarma/denetimi yeniden üretme/araç zinciri grafiğini ayrı olarak ele alın; bu temiz bir sonuç değil | Bakımcı takibi |

İncelenen mevcut beş iş akışının tümü zaten commit SHA'sına sabitlenmiş eylem başvuruları kullanıyordu. Sınırlı kaynak incelemesinde `pull_request_target` kullanım veya güvenilmeyen olay ifadelerinin kabuk komutlarına doğrudan enterpolasyonu saptanmadı. Bu, gelecekteki iş akışı değişiklikleri veya üçüncü taraf eylemlerinin iç işleyişi için kapsamlı bir güvence değildir.

Yalıtılmış ortamın son `pip-audit` raporlarında bilinen güvenlik açığı sayısı sıfır **isteğe bağlı, yalnızca doğrulama amaçlı bağımlılığın kaldırılmasının ardından**. Bu, önceki çalıştırmanın güvenli olduğunu kanıtlamaz, yapıtların kaynağını doğrulamaz, olası tüm öğrenci kurulumlarını denetlemez ve GitHub uyarılarının incelenmesinin yerini tutmaz. Güvenilmeyen bağımlılıklarla daha fazla çalışmadan önce geçici doğrulama ortamlarını yeniden oluşturun.

### Güvenlik incelemesi özeti biçimi

Aşağıdaki doğrulanmış sağlamlaştırma gözlemi düşük önem derecesindedir; yeni ortaya konmuş, istismar edilebilir bir güvenlik açığı değildir. Yalnızca tarayıcı kayıtları, bu kaynak düzeyindeki gözlemden ayrı tutulur.

| # | Önem derecesi | Dosya | Satırlar | Güvenlik açığı | Güven düzeyi |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ DÜŞÜK | `.github/workflows/lock.yml` | 10-11, kapsam düzeltildi | Açıkça belirtilmiş asgari belirteç kapsamı yoktu; düzeltildi | 10/Yapılandırma gözlemi için 10 |

Bakımcı inceleme sırasında "Tüm sorunları düzelt" seçeneğini seçti. Yukarıdaki kapsamlı düzeltmeler uygulandı; çözümlenmemiş tarayıcı uygulanabilirliği, R'nin yeniden oluşturulması ve ortamın nitelenmesi açıkça açık durumda bırakıldı ve düzeltilmiş güvenlik açıkları gibi sunulmadı.

## 6. Açılan düzeltme PR'leri

Her düzeltme ayrı bir dal kullanır/temasını kullanır ve deponun tam çeviri PR şablonunu N/A bağlamıyla korur. Altında bulunan İngilizce anket kaynağı `quiz-app/src/assets/translations/en.json` oluşturulmuş bir kök çeviri değildir. İngilizce olmayan anket kaynak dosyaları düzenlenmedi.

Aşağıdaki durumlar anlık görüntülerdir; gelecekteki durumlar için taahhüt değildir. Tüm kanıtlar ve kalan sınırlamalar her PR'ın gövdesinde yer alır; daha sonraki her depo değişikliğini sessizce bu incelemenin parçası saymak yerine rapor güncellenmelidir.

<!-- FIX_PR_TABLE -->

| PR | Tema | Güncel durum | Doğrulama |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Geçerli, boş dört başlangıç not defterini geri yükle | BİRLEŞTİRİLDİ | Dört nbformat/bağlantı/nbconvert duman testleri |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | İngilizce README'deki 26 anket çiftini bağla | BİRLEŞTİRİLDİ | 52 canlı başlık/ID; yalnızca içerikten oluşan kesin izin listesi |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Kümeleme pandas/seaborn uyumluluğu | BİRLEŞTİRİLDİ | İki tam çözüm ve grafik/küme değişmezleri |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | İngilizce R kaynaklarındaki eski anket bağlantılarını düzelt | BİRLEŞTİRİLDİ | 14 dosya / 22 değişiklik; 11 canlı uç nokta başlığı |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask tahmin girdileri ve yerel kurulum | BİRLEŞTİRİLDİ | Gerçek modelle 10 regresyon testi |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Zaman serisi yardımcı işlevi/yükleyici uyumluluğu | BİRLEŞTİRİLDİ | Beş yardımcı işlev, üç odaklı test, üç tam çözüm |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Anket Vue/çalışma zamanı/derleme uyumu | BİRLEŞTİRİLDİ | Temiz kurulum, denetim, testler/lint/derleme ve tam DOM taraması |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | İş akışı kapsamları ve kaynak doğrulama çıktısı | BİRLEŞTİRİLDİ | Gerçek Bash karma işlem hattı ve YAML/sabitleme değişmezleri |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | İngilizce başlangıç anketlerinin doğruluğu | BİRLEŞTİRİLDİ | Yalnızca dört dize; anket bütünlüğü/lint/derleme |

Temel sonuç kontrolleri:

- Sıfır baytlık dört başlangıç dosyası, geçerli ve boş 4. biçim not defterlerine dönüştürüldü. Dördü de nbformat ve nbconvert duman testlerini geçti; alıştırmalara tamamlanmış çözümler veya harici veri kümeleri kopyalanmadı.
- Değerlendirilen 52 İngilizce README anket uç noktasının tümü HTTP 200 döndürdü **ve beklenen anket H1 başlığını içerdi**, ; yalnızca bir SPA geri dönüş yanıtı değildi. R kaynakları takibinde 14 dosyada 22 değişiklik düzeltildi ve 11 farklı uç nokta başlığı denetlendi; R kodunun çalıştırıldığı iddia edilmedi.
- Sayısal korelasyon, güncel seaborn ve hücre türü düzeltmelerinin ardından her iki kümeleme çözümü de çalıştırıldı. Azalmayan on dirsek değeri ve üç kümeye eksiksiz atama denetlendi.
- Beş zaman serisi yükleyici/yardımcı işlevi, birden fazla ufuk da dahil olmak üzere tam saatlik değerleri ve tensör değişmezlerini korudu. Üç tam çözüm başarılı oldu; mevcut özellik adı/kovaryans/uyarı filtresi sınırları #1101.
- kaydedildi. Son üretim anket DOM taraması; 52 İngilizce anketin tamamını, 156 doğru yanıt tıklamasını, 52 yanlış yanıt geri bildirim denetimini, yedi yerel ayarın her birinde bir anketi, rota sıfırlamalarını, doğrudan Fransızca yerel ayar başlatmasını, devralınan anahtar yerel ayar geri dönüşünü ve bilinmeyen rota görüntülemesini tamamladı. Alt dizin dağıtımında da Fransızca içerik doğru yönlendirici/varlık tabanıyla görüntülendi.
- Daha sonraki dört dizelik anket doğruluğu düzeltmesi bütünlük testlerini, lint'i ve derlemeyi geçti. Önceki 52 anketlik tarayıcı taramasının, sonradan yapılan bu metin düzenlemelerinden sonra çalıştırıldığı şeklinde yanlış sunulmaması gerekir.

## 7. İnsan bakımcı kararları ve takip

Bu incelemede sorunlar sessizce kapatılmadı, diğer katkıda bulunanların dalları silinmedi, yazarlık/ve lisanslama değiştirilmedi veya oluşturulmuş çeviriler elle düzenlenmedi. Kalan maddeler, eksik bir ön koşulun mutlaka kod hatası olduğu iddiaları değil, gerçek doğrulama/ve sorumluluk sınırlarıdır.

Sonraki nitelendirme, incelenmiş düzeltmeler birleştirildikten sonra tek bir ortak revizyonla yapılmalıdır. Farklı dallardan, ortamlardan, veri kümelerinden ve yürütme ilkelerinden alınan sonuçları toplayarak yeni, tümü başarılı bir toplam hesaplamayın.

| Karar / çalışma | Gerekli sonuç |
|---|---|
| Sınıflandırma modellemesi | İnceleme #1069/#1070'i birlikte değerlendirin, dengesiz kaynak CSV'yi yeniden oluşturun, Python ve R'yi yeniden çalıştırın ve elde tutulmuş metrikleri değerlendirin |
| ARIMA anlambilimi | İnceleme #1072'yi #1101'den sonra değerlendirin; 1/ve 3 ufuklarını ve grafikleri test edin; yanlış ek hedef alternatifini ancak uzlaşma sağlandıktan sonra kapatın |
| Pekiştirmeli öğrenme geçişi | Birleştirin #1087/#1082'yi, masaüstü görüntülemesini inceleyin, belirlenimci olmayan öğrenme performansını belgeleyin; #1088'i ayrıca değerlendirin |
| Çeviri alıştırması | Desteklenen isteğe bağlı bir hizmet/seçin; özel bağımlılık incelemesi ve hız sınırı yönetiminin ardından birleştirin #1071/#1062 |
| R araç zinciri | R 4.x, CRAN paketleri ve R Jupyter çekirdeği sağlayın; dokuz R not defterini çalıştırın ve dokuz Rmd kaynağını da işleyin |
| Oluşturulmuş R HTML | Yeniden oluşturup tarayın; tarayıcı uygulanabilirliği kanıtlarını özel olarak saklayın |
| Otel veri kümeleri | Kullanım koşullarına uygun verileri edinin, ön koşul olan filtrelenmiş dosyaları oluşturun ve ardından otel incelemesinin tüm aşamalarını çalıştırın |
| Eksik iç/kaynak bağlantıları | İnceleme #1048'i #1057'nin satır içi düzeltmesiyle uygulayın ve ekte listelenen kalan harici kaynakları düzenleyin |
| Değerlendirme yapısı | Hata ayıklamanın değerlendirilip değerlendirilmeyeceğine karar verin; numaralandırılmış 25 ders + sonsözleri 26 değerlendirmelik sunumla uzlaştırın; yerelleştirilmiş anket kaynağını bilinçli biçimde eşitleyin |
| Sürüm/PDF araçları | SLSA yer tutucu konularını gerçek yapıtlarla değiştirin veya kullanılmayan şablonu kaldırın; kök PDF derlemesini yeniden üretin/desteklendiğini iddia etmeden önce denetleyin |
| Birleştirme ilkesi | Mevcut yasağı koruyun veya deponun olağan ilkeleri aracılığıyla otomatik birleştirmeyi açıkça etkinleştirin; bunu asla atlatmayın |
| İçerik eksiksizliği | Bağımsız grafik/metinlerini/yazarlık ve/Python-R kullanılabilirlik incelemesini tamamlayın; yapısal işaret taramaları ve çalıştırma her açıklamanın doğruluğunu belgeleyemez |

### Önerilen CI; uygulanmadı veya birleştirilmedi

Ayrı bir PR önerin/üzerinde haftalık bir nitelendirme iş akışı `pull_request` ve haftalık zamanlama; varsayılan olarak salt okunur izinler, SHA'ya sabitlenmiş eylemler, sınırlandırılmış eşzamanlılık/zaman aşımları ve yüklenen hata kanıtları ile. Anketin temiz kurulumunu/testlerini/lint'i/derlemeyi ve oluşturulan varlık kontrollerini, bağlantı kontrollerini, nbconvert aracılığıyla tamamlanmış Python çözümlerini ve R not defterlerini/yapılandırılmış bir R 4.x işinde Rmd'yi çalıştırmalıdır.

Başlangıç yer tutucularını tamamlanmış çözümlerden ayrı sınıflandırın. Harici veri kümesi gereksinimlerini açıkça belirtin ve izin verilen önbelleğe alınmış fikstürleri ya da özel, veri etkinleştirilmiş işleri kullanın; başarısız kod hücrelerini atlayarak, uyarıları genel olarak bastırarak veya sessizce farklı bir veri kümesi kullanarak sonucu başarılı göstermeyin. Kimlik bilgilerini ve erişim kısıtlı veri kümelerini fork PR yürütmelerinden uzak tutun. Bu kapsayıcı iş akışı yalnızca bir öneridir; #1103 bu önerilen yeni denetimi değil, mevcut iki iş akışını düzenliyor.

## Kanıt ve bağımlılık eki

Makine tarafından okunabilir kanıtlar özel oturum dosyalarında tutulmaktadır: temel envanter, 51 not defterinin tüm sonuçları/süreler/günlükler, çıkarılan bağlantı sonuçları, son tarayıcı sonuçları, aday PR çalıştırmaları, iş akışı karma kontrolleri, bağımlılık sürümleri/güncelliğini yitirmiş sonuçlar ve gönderilen inceleme ID'leri. Ham güvenlik uyarısı JSON'u, özel danışma notları ve indirilen derlem verileri **bu** raporla birlikte depoya kaydedilmez.

Aşağıdaki oluşturulmuş bölümler hassas olmayan yürütme/bağımlılık/ve bağlantı kanıtlarını gösterir. Engellenmiş veya başarısız bir kontrol, başarı izlenimi veren bir özetle değiştirilmek yerine bilerek korunur.

<!-- GENERATED_EVIDENCE -->

### A. Bağımlılık envanteri ve sürüm kararları

Aşağıdaki Python içe aktarımları, uygun olduğunda dağıtımlarla eşleştirilmiştir. Standart kitaplık ve depoya özgü modüller ayrı tutulmuştur; sözcüksel bir içe aktarım envanteri olası tüm dinamik olarak yüklenen bağımlılıkları bulamaz. Yüklü sürümler, yalıtılmış inceleme ortamını tanımlar; depoya kaydedilmiş evrensel bir kilit dosyasını değil.

Makine tarafından okunabilir [bağımlılık envanteri](../../REVIEW_DEPENDENCIES.json) kaynak başına içe aktarım eşleştirmelerini/R paketi eşleştirmelerini, her iki npm kilit dosyasındaki tüm girdileri (kayıt defteri kimlik bilgileri olmadan/URL'lerini)doğrudan manifestleri, gereksinimleri ve yalıtılmış doğrulama ortamını içerir. Kilit dosyalarının SHA-256 değerleri, bu envanteri incelenen dosyalara bağlar.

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

Kapsamda bulunan izlenen tek Python gereksinim dosyası `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, sürümleri sabitlenmemiş. Diğer dersler, eksiksiz ve ortak bir kilit dosyası yerine yönerge/içe aktarımlarına dayanıyor.

**R doğrudan paket envanteri:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Sürümler/ve güncelliğini yitirmiş olma durumu R olmadan doğrulanmadı; bu meta paketler tarafından yüklenen geçişli paketlerin sürümleri burada ayrıca sabitlenmemiştir.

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

Hem kök dizindeki hem de quiz kilit dosyaları envantere alındı. Kök PDF bildirimi docsify-to-pdf 0.0.5 sürümünü belirtiyor; kayıt defteri de en son sürümün 0.0.5 olduğunu bildirdi. Ancak bu, geçişli bağımlılık grafiğinin veya PDF yürütmesinin güvenli olduğunu göstermez. Denetim hatası hâlâ çözümlenmemiştir.

| npm outdated tarafından bildirilen quiz bağımlılığı | Mevcut | İstenen | Kayıt defterindeki en son sürüm |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/derleyicisinin 3.6 RC sürümü ve Vue I18n'in 12 alpha sürümü benimsenmedi. Router 5 ve ESLint 10, ek büyük sürüm adaylarıdır; sessizce yükseltilmediler ve Router 4 / ve ESLint 9 doğrulamasıyla test edilmiş gibi gösterilmediler. Mevcut tüm belirtilen sürüm aralıkları karşılandı. Güncelliğini yitirmiş olduğu bildirilen tek yüklü Python paketi, 1.4.1 sürümüne kıyasla mpmath 1.3.0 idi; yüklü SymPy `mpmath>=1.1.0,<1.4`gerektirdiğinden, gelişigüzel yükseltme bu kısıtlamayı ihlal ederdi.

**Kullanımdan kaldırılmış/arayüzler yeniden oluşturuldu:** sklearn `multi_class`; pandas saatlik `H` ve `as_matrix`; NumPy `np.float`; karma tür `corr`; seaborn `FacetGrid(size=...)` ve konumsal `lineplot`; TextBlob `translate`; eski Gym reset/step/render sözleşmeleri. İncelenen İngilizce zaman serisi kaynaklarında hiçbir `mean_squared_error(squared=...)` çağrı bulunmadığından, varsayıma dayalı bir değiştirme yapılmadı.

**Tarayıcı/CDN bağımlılıkları:** Docsify 4.13.1 çalışma zamanında gözlemlendi. Cuisine HTML dosyası ONNX Runtime Web 1.9.0'a başvuruyor. Gerçek tarayıcı uygulaması bu çalışma zamanı/modelini yükledi, boş seçimi reddetti ve yerel ONNX çıkarımıyla eşleşen japanese sonucunu döndürdü. Bu duman testleri tüm birleşimleri, doğruluğu, CDN bütünlüğünü veya gelecekteki tarayıcı sürümlerine desteği kanıtlamaz.

### B. Özgün not defteri yürütme kaydı

Bunlar, bağımsız düzeltmeler sonrasında yenilenmiş toplamlar değil, özgün temel sonuçlardır. Süreler, not defteri başına işlem ölçümleridir; toplanarak toplam duvar saati süresini vermez.

| Not defteri | Temel sonuç | Saniye |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | başarısız | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | R mevcut olmadığından engellendi | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | başarılı | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | başarılı | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | R mevcut olmadığından engellendi | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | başarılı | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | başarılı | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | R mevcut olmadığından engellendi | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | başarılı | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | başarılı | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | R mevcut olmadığından engellendi | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | başarılı | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | başarısız | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | başarılı | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | başarılı | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | R mevcut olmadığından engellendi | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | başarılı | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | başarılı | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | R mevcut olmadığından engellendi | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | başarısız | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | başarılı | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | R mevcut olmadığından engellendi | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | başarılı | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | başarılı | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | başarılı | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | başarılı | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | R mevcut olmadığından engellendi | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | başarısız | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | başarılı | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | R mevcut olmadığından engellendi | - |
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

Dokuz Rmd kaynağı da envantere alındı, ancak işlenerek çıktıları oluşturulmadı. Ham hatalar, uyarılar ve yürütülen kopyalar gizli tutulmaktadır. Bazı özgün not defterleri uyarıları kendi içinde bastırdığından, uyarı yakalama işlemi eksiksiz değildir. Windows/Jupyter olay döngüsü bildirimleri ve ölümcül olmayan model uyarıları, kullanımdan kaldırma sorunlarının başarıyla giderildiği şeklinde yeniden sınıflandırılmadı.

### C. 404 döndüren harici hedefler/Temel durumda 410

HTTP durumu bir anlık görüntüdür; kalıcı olarak kullanımdan kaldırıldığını kanıtlamaz. Bu kanıt ekinde, kullanılamadığı bilinen adresleri önerilen öğrenme bağlantıları gibi sunmamak için URL'ler kod olarak gösterilmiştir. Kullanımdan kaldırılmış on bir R quiz hedefi şu adreste değiştirildi: #1099; temel durumdaki diğer hedeflerin düzenlenmesi ve/yeniden doğrulanması hâlâ gerekiyor.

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

Dört eksik dahili başvurudan ikisi regresyon R notebook görüntü yollarıydı (`../images/slope.png`, `../images/calculation.png`) ve eksik `https://` R notebook ve Rmd'deki janitor URL'sinde. #1048 bunları ve önceki derslere ait ilgili yolları kapsar; zaten birleştirilmiş olarak değerlendirilmemiştir.

### D. Yeniden üretilebilir komut aileleri ve sınırlar

Saklanan oturum betikleri, tam bağımsız değişkenleri ve geçici kopyaların hazırlanışını kaydeder. Aşağıdakiler komut aileleridir; isteğe bağlı her çağrının başarıyla tamamlandığı iddiası değildir.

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

Yukarıdaki quiz komutları yeni grafikte başarılı oldu; üretim varlık testi iki kez başarılı oldu. Belgelenen `/ml-test/` temel yol derlemesi ve tarayıcı rotası da başarılı oldu. Eski, dondurulmuş PR-1089 proxy test düzeneği Vite için genel bir test değildir ve yeni uygulamada başarılı olmuş gibi sunulmamıştır.

Aday sınıflandırması/pekiştirmeli öğrenme çalıştırmalarında geçici kopyalar kullanıldı. Paylaşılan doğrulama ortamını değiştirmemek için kurulum komutları hariç tutuldu; kurulum ve içe aktarma içeren karma/hücrelerde içe aktarmalar korundu. Eğitim döngüleri kısaltılmadı. Başlangıçta içe aktarmaların atlanmasından kaynaklanan Gym hatası ve kısa bütçeli Q-learning zaman aşımı, test düzeneğinin/bütçesiyle ilgili sorunlardı; son tam çalıştırma sonuçları ayrıca kaydedildi, silinmedi.

Duyarlılık çözümü, yerel olarak kamu malı Project Gutenberg kitabı 1342 hazırlandıktan ve NLTK `punkt_tab` kaynağı yüklendikten sonra altı hücrenin tümünü başarıyla tamamladı. Bu yerel test verisi depoya eklenmedi ve hız sınırına takılan başarılı bir harici çeviri hizmeti isteğinden farklıdır.

Kök dizindeki npm audit başarısız oldu; R render/çekirdek çalıştırmaları, kapsayıcı derlemesi, otel değerlendirmelerine ait tüm çözümler ve düzeltme sonrasında bütün içeriği kapsayan tek bir yeniden çalıştırma henüz tamamlanmadı. Bu eksikler, her şeyin sorunsuz olduğu veya tüm güvenlik sorunlarının giderildiği yönünde genel bir ifade kullanılmasını engelliyor.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->