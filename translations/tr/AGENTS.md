# AGENTS.md

Şu projede çalışan kodlama ajanlarına yönelik talimatlar: **Yeni Başlayanlar için Makine Öğrenimi**. İnsanlara yönelik giriş için şunu okuyun: [README.md](README.md). Katkıda bulunan kişiler için kurallar [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) ve [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Çevirilere dokunmayın

`translations/`, `translated_images/` veya iç içe geçmiş herhangi bir klasörün adı `translations` ya da `translated_images` olan içerikler Co-op Translator tarafından otomatik olarak oluşturulur.

- Bu yollardaki dosyaları asla düzenlemeyin, lint işleminden geçirmeyin, çalıştırmayın, doğrulamayın, bağlantılarını kontrol etmeyin, yeniden adlandırmayın, taşımayın veya silmeyin.
- İçeriği elle çevirmeyin. Yalnızca İngilizce kaynak üzerinde değişiklik yapın; çeviri hattı bunu alır.
- Eklediğiniz her betikten, aramadan, iş akışı yol filtresinden ve rapordan bu yolları hariç tutun.
- Çevrilmiş dosyaları elle düzenleyen bir çekme isteğinde, bu dosyaların kaldırılmasını isteyin.
- Bu kural, aşağıdakiler de dâhil olmak üzere uygulamalar tarafından kullanılan iç içe klasörler için de geçerlidir: `quiz-app/src/assets/translations/`. Bu klasörlerdeki dosyaları okuyan komutları incelemeyin veya çalıştırmayın; bu klasörleri erişilemez kabul edin ve istenen bir denetimin yapılmasını engelliyorsa bunu bildirin.

## Projeye genel bakış

Yeni başlayanlara yönelik, ücretsiz, 12 haftalık ve 26 dersten oluşan klasik bir makine öğrenimi kursu. Her derste dünyanın farklı kültürlerinden gerçek veriler kullanılır; bu nedenle “dünyayı dolaşma” temasını, ders sıralamasını ve samimi üslubu koruyun.

| Klasör | Konu |
| --- | --- |
| `1-Introduction/` | Makine öğreniminin temelleri, tarihçesi, adalet, teknikler |
| `2-Regression/` | Python ve R ile regresyon |
| `3-Web-App/` | Pickle ile serileştirilmiş bir modeli sunan Flask uygulaması |
| `4-Classification/` | Sınıflandırıcılar ve ayrıca içindeki ONNX uygulaması: `4-Applied/` |
| `5-Clustering/` | Kümeleme |
| `6-NLP/` | Doğal dil işleme |
| `7-TimeSeries/` | ARIMA ve SVR ile tahmin |
| `8-Reinforcement/` | Q-learning ve Gymnasium |
| `9-Real-World/` | Uygulamalar ve sorumlu yapay zekâ |
| `quiz-app/` | Vue 3 ve Vite sınav uygulaması (52 sınav) |
| `index.html` | Docsify sitesi (derleme adımı yok) |

Bir ders klasöründe genellikle şunlar bulunur: `README.md`, `notebook.ipynb`, `solution/` (Python not defteri `solution/R/*.rmd`), `assignment.md` ve `images/`. Temel kütüphane olarak scikit-learn'i kullanın. Derin öğrenme bu projede değil, AI-for-Beginners projesinde yer alır.

## Kurulum komutları

Yalnızca İngilizce kaynak kodunu alın (seyrek ödeme alma (sparse checkout); klonlamadan sonra bir kez çalıştırın):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python ortamı (Python 3.11 veya daha yenisi):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R ortamı (RStudio veya VS Code'da şu dosyaları açın: `.rmd` R dosyaları):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Sınav uygulaması (Node.js 22.12 veya daha yenisi). Çeviri dışlama kuralı kapsamında uygulamayı başlatmayın veya sınav testlerini çalıştırmayın/derleme: bunlar iç içe geçmiş `quiz-app/src/assets/translations/` klasörünü yükler. CI bağımlılıkları kurar ve yalnızca çeviri dışındaki kaynak dosyalarında lint çalıştırır.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify sitesi:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF dışa aktarma (Node.js 22 veya daha yenisi ve Google Chrome ya da Microsoft Edge). `export-pdf.mjs` şurada listelenen dersleri dönüştürür: `docs/_sidebar.md` biçimine `pdf/readme.pdf`. Çeviri klasörlerini hiçbir zaman okumaz, bağlantı vermez veya bunlara istek göndermez; tarayıcı yalnızca yerel İngilizce görselleri yükleyebilir. Ders HTML'i ayrıştırılır, betikler ve diğer etkin içerikler temizlenir ve sayfa JavaScript devre dışıyken görüntülenir. Başka bir Chromium tabanlı tarayıcı kullanmak için `PDF_BROWSER_PATH` değerini ayarlayın. `pdf/readme.pdf` yayımlanmış kopyadır; bu nedenle ilgisiz değişikliklerle birlikte yeniden oluşturulmuş bir PDF'yi işleme almayın.

```bash
npm ci
npm run convert
```

Codespaces ve geliştirme kapsayıcıları: depoyu bir Codespace içinde açın. `.devcontainer/` Python ve Node sağlar. Başladıktan sonra yukarıdaki Python komutlarını çalıştırın.

## Derleme ve test komutları

Bitirmeden önce değişikliğinize uygun komutları çalıştırın. CI aynı komutları kullanır.

```bash
# Run every English notebook and check stored outputs
python .github/scripts/run_notebooks.py --timeout 300
# Fast check of stored outputs only (no execution)
python .github/scripts/run_notebooks.py --check-only

# Flask app: trains the model, then tests the home page and a prediction
python -m unittest discover -s 3-Web-App/1-Web-App/solution/web-app -p test_app.py -v

# ONNX app: model loads and makes one prediction
python -m pip install -r requirements-onnx.txt
python .github/scripts/smoke_onnx.py

# Quiz-app source lint only; do not run tests/build because they load excluded locale data
cd quiz-app && npm ci && npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'

# PDF export: sidebar order, link and image rewriting, and translation exclusions (run from the root)
npm ci && node --test .github/tests/pdf-export.test.mjs
```

- **R dersleri:** paketleri şuradan yükleyin: `r-packages.txt` ile `pak`; ardından biriyle oluşturun: `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Bağlantılar:** `lychee` İngilizce Markdown'ı denetler. Şuradaki iş akışı `.github/workflows/validate-content.yml` kesin bağımsız değişkenleri ve hariç tutulanları gösterir. Bozuk bağlantıları düzeltin veya değiştirin. Şuraya tam URL'yi `.lycheeignore` yalnızca sayfanın yayında olduğunu ancak otomatik denetleyicileri engellediğini doğruladıktan sonra ekleyin. İstisnayı belirli bir bağlantı noktasına bağlayın; böylece aynı sunucudaki diğer sayfalar denetlenmeye devam eder.
- **Not defteri atlamaları:** `.github/scripts/run_notebooks.py` başlangıç şablonu olan veya harici veri kümeleri ya da paketler gerektirdiği için gözetimsiz çalıştırılamayan örnekleri listeler. Çalıştırılan her not defteri bloğundaki hatalar doğrulamayı başarısız kılar; ön koşulu karşılandığında atlamayı kaldırın. Tablodaki `LONG_RUNNING` Gymnasium çözümü yaklaşık 5 ila 7 dakika eğitim yapar; hücre başına daha uzun bir zaman aşımı belirleyin.

## Kod stili ve içerik kuralları

- Python kodunu, açık adlar ve karmaşık adımlar için kısa yorumlar kullanarak PEP 8'e uygun yazın.
- Güncel API'leri kullanın: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` yerine `append`; atama için `inplace=True`, `gymnasium` yerine `gym`kullanın ve `np.float` veya `np.int`.
- gibi kaldırılmış NumPy takma adlarını kullanmayın. `random_state` Not defterlerinde çıktıları temizleyin veya yeniden çalıştırın; böylece hiçbirinde izleme geri bildirimi ya da kullanımdan kaldırma uyarısı bulunmaz. Sonuçların tekrarlanabilir olması için rastgelelik içeren her yerde
- ayarlayın. Gizli bilgileri, belirteçleri veya kişisel yolları asla kaydetmeyin.
- Yazım: yeni başlayanlara uygun, sıcak ve teşvik edici olsun. Her terimi ilk geçtiği yerde açıklayın ve kodu basitten karmaşığa doğru geliştirin.
- Ders yapısını koruyun: README, not defteri, çözüm, ödev ve sınavlar. Ders numaralarını, sınav kimliklerini, veri kümesi adlarını ve bağlantıları sabit tutun. Bir şeyi yeniden adlandırmanız gerekirse İngilizce kaynaklardaki tüm başvuruları güncelleyin. (Erişilebilirlik: anlamlı alternatif metinler, açıklayıcı bağlantı metinleri)(asla “buraya” değil)
- ve sıralı başlık düzeyleri.

## README kod parçacıklarını, açıkladıkları not defteri veya çözüm koduyla aynı tutun.

- Bağımlılıklar ve güvenlik `requirements.txt` (Python paketleri şurada bulunur:), `requirements-dev.txt` (öğrenenler)ve `requirements-onnx.txt` (sürdürücüler)için olan isteğe bağlı ONNX Runtime duman testi bağımlılığı. Flask dersinde ayrıca `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node paketleri şurada bulunur: `package.json` (PDF dışa aktarımı için kök dizin: `marked`, `parse5`; etkin içeriğin kaldırılabilmesi için ders HTML'ini ayrıştıran `playwright-core`ve yüklü bir tarayıcıyı çalıştıran, hiçbir şey indirmeyen) ve `quiz-app/package.json`paketleri bulunur; her birinin bir `package-lock.json`sürümü vardır. Kilit dosyalarında genel kayıt defteri URL'leri kullanılmalıdır.
- Güncel sürümleri çalışma anında PyPI'da, npm'de ve projenin sürüm notlarında arayın. Hatırladığınız sürümlere güvenmeyin; alt sınırı veya sabitlenmiş sürümü değiştirdiğinizde kaynağı kaydedin.
- Her seferinde bir tema güncelleyin, yukarıdaki ilgili komutları çalıştırın ve `npm audit` yüksek ve kritik önem dereceli bulgulardan arındırılmış tutun.
- Gizli bilgileri, API anahtarlarını, belirteçleri veya özel URL'leri asla işleme almayın.
- İş akışları şunu kullanır: `permissions: contents: read` bir iş daha fazlasına ihtiyaç duymadıkça; eylemleri, yorumda sürümünü belirterek tam bir commit SHA değerine sabitleyin.
- Dependabot, pip, npm, devcontainers, Docker ve GitHub Actions için haftalık gruplandırılmış güncellemeler açar (`.github/dependabot.yml`). Dependabot çekme isteğini yalnızca denetimler başarılı olduğunda ve değişiklik küçük sürüm ya da yama güncellemesi olduğunda birleştirin. Büyük sürüm güncellemelerini bir sürdürücüye bildirin.
- Pickle, güvenilmeyen dosyalar için güvenli değildir. Yalnızca kendi eğittiğiniz modelleri yükleyin ve web uygulamalarını yerel öğrenme demoları olarak tutun.

## Çekme isteği talimatları

- Şuradan dal oluşturun: `main` ; örneğin kısa bir ad kullanın: `fix/regression-lesson-3-typo`. Şu dala hiçbir zaman zorla gönderim yapmayın: `main` ve dal korumasını atlamayın.
- Başlık biçimi: `[Section] Brief description`; örneğin: `[Regression] Fix typo in lesson 5`.
- Her çekme isteğini tek bir tema hakkında ve küçük tutun.
- Açıklamada neyin neden değiştiğini belirtin. Sorunlara şu biçimde bağlantı verin: `Fixes #123`. Üzerine inşa ettiğiniz çalışmalara katkıda bulunan kişilere atıfta bulunun.
- Açmadan önce yukarıdaki ilgili komutları çalıştırın, bağlantıların ve görsellerin çalıştığını denetleyin ve hiçbir çeviri yolunun değişmediğini doğrulayın.
- Microsoft Katkıda Bulunan Lisans Sözleşmesi'ni imzalayın ve [Davranış Kuralları'na uyun](CODE_OF_CONDUCT.md).
- Şunlardaki değişiklikler: `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` ve `CONTRIBUTING.md` bir insan sürdürücünün incelemesini gerektirir.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->