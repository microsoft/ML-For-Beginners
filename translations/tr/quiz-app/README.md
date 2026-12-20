# Sınavlar

Bu sınavlar, ML müfredatındaki ders öncesi ve sonrası sınavlarıdır: https://aka.ms/ml-beginners

## Proje kurulumu

```
npm ci
```

Node.js 22.12 veya daha yeni bir sürümünü kullanın. Uygulama Vue 3, Vue Router 4, Vue I18n 11 kullanır,
ve Vite. Üretim çıktısı şu konumda kalır: `dist`.

### Geliştirme için derler ve anında yeniden yükler

```
npm run serve
```

### Üretim için derler ve küçültür

```
npm run build
```

### Dosyalara lint uygular

```
npm run lint
```

Kullanarak `npm run lint -- --fix` otomatik düzeltmeleri uygulayın.

### Sınav verilerini ve yerel ayar geri dönüşünü denetler

```
npm test
```

GitHub Actions iş akışı Node 26 kullanır.

### Yapılandırmayı özelleştirme

Şuraya bakın: [Vite yapılandırma başvurusu](https://vite.dev/config/). Alt dizine dağıtım için
şununla derleyin: `npm run build -- --base=/your-path/` ve yapılandırın
barındırıcınızın sunması için `index.html` gibi istemci tarafı rotaları için `/quiz/1`.

Katkıda bulunanlar: Bu sınav uygulamasının özgün sürümü için teşekkürler: https://github.com/arpan45/simple-quiz-vue

## Azure'a dağıtım

Başlamanıza yardımcı olacak adım adım kılavuz:

1. Bir GitHub deposunu çatallayın
Statik web uygulamanızın kodunun GitHub deponuzda olduğundan emin olun. Bu depoyu çatallayın.

2. Azure Static Web App oluşturma
- Bir [Azure hesabı](https://azure.microsoft.com/)
- Şuraya gidin: [Azure portalı](https://portal.azure.com) 
- “Kaynak oluştur”a tıklayın ve “Static Web App” araması yapın.
- “Oluştur”a tıklayın.

3. Static Web App'i yapılandırma
- Temel Bilgiler: Abonelik: Azure aboneliğinizi seçin.
- Kaynak Grubu: Yeni bir kaynak grubu oluşturun veya mevcut bir grubu kullanın.
- Ad: Statik web uygulamanız için bir ad belirtin.
- Bölge: Kullanıcılarınıza en yakın bölgeyi seçin.

- #### Dağıtım Ayrıntıları:
- Kaynak: “GitHub”ı seçin.
- GitHub Hesabı: Azure'ın GitHub hesabınıza erişmesine izin verin.
- Kuruluş: GitHub kuruluşunuzu seçin.
- Depo: Statik web uygulamanızı içeren depoyu seçin.
- Dal: Dağıtım yapmak istediğiniz dalı seçin.

- #### Derleme Ayrıntıları:
- Derleme Ön Ayarları: Uygulamanızın oluşturulduğu çerçeveyi seçin (ör. React, Angular, Vue vb.).
- Uygulama Konumu: Uygulama kodunuzu içeren klasörü belirtin (ör. / kök dizindeyse).
- API Konumu: Bir API'niz varsa konumunu belirtin (isteğe bağlı).
- Çıktı Konumu: Derleme çıktısının oluşturulduğu klasörü belirtin (ör. build veya dist).

4. Gözden Geçir ve Oluştur
Ayarlarınızı gözden geçirin ve “Oluştur”a tıklayın. Azure gerekli kaynakları ayarlayacak ve deponuzda bir GitHub Actions iş akışı oluşturacaktır.

5. GitHub Actions İş Akışı
Azure, deponuzda otomatik olarak bir GitHub Actions iş akışı dosyası oluşturacaktır (.github/workflows/azure-static-web-apps-<name>.yml). Bu iş akışı derleme ve dağıtım sürecini yönetecektir.

6. Dağıtımı izleme
GitHub deponuzdaki “Actions” sekmesine gidin.
Çalışan bir iş akışı görmeniz gerekir. Bu iş akışı statik web uygulamanızı Azure'da derleyip dağıtacaktır.
İş akışı tamamlandığında uygulamanız sağlanan Azure URL'sinde yayında olacaktır.

### Örnek iş akışı dosyası

GitHub Actions iş akışı dosyasının nasıl görünebileceğine dair bir örnek:
name: Azure Static Web Apps CI/CD
```
on:
  push:
    branches:
      - main
  pull_request:
    types: [opened, synchronize, reopened, closed]
    branches:
      - main

jobs:
  build_and_deploy_job:
    runs-on: ubuntu-latest
    name: Build and Deploy Job
    steps:
      - uses: actions/checkout@v2
      - name: Build And Deploy
        id: builddeploy
        uses: Azure/static-web-apps-deploy@v1
        with:
          azure_static_web_apps_api_token: ${{ secrets.AZURE_STATIC_WEB_APPS_API_TOKEN }}
          repo_token: ${{ secrets.GITHUB_TOKEN }}
          action: "upload"
          app_location: "/quiz-app" # App source code path
          api_location: ""API source code path optional
          output_location: "dist" #Built app content directory - optional
```

### Ek Kaynaklar
- [Azure Static Web Apps Belgeleri](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions Belgeleri](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->