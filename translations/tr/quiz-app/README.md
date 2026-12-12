# Kısa Sınavlar

Bu kısa sınavlar, ML müfredatının ders öncesi ve sonrası kısa sınavlarıdır; şu adreste bulunur: https://aka.ms/ml-beginners

## Proje kurulumu

```
npm ci
```

Uygulama Vue 3, Vue Router 4, Vue I18n 11,
ve Vite kullanır. Üretim çıktısı şurada kalır: `dist`.

### Geliştirme için derler ve sıcak yeniden yükleme yapar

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

### Kısa sınav verilerini ve yerel ayar yedeklemesini denetler

```
npm test
```

### Yapılandırmayı özelleştirme

Şuraya bakın: [Vite yapılandırma başvurusu](https://vite.dev/config/). Bir alt dizine dağıtım yapmak için
şu komutla derleyin: `npm run build -- --base=/your-path/` ve şunları sunacak şekilde yapılandırın:
barındırıcınızı, örneğin `index.html` gibi istemci tarafı rotalar için `/quiz/1`.

Katkıda bulunanlar: Bu kısa sınav uygulamasının özgün sürümü için teşekkürler: https://github.com/arpan45/simple-quiz-vue

## Azure'a dağıtım

Başlamanıza yardımcı olacak adım adım kılavuz:

1. Bir GitHub deposunu çatallayın
Statik web uygulamanızın kodunun GitHub deponuzda olduğundan emin olun. Bu depoyu çatallayın.

2. Azure Statik Web Uygulaması oluşturun
- Bir [Azure hesabı oluşturun](http://azure.microsoft.com)
- Şuraya gidin: [Azure portalı](https://portal.azure.com) 
- “Kaynak oluştur”a tıklayın ve “Statik Web Uygulaması”nı arayın.
- “Oluştur”a tıklayın.

3. Statik Web Uygulamasını yapılandırın
- Temel Bilgiler: Abonelik: Azure aboneliğinizi seçin.
- Kaynak Grubu: Yeni bir kaynak grubu oluşturun veya mevcut olanı kullanın.
- Ad: Statik web uygulamanız için bir ad girin.
- Bölge: Kullanıcılarınıza en yakın bölgeyi seçin.

- #### Dağıtım Ayrıntıları:
- Kaynak: “GitHub”ı seçin.
- GitHub Hesabı: Azure'a GitHub hesabınıza erişme yetkisi verin.
- Kuruluş: GitHub kuruluşunuzu seçin.
- Depo: Statik web uygulamanızı içeren depoyu seçin.
- Dal: Dağıtım yapmak istediğiniz dalı seçin.

- #### Derleme Ayrıntıları:
- Derleme Ön Ayarları: Uygulamanızın oluşturulduğu çerçeveyi seçin (ör. React, Angular, Vue vb.).
- Uygulama Konumu: Uygulama kodunuzun bulunduğu klasörü belirtin (ör. / kök dizindeyse).
- API Konumu: API'niz varsa konumunu belirtin (isteğe bağlı).
- Çıktı Konumu: Derleme çıktısının oluşturulduğu klasörü belirtin (ör. build veya dist).

4. Gözden Geçir ve Oluştur
Ayarlarınızı gözden geçirin ve “Oluştur”a tıklayın. Azure gerekli kaynakları ayarlayacak ve deponuzda bir GitHub Actions iş akışı oluşturacaktır.

5. GitHub Actions İş Akışı
Azure, deponuzda otomatik olarak bir GitHub Actions iş akışı dosyası oluşturacaktır: (.github/workflows/azure-static-web-apps-<name>.yml). Bu iş akışı derleme ve dağıtım sürecini yönetecektir.

6. Dağıtımı izleyin
GitHub deponuzdaki “Actions” sekmesine gidin.
Çalışan bir iş akışı görmelisiniz. Bu iş akışı statik web uygulamanızı derleyip Azure'a dağıtacaktır.
İş akışı tamamlandığında uygulamanız sağlanan Azure URL'sinde yayında olacaktır.

### Örnek İş Akışı Dosyası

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
- [Azure Statik Web Uygulamaları Belgeleri](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions Belgeleri](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->