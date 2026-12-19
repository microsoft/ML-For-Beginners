# क्विझ

हे क्विझ ML अभ्यासक्रमासाठी व्याख्यानापूर्वी आणि व्याख्यानानंतर घेतले जाणारे क्विझ आहेत, येथे https://aka.ms/ml-beginners

## प्रोजेक्ट सेटअप

```
npm ci
```

Node.js 22.12 किंवा त्यानंतरची आवृत्ती वापरा. हे अॅप Vue 3, Vue Router 4, Vue I18n 11 वापरते,
आणि Vite वापरते. प्रोडक्शन आउटपुट येथेच राहते `dist`.

### डेव्हलपमेंटसाठी कंपाइल आणि हॉट-रीलोड करते

```
npm run serve
```

### प्रोडक्शनसाठी कंपाइल आणि मिनिफाय करते

```
npm run build
```

### फाइल्सचे लिंट करते

```
npm run lint
```

वापरा `npm run lint -- --fix` स्वयंचलित दुरुस्त्या लागू करण्यासाठी.

### क्विझ डेटा आणि लोकेल फॉलबॅक तपासते

```
npm test
```

GitHub Actions वर्कफ्लोमध्ये Node 26 वापरले जाते.

### कॉन्फिगरेशन सानुकूलित करा

पहा [Vite कॉन्फिगरेशन संदर्भ](https://vite.dev/config/). उपडिरेक्टरीमध्ये डिप्लॉयमेंटसाठी
बिल्ड करताना `npm run build -- --base=/your-path/` कॉन्फिगर करा
तुमच्या होस्टला `index.html` क्लायंट-साइड रूट्ससाठी, जसे की `/quiz/1`.

श्रेय: या क्विझ अॅपच्या मूळ आवृत्तीसाठी धन्यवाद: https://github.com/arpan45/simple-quiz-vue

## Azure वर डिप्लॉय करणे

सुरुवात करण्यासाठी येथे चरण-दर-चरण मार्गदर्शक आहे:

1. GitHub रेपॉझिटरीचा फोर्क तयार करा
तुमच्या स्टॅटिक वेब अॅपचा कोड GitHub रेपॉझिटरीमध्ये असल्याची खात्री करा. या रेपॉझिटरीचा फोर्क तयार करा.

2. Azure Static Web App तयार करा
- तयार करा [Azure खाते](https://azure.microsoft.com/)
- येथे जा [Azure पोर्टल](https://portal.azure.com) 
- “Create a resource” वर क्लिक करा आणि “Static Web App” शोधा.
- “Create” वर क्लिक करा.

3. Static Web App कॉन्फिगर करा
- मूलभूत माहिती: सदस्यता: तुमची Azure सदस्यता निवडा.
- रिसोर्स ग्रुप: नवीन रिसोर्स ग्रुप तयार करा किंवा विद्यमान ग्रुप वापरा.
- नाव: तुमच्या स्टॅटिक वेब अॅपसाठी नाव द्या.
- प्रदेश: तुमच्या वापरकर्त्यांच्या सर्वात जवळचा प्रदेश निवडा.

- #### डिप्लॉयमेंट तपशील:
- स्रोत: “GitHub” निवडा.
- GitHub खाते: तुमच्या GitHub खात्यात प्रवेश करण्यासाठी Azure ला अधिकृत करा.
- संस्था: तुमची GitHub संस्था निवडा.
- रेपॉझिटरी: तुमचे स्टॅटिक वेब अॅप असलेली रेपॉझिटरी निवडा.
- शाखा: तुम्हाला ज्या शाखेतून डिप्लॉय करायचे आहे ती निवडा.

- #### बिल्ड तपशील:
- बिल्ड प्रीसेट्स: तुमचे अॅप ज्या फ्रेमवर्कमध्ये तयार केले आहे ते निवडा (उदा., React, Angular, Vue इ.).
- अॅपचे स्थान: तुमच्या अॅपचा कोड असलेले फोल्डर निर्दिष्ट करा (उदा., / तो रूटमध्ये असल्यास).
- API चे स्थान: तुमच्याकडे API असल्यास, त्याचे स्थान निर्दिष्ट करा (पर्यायी).
- आउटपुटचे स्थान: बिल्ड आउटपुट तयार होणारे फोल्डर निर्दिष्ट करा (उदा., build किंवा dist).

4. पुनरावलोकन करा आणि तयार करा
तुमच्या सेटिंग्जचे पुनरावलोकन करा आणि “Create” वर क्लिक करा. Azure आवश्यक रिसोर्सेस सेट अप करेल आणि तुमच्या रेपॉझिटरीमध्ये GitHub Actions वर्कफ्लो तयार करेल.

5. GitHub Actions वर्कफ्लो
Azure तुमच्या रेपॉझिटरीमध्ये GitHub Actions वर्कफ्लो फाइल आपोआप तयार करेल (.github/workflows/azure-static-web-apps-<name>.yml). हा वर्कफ्लो बिल्ड आणि डिप्लॉयमेंट प्रक्रिया हाताळेल.

6. डिप्लॉयमेंटचे निरीक्षण करा
तुमच्या GitHub रेपॉझिटरीतील “Actions” टॅबवर जा.
तिथे वर्कफ्लो चालू असल्याचे दिसेल. हा वर्कफ्लो तुमचे स्टॅटिक वेब अॅप बिल्ड करून Azure वर डिप्लॉय करेल.
वर्कफ्लो पूर्ण झाल्यावर, दिलेल्या Azure URL वर तुमचे अॅप उपलब्ध होईल.

### वर्कफ्लो फाइलचे उदाहरण

GitHub Actions वर्कफ्लो फाइल कशी दिसू शकते, याचे उदाहरण येथे आहे:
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

### अतिरिक्त संसाधने
- [Azure Static Web Apps दस्तऐवजीकरण](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions दस्तऐवजीकरण](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
हा दस्तऐवज AI भाषांतर सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) चा वापर करून अनुवादित केला आहे. जरी आम्ही अचूकतेसाठी प्रयत्न करतो, तरी कृपया लक्षात घ्या की स्वयंचलित भाषांतरांमध्ये त्रुटी किंवा अचूकतेची कमतरता असू शकते. मूळ दस्तऐवज त्याच्या मूळ भाषेत अधिकृत स्रोत मानला पाहिजे. महत्त्वाची माहिती असल्यास, व्यावसायिक मानवी भाषांतराची शिफारस केली जाते. या भाषांतराच्या वापरामुळे उद्भवणाऱ्या कोणत्याही गैरसमज किंवा चुकीच्या अर्थलावणीसाठी आम्ही जबाबदार नाही.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->