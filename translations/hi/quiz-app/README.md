# क्विज़

ये ML पाठ्यक्रम के व्याख्यान-पूर्व और व्याख्यान-पश्चात क्विज़ हैं, जो https://aka.ms/ml-beginners

## प्रोजेक्ट सेटअप

```
npm ci
```

Node.js 22.12 या इससे नया संस्करण इस्तेमाल करें। ऐप Vue 3, Vue Router 4, Vue I18n 11 का इस्तेमाल करता है,
और Vite का। इसका प्रोडक्शन आउटपुट इसमें ही रहता है `dist`.

### डेवलपमेंट के लिए कंपाइल करता है और हॉट-रीलोड करता है

```
npm run serve
```

### प्रोडक्शन के लिए कंपाइल करता है और मिनिफ़ाई करता है

```
npm run build
```

### फ़ाइलों की लिंटिंग करता है

```
npm run lint
```

इस्तेमाल करें `npm run lint -- --fix` स्वचालित सुधार लागू करने के लिए।

### क्विज़ डेटा और लोकेल फ़ॉलबैक की जाँच करता है

```
npm test
```

GitHub Actions वर्कफ़्लो Node 26 का इस्तेमाल करता है।

### कॉन्फ़िगरेशन को अनुकूलित करें

देखें [Vite कॉन्फ़िगरेशन संदर्भ](https://vite.dev/config/)। डिप्लॉयमेंट के लिए
सबडायरेक्टरी के अंतर्गत, इससे बिल्ड करें `npm run build -- --base=/your-path/` और कॉन्फ़िगर करें
अपने होस्ट को, ताकि वह सर्व करे `index.html` क्लाइंट-साइड रूट, जैसे `/quiz/1`.

श्रेय: इस क्विज़ ऐप के मूल संस्करण के लिए धन्यवाद: https://github.com/arpan45/simple-quiz-vue

## Azure पर डिप्लॉय करना

शुरू करने में आपकी मदद के लिए चरण-दर-चरण मार्गदर्शिका:

1. GitHub Repository को फ़ोर्क करें
सुनिश्चित करें कि आपका स्टैटिक वेब ऐप कोड आपकी GitHub रिपॉज़िटरी में है। इस रिपॉज़िटरी को फ़ोर्क करें।

2. Azure Static Web App बनाएँ
- एक [Azure खाता](https://azure.microsoft.com/)
- पर जाएँ [Azure पोर्टल](https://portal.azure.com) 
- “Create a resource” पर क्लिक करें और “Static Web App” खोजें।
- “Create” पर क्लिक करें।

3. Static Web App कॉन्फ़िगर करें
- मूलभूत जानकारी: सदस्यता: अपनी Azure सदस्यता चुनें।
- रिसोर्स ग्रुप: नया रिसोर्स ग्रुप बनाएँ या किसी मौजूदा समूह का इस्तेमाल करें।
- नाम: अपने स्टैटिक वेब ऐप के लिए एक नाम दें।
- क्षेत्र: अपने उपयोगकर्ताओं के सबसे नज़दीकी क्षेत्र को चुनें।

- #### डिप्लॉयमेंट विवरण:
- स्रोत: “GitHub” चुनें।
- GitHub खाता: Azure को अपने GitHub खाते तक पहुँचने की अनुमति दें।
- संगठन: अपना GitHub संगठन चुनें।
- रिपॉज़िटरी: वह रिपॉज़िटरी चुनें जिसमें आपका स्टैटिक वेब ऐप है।
- शाखा: वह शाखा चुनें जिससे आप डिप्लॉय करना चाहते हैं।

- #### बिल्ड विवरण:
- बिल्ड प्रीसेट: वह फ़्रेमवर्क चुनें जिससे आपका ऐप बनाया गया है (जैसे, React, Angular, Vue आदि।).
- ऐप का स्थान: अपने ऐप कोड वाला फ़ोल्डर बताएँ (जैसे, / अगर वह रूट में है).
- API का स्थान: अगर आपके पास API है, तो उसका स्थान बताएँ (वैकल्पिक).
- आउटपुट का स्थान: वह फ़ोल्डर बताएँ जहाँ बिल्ड आउटपुट जनरेट होता है (जैसे, build या dist).

4. समीक्षा करें और बनाएँ
अपनी सेटिंग की समीक्षा करें और “Create” पर क्लिक करें। Azure आवश्यक संसाधन सेट करेगा और आपकी रिपॉज़िटरी में GitHub Actions वर्कफ़्लो बनाएगा।

5. GitHub Actions वर्कफ़्लो
Azure आपकी रिपॉज़िटरी में अपने-आप एक GitHub Actions वर्कफ़्लो फ़ाइल बनाएगा (.github/workflows/azure-static-web-apps-<name>.yml)। यह वर्कफ़्लो बिल्ड और डिप्लॉयमेंट प्रक्रिया संभालेगा।

6. डिप्लॉयमेंट की निगरानी करें
अपनी GitHub रिपॉज़िटरी में “Actions” टैब पर जाएँ।
आपको एक चलता हुआ वर्कफ़्लो दिखना चाहिए। यह वर्कफ़्लो आपका स्टैटिक वेब ऐप बिल्ड करके Azure पर डिप्लॉय करेगा।
वर्कफ़्लो पूरा होने पर, आपका ऐप दिए गए Azure URL पर लाइव होगा।

### वर्कफ़्लो फ़ाइल का उदाहरण

GitHub Actions वर्कफ़्लो फ़ाइल कैसी दिख सकती है, इसका एक उदाहरण यहाँ है:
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

### अतिरिक्त संसाधन
- [Azure Static Web Apps दस्तावेज़](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions दस्तावेज़](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->