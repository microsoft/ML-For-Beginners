# क्विजहरू

यी क्विजहरू ML पाठ्यक्रमका व्याख्यानअघिका र व्याख्यानपछिका क्विजहरू हुन्, जुन यहाँ उपलब्ध छन् https://aka.ms/ml-beginners

## परियोजना सेटअप

```
npm ci
```

Node.js 22.12 वा नयाँ संस्करण प्रयोग गर्नुहोस्। यस एपले Vue 3, Vue Router 4, Vue I18n 11,
र Vite प्रयोग गर्छ। यसको उत्पादन आउटपुट अझै पनि यहाँ रहन्छ `dist`.

### विकासका लागि कम्पाइल गर्ने र हट-रिलोड गर्ने

```
npm run serve
```

### उत्पादनका लागि कम्पाइल गर्ने र मिनिफाइ गर्ने

```
npm run build
```

### फाइलहरूमा लिन्ट चलाउने

```
npm run lint
```

प्रयोग गर्नुहोस् `npm run lint -- --fix` स्वचालित सुधारहरू लागू गर्न।

### क्विज डेटा र लोकेल फलब्याक जाँच गर्ने

```
npm test
```

GitHub Actions वर्कफ्लोले Node 26 प्रयोग गर्छ।

### कन्फिगरेसन अनुकूलित गर्नुहोस्

हेर्नुहोस् [Vite कन्फिगरेसन सन्दर्भ](https://vite.dev/config/)। उपनिर्देशिकाअन्तर्गत डिप्लोय गर्न
यस्तो गरेर बिल्ड गर्नुहोस् `npm run build -- --base=/your-path/` र कन्फिगर गर्नुहोस्
तपाईंको होस्टले सेवा दिन `index.html` क्लाइन्ट-साइड रुटहरूका लागि, जस्तै `/quiz/1`.

श्रेय: यो क्विज एपको मूल संस्करणका लागि धन्यवाद: https://github.com/arpan45/simple-quiz-vue

## Azure मा डिप्लोय गर्ने

सुरु गर्न मद्दत गर्ने चरणबद्ध मार्गदर्शिका यहाँ छ:

1. GitHub रिपोजिटरी फोर्क गर्नुहोस्
तपाईंको स्थिर वेब एपको कोड GitHub रिपोजिटरीमा छ भनी सुनिश्चित गर्नुहोस्। यो रिपोजिटरी फोर्क गर्नुहोस्।

2. Azure Static Web App सिर्जना गर्नुहोस्
- एउटा [Azure खाता](https://azure.microsoft.com/)
- खोल्नुहोस् [Azure पोर्टल](https://portal.azure.com) 
- “Create a resource” मा क्लिक गर्नुहोस् र “Static Web App” खोज्नुहोस्।
- “Create” मा क्लिक गर्नुहोस्।

3. Static Web App कन्फिगर गर्नुहोस्
- आधारभूत विवरण: सदस्यता: आफ्नो Azure सदस्यता छान्नुहोस्।
- स्रोत समूह: नयाँ स्रोत समूह सिर्जना गर्नुहोस् वा पहिलेको प्रयोग गर्नुहोस्।
- नाम: आफ्नो स्थिर वेब एपका लागि नाम दिनुहोस्।
- क्षेत्र: आफ्ना प्रयोगकर्ताको सबैभन्दा नजिकको क्षेत्र छान्नुहोस्।

- #### डिप्लोयमेन्ट विवरण:
- स्रोत: “GitHub” छान्नुहोस्।
- GitHub खाता: Azure लाई तपाईंको GitHub खातामा पहुँच दिन अनुमति दिनुहोस्।
- संस्था: आफ्नो GitHub संस्था छान्नुहोस्।
- रिपोजिटरी: तपाईंको स्थिर वेब एप भएको रिपोजिटरी छान्नुहोस्।
- शाखा: डिप्लोय गर्न चाहेको शाखा छान्नुहोस्।

- #### बिल्ड विवरण:
- बिल्ड प्रिसेटहरू: तपाईंको एप बनाइएको फ्रेमवर्क छान्नुहोस् (जस्तै, React, Angular, Vue आदि।).
- एपको स्थान: तपाईंको एपको कोड भएको फोल्डर निर्दिष्ट गर्नुहोस् (जस्तै, / यदि यो रुटमा छ भने).
- API को स्थान: तपाईंसँग API छ भने, यसको स्थान निर्दिष्ट गर्नुहोस् (वैकल्पिक).
- आउटपुटको स्थान: बिल्ड आउटपुट तयार हुने फोल्डर निर्दिष्ट गर्नुहोस् (जस्तै, build वा dist).

4. समीक्षा गरेर सिर्जना गर्नुहोस्
आफ्ना सेटिङहरू जाँच्नुहोस् र “Create” मा क्लिक गर्नुहोस्। Azure ले आवश्यक स्रोतहरू सेटअप गर्नेछ र तपाईंको रिपोजिटरीमा GitHub Actions वर्कफ्लो सिर्जना गर्नेछ।

5. GitHub Actions वर्कफ्लो
Azure ले तपाईंको रिपोजिटरीमा GitHub Actions वर्कफ्लो फाइल स्वतः सिर्जना गर्नेछ (.github/workflows/azure-static-web-apps-<name>.yml)। यो वर्कफ्लोले बिल्ड र डिप्लोयमेन्ट प्रक्रिया सम्हाल्नेछ।

6. डिप्लोयमेन्ट अनुगमन गर्नुहोस्
आफ्नो GitHub रिपोजिटरीको “Actions” ट्याबमा जानुहोस्।
तपाईंले चलिरहेको वर्कफ्लो देख्नुपर्नेछ। यो वर्कफ्लोले तपाईंको स्थिर वेब एप बिल्ड गरेर Azure मा डिप्लोय गर्नेछ।
वर्कफ्लो पूरा भएपछि, तपाईंको एप दिइएको Azure URL मा लाइभ हुनेछ।

### उदाहरण वर्कफ्लो फाइल

GitHub Actions वर्कफ्लो फाइल यस्तो देखिन सक्छ:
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

### थप स्रोतहरू
- [Azure Static Web Apps कागजात](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions कागजात](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
यो दस्तावेज़ AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) प्रयोग गरेर अनुवाद गरिएको हो। हामी सही हुन प्रयास गर्छौं, तर कृपया जानकार हुनुस् कि स्वचालित अनुवादमा त्रुटिहरू वा अशुद्धताहरू हुन सक्छन्। मूल दस्तावेज़ यसको मूल भाषामा आधिकारिक स्रोत मानिनुपर्छ। महत्वपूर्ण जानकारीका लागि व्यावसायिक मानव अनुवाद सिफारिस गरिन्छ। यस अनुवादको प्रयोगबाट उत्पन्न कुनै पनि गलत बुझाइ वा त्रुटिको लागि हामी जिम्मेवार छैनौं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->