# मशीन लर्निंग के लिए प्रतिगमन मॉडल
## क्षेत्रीय विषय: उत्तरी अमेरिका में कद्दू की कीमतों के प्रतिगमन मॉडल 🎃

उत्तरी अमेरिका में, हैलोवीन के लिए अक्सर कद्दुओं को डरावने चेहरों में तराशा जाता है। आइए, इन आकर्षक सब्ज़ियों के बारे में और जानें!

![जैक-ओ-लैंटर्न](../../../translated_images/hi/jack-o-lanterns.181c661a9212457d.webp)
> फ़ोटो: <a href="https://unsplash.com/@teutschmann?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Beth Teutschmann</a> ने <a href="https://unsplash.com/s/photos/jack-o-lanterns?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
## आप क्या सीखेंगे

[![प्रतिगमन का परिचय](https://img.youtube.com/vi/5QnJtDad4iQ/0.jpg)](https://youtu.be/5QnJtDad4iQ "Regression Introduction video - Click to Watch!")
> 🎥 इस पाठ के संक्षिप्त परिचय वीडियो के लिए ऊपर दी गई तस्वीर पर क्लिक करें

इस अनुभाग के पाठों में मशीन लर्निंग के संदर्भ में प्रतिगमन के प्रकार शामिल हैं। प्रतिगमन मॉडल यह निर्धारित करने में मदद कर सकते हैं कि _संबंध_ चरों के बीच क्या है। इस प्रकार का मॉडल लंबाई, तापमान या उम्र जैसे मानों का पूर्वानुमान लगा सकता है और डेटा बिंदुओं का विश्लेषण करते हुए चरों के बीच संबंधों को उजागर कर सकता है।

इस पाठ-श्रृंखला में, आप रैखिक और लॉजिस्टिक प्रतिगमन के बीच के अंतर और यह जानेंगे कि कब एक को दूसरे पर प्राथमिकता देनी चाहिए।

[![शुरुआती लोगों के लिए ML - मशीन लर्निंग के प्रतिगमन मॉडलों का परिचय](https://img.youtube.com/vi/XA3OaoW86R8/0.jpg)](https://youtu.be/XA3OaoW86R8 "ML for beginners - Introduction to Regression models for Machine Learning")

> 🎥 प्रतिगमन मॉडलों के परिचय वाले संक्षिप्त वीडियो के लिए ऊपर दी गई तस्वीर पर क्लिक करें।

पाठों के इस समूह में, आप मशीन लर्निंग के कार्य शुरू करने की तैयारी करेंगे। इसमें नोटबुक प्रबंधित करने के लिए Visual Studio Code को कॉन्फ़िगर करना शामिल है—यह डेटा वैज्ञानिकों का आम कार्य-परिवेश है। आप मशीन लर्निंग की लाइब्रेरी Scikit-learn के बारे में जानेंगे और इस अध्याय में प्रतिगमन मॉडलों पर ध्यान केंद्रित करते हुए अपने पहले मॉडल बनाएँगे।

> ऐसे उपयोगी लो-कोड टूल उपलब्ध हैं जो प्रतिगमन मॉडलों के साथ काम करना सीखने में आपकी मदद कर सकते हैं। इस काम के लिए आज़माएँ [Azure ML](https://docs.microsoft.com/learn/modules/create-regression-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

### पाठ

1. [काम के औज़ार](1-Tools/README.md)
2. [डेटा प्रबंधन](2-Data/README.md)
3. [रैखिक और बहुपद प्रतिगमन](3-Linear/README.md)
4. [लॉजिस्टिक प्रतिगमन](4-Logistic/README.md)

---
### आभार

“प्रतिगमन के साथ ML” ♥️ के साथ लिखा गया है [Jen Looper](https://twitter.com/jenlooper)

♥️ प्रश्नोत्तरी में योगदान देने वालों में शामिल हैं: [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan) और [Ornella Altunyan](https://twitter.com/ornelladotcom)

कद्दू का डेटासेट सुझाया गया है [Kaggle पर इस परियोजना द्वारा](https://www.kaggle.com/usda/a-year-of-pumpkin-prices) और इसका डेटा लिया गया है [Specialty Crops Terminal Markets Standard Reports](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) जो संयुक्त राज्य अमेरिका के कृषि विभाग द्वारा वितरित की जाती हैं। वितरण को सामान्य करने के लिए हमने किस्म के आधार पर रंग से जुड़े कुछ बिंदु जोड़े हैं। यह डेटा सार्वजनिक डोमेन में है।

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->