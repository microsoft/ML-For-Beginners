# मशीन लर्निंग के लिए क्लस्टरिंग मॉडल

क्लस्टरिंग मशीन लर्निंग का एक ऐसा कार्य है जिसमें एक-दूसरे से मिलती-जुलती वस्तुओं को ढूँढ़कर उन्हें क्लस्टर नाम के समूहों में रखा जाता है। क्लस्टरिंग को मशीन लर्निंग के अन्य तरीकों से अलग करने वाली बात यह है कि इसमें सब कुछ अपने-आप होता है। वास्तव में, यह कहना उचित होगा कि यह सुपरवाइज़्ड लर्निंग के ठीक उलट है।

## क्षेत्रीय विषय: नाइजीरियाई श्रोताओं की संगीत पसंद के लिए क्लस्टरिंग मॉडल 🎧

नाइजीरिया के विविध श्रोताओं की संगीत पसंद भी विविध है। Spotify से स्क्रैप किए गए डेटा का इस्तेमाल करके (से प्रेरित [इस लेख](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421))में, आइए नाइजीरिया में लोकप्रिय कुछ संगीत पर नज़र डालें। इस डेटासेट में विभिन्न गीतों के 'डांस करने की क्षमता' स्कोर, 'ध्वनिकता', तेज़ आवाज़, 'बोलने की मात्रा', लोकप्रियता और ऊर्जा से जुड़ा डेटा शामिल है। इस डेटा में पैटर्न खोजना दिलचस्प होगा!

![एक टर्नटेबल](../../../translated_images/hi/turntable.f2b86b13c53302dc.webp)

> फ़ोटो: <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> पर <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
पाठों की इस शृंखला में, आप क्लस्टरिंग तकनीकों का उपयोग करके डेटा का विश्लेषण करने के नए तरीके जानेंगे। जब आपके डेटासेट में लेबल न हों, तब क्लस्टरिंग विशेष रूप से उपयोगी होती है। यदि उसमें लेबल मौजूद हैं, तो पिछले पाठों में सीखी गई वर्गीकरण तकनीकें अधिक उपयोगी हो सकती हैं। लेकिन जब आप बिना लेबल वाले डेटा को समूहों में बाँटना चाहते हैं, तो पैटर्न खोजने के लिए क्लस्टरिंग एक शानदार तरीका है।

> कुछ उपयोगी लो-कोड टूल हैं जो क्लस्टरिंग मॉडल के साथ काम करना सीखने में आपकी मदद कर सकते हैं। इस काम के लिए आज़माएँ [Azure ML](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## पाठ

1. [क्लस्टरिंग का परिचय](1-Visualize/README.md)
2. [K-Means क्लस्टरिंग](2-K-Means/README.md)

## आभार

इन पाठों को 🎶 के साथ लिखा [Jen Looper](https://www.twitter.com/jenlooper) और उपयोगी समीक्षाएँ कीं [Rishit Dagli](https://twitter.com/rishit_dagli) और [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

यह [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) डेटासेट Kaggle से लिया गया था और Spotify से स्क्रैप किया गया था।

इस पाठ को तैयार करने में मददगार K-Means के उपयोगी उदाहरणों में यह शामिल है: [आइरिस डेटा की पड़ताल](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering); यह [परिचयात्मक नोटबुक](https://www.kaggle.com/prashant111/k-means-clustering-with-python); और Kaggle उपयोगकर्ता ankandash का एक काल्पनिक NGO उदाहरण, जो अब उपलब्ध नहीं है।

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->