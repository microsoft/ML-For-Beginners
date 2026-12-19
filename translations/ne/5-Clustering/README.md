# मेशिन लर्निङका लागि क्लस्टरिङ मोडेलहरू

क्लस्टरिङ मेशिन लर्निङको एउटा कार्य हो, जसमा एकअर्कासँग मिल्दोजुल्दो वस्तुहरू खोजेर तिनलाई क्लस्टर भनिने समूहहरूमा राखिन्छ। मेशिन लर्निङका अन्य विधिभन्दा क्लस्टरिङ फरक हुनुको कारण यसमा सबै कुरा स्वचालित रूपमा हुन्छ; वास्तवमा, यो सुपरभाइज्ड लर्निङको ठीक विपरीत हो भन्नु उचित हुन्छ।

## क्षेत्रीय विषय: नाइजेरियाली श्रोताको सङ्गीत रुचिका लागि क्लस्टरिङ मोडेलहरू 🎧

नाइजेरियाका विविध श्रोताहरूको सङ्गीत रुचि पनि विविध छ। Spotify बाट स्क्र्याप गरिएको डेटा प्रयोग गरेर (बाट प्रेरित [यो लेख](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), नाइजेरियामा लोकप्रिय केही सङ्गीत हेरौँ। यो डेटासेटमा विभिन्न गीतहरूको ‘नाच्न मिल्नेपन’ स्कोर, ‘ध्वनिकता’, ध्वनिको चर्कोपन, ‘वाक्-विशेषता’, लोकप्रियता र ऊर्जा सम्बन्धी डेटा समावेश छ। यस डेटामा ढाँचाहरू पत्ता लगाउन रोचक हुनेछ!

![एउटा रेकर्ड प्लेयर](../../../translated_images/ne/turntable.f2b86b13c53302dc.webp)

> तस्बिर खिच्ने <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> द्वारा <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash मा</a>
  
पाठहरूको यस शृङ्खलामा, तपाईंले क्लस्टरिङ प्रविधिहरू प्रयोग गरेर डेटाको विश्लेषण गर्ने नयाँ तरिकाहरू पत्ता लगाउनुहुनेछ। तपाईंको डेटासेटमा लेबलहरू नभएको अवस्थामा क्लस्टरिङ विशेष रूपमा उपयोगी हुन्छ। यदि लेबलहरू छन् भने, अघिल्ला पाठहरूमा सिक्नुभएका वर्गीकरण प्रविधिहरू बढी उपयोगी हुन सक्छन्। तर लेबल नभएको डेटालाई समूहमा राख्न खोज्दा, ढाँचाहरू पत्ता लगाउन क्लस्टरिङ उत्कृष्ट तरिका हो।

> क्लस्टरिङ मोडेलहरूसँग काम गर्न सिक्न मद्दत गर्ने उपयोगी लो-कोड उपकरणहरू छन्। यो कार्यका लागि [Azure ML प्रयोग गर्नुहोस्](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## पाठहरू

1. [क्लस्टरिङको परिचय](1-Visualize/README.md)
2. [K-Means क्लस्टरिङ](2-K-Means/README.md)

## आभार

यी पाठहरू 🎶 सहित लेखेका हुन् [Jen Looper](https://www.twitter.com/jenlooper) उपयोगी समीक्षा गरेका हुन् [Rishit Dagli](https://twitter.com/rishit_dagli) र [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

यो [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) डेटासेट Kaggle बाट लिइएको हो र Spotify बाट स्क्र्याप गरिएको थियो।

यो पाठ तयार गर्न सहयोगी भएका उपयोगी K-Means उदाहरणहरूमा यो [आइरिस अन्वेषण](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), यो [परिचयात्मक नोटबुक](https://www.kaggle.com/prashant111/k-means-clustering-with-python)र Kaggle प्रयोगकर्ता ankandash को काल्पनिक NGO उदाहरण समावेश छन्, जुन अहिले उपलब्ध छैन।

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
यो दस्तावेज़ AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) प्रयोग गरेर अनुवाद गरिएको हो। हामी सही हुन प्रयास गर्छौं, तर कृपया जानकार हुनुस् कि स्वचालित अनुवादमा त्रुटिहरू वा अशुद्धताहरू हुन सक्छन्। मूल दस्तावेज़ यसको मूल भाषामा आधिकारिक स्रोत मानिनुपर्छ। महत्वपूर्ण जानकारीका लागि व्यावसायिक मानव अनुवाद सिफारिस गरिन्छ। यस अनुवादको प्रयोगबाट उत्पन्न कुनै पनि गलत बुझाइ वा त्रुटिको लागि हामी जिम्मेवार छैनौं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->