# आफ्नो ML मोडेल प्रयोग गर्न वेब एप बनाउनुहोस्

यस पाठ्यक्रमको यस खण्डमा, तपाईंलाई लागू ML विषयबारे परिचय गराइनेछ: आफ्नो Scikit-learn मोडेललाई वेब अनुप्रयोगभित्र पूर्वानुमान गर्न प्रयोग गर्न सकिने फाइलका रूपमा कसरी सुरक्षित गर्ने। मोडेल सुरक्षित गरेपछि, Flask मा बनाइएको वेब एपमा त्यसलाई कसरी प्रयोग गर्ने भनेर सिक्नुहुनेछ। सुरुमा UFO देखिएका घटनासम्बन्धी केही डेटा प्रयोग गरेर एउटा मोडेल बनाउनुहुनेछ! त्यसपछि, तपाईंले एउटा वेब एप बनाउनुहुनेछ, जसमा UFO देखिएको खबर कुन देशबाट आएको हो भनेर पूर्वानुमान गर्न अक्षांश र देशान्तरसहित सेकेन्डको सङ्ख्या प्रविष्ट गर्न सकिनेछ।

![UFO पार्किङ](../../../translated_images/ne/ufo.9e787f5161da9d4d.webp)

तस्बिर: <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> मा <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## पाठहरू

1. [वेब एप बनाउनुहोस्](1-Web-App/README.md)

## श्रेय

“वेब एप बनाउनुहोस्” ♥️ सहित लेख्नुभएको हो [Jen Looper](https://twitter.com/jenlooper).

♥️ प्रश्नोत्तरीहरू Rohan Raj ले लेख्नुभएको हो।

यस डेटासेटमा National UFO Reporting Center मा रिपोर्ट गरिएका UFO देखिएका घटनाहरू समावेश छन् (NUFORC)। यो मूल रूपमा [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (संग्रहित प्रति)मा प्रकाशित भएको थियो, र यस रिपोजिटरीमा यो यस रूपमा समावेश छ [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

वेब एपको संरचना आंशिक रूपमा [Abhinav Sagar को कामबाट प्रेरित थियो](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
यो दस्तावेज़ AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) प्रयोग गरेर अनुवाद गरिएको हो। हामी सही हुन प्रयास गर्छौं, तर कृपया जानकार हुनुस् कि स्वचालित अनुवादमा त्रुटिहरू वा अशुद्धताहरू हुन सक्छन्। मूल दस्तावेज़ यसको मूल भाषामा आधिकारिक स्रोत मानिनुपर्छ। महत्वपूर्ण जानकारीका लागि व्यावसायिक मानव अनुवाद सिफारिस गरिन्छ। यस अनुवादको प्रयोगबाट उत्पन्न कुनै पनि गलत बुझाइ वा त्रुटिको लागि हामी जिम्मेवार छैनौं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->