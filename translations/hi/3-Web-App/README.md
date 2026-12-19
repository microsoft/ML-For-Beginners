# अपने ML मॉडल का उपयोग करने के लिए एक वेब ऐप बनाएं

पाठ्यक्रम के इस भाग में, आपको मशीन लर्निंग के एक व्यावहारिक विषय से परिचित कराया जाएगा: अपनी Scikit-learn मॉडल को ऐसी फ़ाइल के रूप में कैसे सहेजें जिसका उपयोग वेब एप्लिकेशन में पूर्वानुमान करने के लिए किया जा सके। मॉडल सहेज लेने के बाद, आप सीखेंगे कि Flask में बने वेब ऐप में इसका उपयोग कैसे करें। सबसे पहले आप UFO देखे जाने से जुड़े कुछ डेटा का उपयोग करके एक मॉडल बनाएंगे! इसके बाद, आप एक वेब ऐप बनाएंगे, जिसमें आप सेकंड की संख्या, अक्षांश और देशांतर का मान दर्ज करके यह अनुमान लगा सकेंगे कि किस देश ने UFO देखे जाने की सूचना दी थी।

![UFO पार्किंग](../../../translated_images/hi/ufo.9e787f5161da9d4d.webp)

फ़ोटो <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> द्वारा <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash पर</a>

## पाठ

1. [एक वेब ऐप बनाएं](1-Web-App/README.md)

## श्रेय

"एक वेब ऐप बनाएं" को ♥️ के साथ लिखा है [Jen Looper](https://twitter.com/jenlooper).

♥️ क्विज़ Rohan Raj ने लिखे थे।

इस डेटासेट में नेशनल UFO रिपोर्टिंग सेंटर को सूचित किए गए UFO देखे जाने के मामले शामिल हैं (NUFORC). इसे मूल रूप से यहां प्रकाशित किया गया था [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (संग्रहीत प्रति), और इस रिपॉज़िटरी में यह इस नाम से शामिल है [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

वेब ऐप की संरचना का सुझाव आंशिक रूप से इनके काम से लिया गया था [Abhinav Sagar का काम](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->