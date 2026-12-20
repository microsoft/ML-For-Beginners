# मशीन लर्निंगसाठी क्लस्टरिंग मॉडेल्स

क्लस्टरिंग हे मशीन लर्निंगमधील असे कार्य आहे ज्यात एकमेकांसारख्या वस्तू शोधून त्यांना क्लस्टर नावाच्या गटांमध्ये एकत्र केले जाते. मशीन लर्निंगमधील इतर पद्धतींपेक्षा क्लस्टरिंग वेगळे आहे, कारण यात सर्व काही आपोआप घडते; खरे तर, याला पर्यवेक्षित शिक्षणाच्या अगदी उलट म्हणणे योग्य ठरेल.

## प्रादेशिक विषय: नायजेरियन प्रेक्षकांच्या संगीत अभिरुचीसाठी क्लस्टरिंग मॉडेल्स 🎧

नायजेरियातील विविधतेने नटलेल्या प्रेक्षकांच्या संगीताच्या आवडीनिवडीही विविध आहेत. Spotify वरून स्क्रॅप केलेला डेटा वापरून (यापासून प्रेरित [हा लेख](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), चला नायजेरियात लोकप्रिय असलेल्या काही संगीताकडे पाहूया. या डेटासेटमध्ये विविध गाण्यांच्या ‘डान्सेबिलिटी’ स्कोअर, ‘अकौस्टिकनेस’, लाउडनेस, ‘स्पीचीनेस’, लोकप्रियता आणि ऊर्जेबद्दलचा डेटा आहे. या डेटामधील नमुने शोधणे रंजक ठरेल!

![एक टर्नटेबल](../../../translated_images/mr/turntable.f2b86b13c53302dc.webp)

> छायाचित्र: <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> यांचे <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash वर</a>
  
धड्यांच्या या मालिकेत, क्लस्टरिंग तंत्रांचा वापर करून डेटाचे विश्लेषण करण्याचे नवे मार्ग तुम्हाला समजतील. तुमच्या डेटासेटमध्ये लेबल्स नसतील तेव्हा क्लस्टरिंग विशेषतः उपयुक्त ठरते. लेबल्स असतील, तर मागील धड्यांमध्ये शिकलेल्या वर्गीकरणासारख्या तंत्रांचा अधिक उपयोग होऊ शकतो. परंतु लेबल नसलेल्या डेटाचे गट करण्याची गरज असेल, तेव्हा नमुने शोधण्याचा क्लस्टरिंग हा उत्तम मार्ग आहे.

> क्लस्टरिंग मॉडेल्ससोबत काम करण्याबद्दल शिकण्यास मदत करणारी काही उपयुक्त लो-कोड साधने आहेत. या कामासाठी [Azure ML वापरून पाहा](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## धडे

1. [क्लस्टरिंगची ओळख](1-Visualize/README.md)
2. [K-Means क्लस्टरिंग](2-K-Means/README.md)

## आभार

हे धडे 🎶 यांच्या सहकार्याने लिहिले [Jen Looper](https://www.twitter.com/jenlooper) आणि उपयुक्त परीक्षण केले [Rishit Dagli](https://twitter.com/rishit_dagli) आणि [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

हा [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) डेटासेट Kaggle वरून मिळवला असून, तो Spotify वरून स्क्रॅप केलेला आहे.

हा धडा तयार करण्यात मदत करणाऱ्या उपयुक्त K-Means उदाहरणांमध्ये हे समाविष्ट आहे: [iris चा अभ्यास](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering)हे [प्रास्ताविक नोटबुक](https://www.kaggle.com/prashant111/k-means-clustering-with-python)आणि Kaggle वापरकर्ता ankandash यांचे काल्पनिक NGO उदाहरण, जे आता उपलब्ध नाही.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
हा दस्तऐवज AI भाषांतर सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) चा वापर करून अनुवादित केला आहे. जरी आम्ही अचूकतेसाठी प्रयत्न करतो, तरी कृपया लक्षात घ्या की स्वयंचलित भाषांतरांमध्ये त्रुटी किंवा अचूकतेची कमतरता असू शकते. मूळ दस्तऐवज त्याच्या मूळ भाषेत अधिकृत स्रोत मानला पाहिजे. महत्त्वाची माहिती असल्यास, व्यावसायिक मानवी भाषांतराची शिफारस केली जाते. या भाषांतराच्या वापरामुळे उद्भवणाऱ्या कोणत्याही गैरसमज किंवा चुकीच्या अर्थलावणीसाठी आम्ही जबाबदार नाही.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->