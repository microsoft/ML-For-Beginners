# मशीन लर्निंगसाठी रिग्रेशन मॉडेल्स
## प्रादेशिक विषय: उत्तर अमेरिकेतील भोपळ्यांच्या किमतींसाठी रिग्रेशन मॉडेल्स 🎃

उत्तर अमेरिकेत, हॅलोवीनसाठी भोपळ्यांवर अनेकदा भयानक चेहरे कोरले जातात. या आकर्षक भाज्यांबद्दल अधिक जाणून घेऊया!

![जॅक-ओ'-लँटर्न](../../../translated_images/mr/jack-o-lanterns.181c661a9212457d.webp)
> छायाचित्र: <a href="https://unsplash.com/@teutschmann?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Beth Teutschmann</a> यांनी <a href="https://unsplash.com/s/photos/jack-o-lanterns?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash वर</a>
  
## तुम्ही काय शिकाल

[![रिग्रेशनची ओळख](https://img.youtube.com/vi/5QnJtDad4iQ/0.jpg)](https://youtu.be/5QnJtDad4iQ "Regression Introduction video - Click to Watch!")
> 🎥 या धड्याची थोडक्यात ओळख करून देणारा व्हिडिओ पाहण्यासाठी वरील प्रतिमेवर क्लिक करा

या विभागातील धड्यांमध्ये मशीन लर्निंगच्या संदर्भात रिग्रेशनचे प्रकार समाविष्ट आहेत. रिग्रेशन मॉडेल्स ... शोधण्यात मदत करू शकतात _संबंध_ चलांमधील. या प्रकारचे मॉडेल लांबी, तापमान किंवा वय यांसारख्या मूल्यांचा अंदाज लावू शकते आणि अशा प्रकारे डेटा पॉइंट्सचे विश्लेषण करताना चलांमधील संबंध उलगडू शकते.

या धड्यांच्या मालिकेत, तुम्हाला रेषीय आणि लॉजिस्टिक रिग्रेशनमधील फरक आणि एकापेक्षा दुसऱ्याला कधी प्राधान्य द्यावे हे समजेल.

[![नवशिक्यांसाठी ML - मशीन लर्निंगमधील रिग्रेशन मॉडेल्सची ओळख](https://img.youtube.com/vi/XA3OaoW86R8/0.jpg)](https://youtu.be/XA3OaoW86R8 "ML for beginners - Introduction to Regression models for Machine Learning")

> 🎥 रिग्रेशन मॉडेल्सची ओळख करून देणारा छोटा व्हिडिओ पाहण्यासाठी वरील प्रतिमेवर क्लिक करा.

या धड्यांच्या गटात, मशीन लर्निंगची कामे सुरू करण्यासाठी तुम्ही आवश्यक तयारी कराल. यात डेटा शास्त्रज्ञांसाठीचे सर्वसाधारण वातावरण असलेल्या नोटबुक्सचे व्यवस्थापन करण्यासाठी Visual Studio Code कॉन्फिगर करणे समाविष्ट आहे. तुम्हाला मशीन लर्निंगसाठीची लायब्ररी Scikit-learn ची ओळख होईल आणि या प्रकरणात रिग्रेशन मॉडेल्सवर लक्ष केंद्रित करून तुम्ही तुमची पहिली मॉडेल्स तयार कराल.

> रिग्रेशन मॉडेल्ससोबत काम करण्याबद्दल शिकण्यासाठी उपयुक्त लो-कोड साधने उपलब्ध आहेत. हे [काम करून पाहण्यासाठी Azure ML](https://docs.microsoft.com/learn/modules/create-regression-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

### धडे

1. [आवश्यक साधने](1-Tools/README.md)
2. [डेटा व्यवस्थापन](2-Data/README.md)
3. [रेषीय आणि बहुपदीय रिग्रेशन](3-Linear/README.md)
4. [लॉजिस्टिक रिग्रेशन](4-Logistic/README.md)

---
### श्रेय

"रिग्रेशनसह ML" हे ♥️ सह लिहिले [Jen Looper](https://twitter.com/jenlooper)

♥️ प्रश्नमंजुषेच्या योगदानकर्त्यांमध्ये यांचा समावेश आहे: [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan) आणि [Ornella Altunyan](https://twitter.com/ornelladotcom)

भोपळ्यांचा डेटासेट सुचवला आहे [Kaggle वरील या प्रकल्पात](https://www.kaggle.com/usda/a-year-of-pumpkin-prices) आणि त्यातील डेटा घेतला आहे [विशेष पिकांच्या टर्मिनल बाजारांचे मानक अहवाल](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) हे अहवाल United States Department of Agriculture द्वारे वितरित केले जातात. वितरण सामान्य करण्यासाठी आम्ही वाणानुसार रंगाबाबत काही मुद्दे जोडले आहेत. हा डेटा सार्वजनिक क्षेत्रात आहे.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
हा दस्तऐवज AI भाषांतर सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) चा वापर करून अनुवादित केला आहे. जरी आम्ही अचूकतेसाठी प्रयत्न करतो, तरी कृपया लक्षात घ्या की स्वयंचलित भाषांतरांमध्ये त्रुटी किंवा अचूकतेची कमतरता असू शकते. मूळ दस्तऐवज त्याच्या मूळ भाषेत अधिकृत स्रोत मानला पाहिजे. महत्त्वाची माहिती असल्यास, व्यावसायिक मानवी भाषांतराची शिफारस केली जाते. या भाषांतराच्या वापरामुळे उद्भवणाऱ्या कोणत्याही गैरसमज किंवा चुकीच्या अर्थलावणीसाठी आम्ही जबाबदार नाही.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->