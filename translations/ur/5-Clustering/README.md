# مشین لرننگ کے لیے کلسٹرنگ ماڈلز

کلسٹرنگ مشین لرننگ کا ایک ایسا کام ہے جس میں ملتی جلتی اشیا تلاش کرکے انہیں کلسٹرز کہلانے والے گروہوں میں شامل کیا جاتا ہے۔ مشین لرننگ کے دوسرے طریقوں سے کلسٹرنگ کا فرق یہ ہے کہ اس میں سب کچھ خودکار طور پر ہوتا ہے؛ درحقیقت، یہ کہنا درست ہوگا کہ یہ زیرِ نگرانی سیکھنے کے بالکل برعکس ہے۔

## علاقائی موضوع: نائجیریا کے سامعین کے موسیقی کے ذوق کے لیے کلسٹرنگ ماڈلز 🎧

نائجیریا کے متنوع سامعین کے موسیقی کے ذوق بھی متنوع ہیں۔ Spotify سے اخذ کردہ ڈیٹا استعمال کرتے ہوئے (متاثر ہو کر [اس مضمون سے](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421))، آئیے نائجیریا میں مقبول موسیقی دیکھتے ہیں۔ اس ڈیٹاسیٹ میں مختلف گانوں کے ’رقص پذیری‘ اسکور، ’صوتی پن‘، آواز کی شدت، ’گفتاری پن‘، مقبولیت اور توانائی سے متعلق ڈیٹا شامل ہے۔ اس ڈیٹا میں نمونے دریافت کرنا دلچسپ ہوگا!

![ایک ریکارڈ پلیئر](../../../translated_images/ur/turntable.f2b86b13c53302dc.webp)

> تصویر از <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> پر <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
اس سلسلۂ اسباق میں، آپ کلسٹرنگ کی تکنیکوں کے ذریعے ڈیٹا کا تجزیہ کرنے کے نئے طریقے دریافت کریں گے۔ جب آپ کے ڈیٹاسیٹ میں لیبل نہ ہوں تو کلسٹرنگ خاص طور پر مفید ہوتی ہے۔ اگر اس میں لیبل موجود ہوں، تو درجہ بندی کی وہ تکنیکیں زیادہ مفید ہوسکتی ہیں جو آپ نے پچھلے اسباق میں سیکھی تھیں۔ لیکن جب آپ بغیر لیبل والے ڈیٹا کو گروہوں میں تقسیم کرنا چاہتے ہوں، تو نمونے دریافت کرنے کے لیے کلسٹرنگ ایک بہترین طریقہ ہے۔

> کچھ مفید کم کوڈ والے ٹولز ہیں جو کلسٹرنگ ماڈلز کے ساتھ کام کرنے کا طریقہ سیکھنے میں آپ کی مدد کر سکتے ہیں۔ اس کام کے لیے [Azure ML آزمائیں](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## اسباق

1. [کلسٹرنگ کا تعارف](1-Visualize/README.md)
2. [K-Means کلسٹرنگ](2-K-Means/README.md)

## اعترافات

یہ اسباق 🎶 کے ساتھ تحریر کیے [Jen Looper](https://www.twitter.com/jenlooper) اور ان کے مفید جائزے پیش کیے [Rishit Dagli](https://twitter.com/rishit_dagli) اور [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

یہ [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) ڈیٹاسیٹ Kaggle سے حاصل کیا گیا تھا، جس کا ڈیٹا Spotify سے اخذ کیا گیا تھا۔

اس سبق کی تیاری میں مددگار K-Means کی مثالوں میں یہ [iris ڈیٹا کا جائزہ](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering)، یہ [تعارفی نوٹ بک](https://www.kaggle.com/prashant111/k-means-clustering-with-python)، اور Kaggle صارف ankandash کی ایک فرضی این جی او کی مثال شامل ہیں، جو اب دستیاب نہیں ہے۔

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->