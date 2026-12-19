# مشین لرننگ کے لیے ریگریشن ماڈلز
## علاقائی موضوع: شمالی امریکہ میں کدو کی قیمتوں کے ریگریشن ماڈلز 🎃

شمالی امریکہ میں ہالووین کے لیے اکثر کدوؤں پر ڈراؤنے چہرے تراشے جاتے ہیں۔ آئیے ان دل چسپ سبزیوں کے بارے میں مزید جانیں!

![روشن کدو](../../../translated_images/ur/jack-o-lanterns.181c661a9212457d.webp)
> تصویر از <a href="https://unsplash.com/@teutschmann?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">بیت ٹیوچمین</a> پر <a href="https://unsplash.com/s/photos/jack-o-lanterns?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
## آپ کیا سیکھیں گے

[![ریگریشن کا تعارف](https://img.youtube.com/vi/5QnJtDad4iQ/0.jpg)](https://youtu.be/5QnJtDad4iQ "Regression Introduction video - Click to Watch!")
> 🎥 اس سبق کی مختصر تعارفی ویڈیو دیکھنے کے لیے اوپر دی گئی تصویر پر کلک کریں

اس حصے کے اسباق میں مشین لرننگ کے تناظر میں ریگریشن کی اقسام شامل ہیں۔ ریگریشن ماڈلز متعین کرنے میں مدد کر سکتے ہیں کہ _تعلق_ متغیرات کے درمیان کیا ہے۔ اس قسم کا ماڈل لمبائی، درجۂ حرارت یا عمر جیسی قدروں کی پیش گوئی کر سکتا ہے، اور یوں ڈیٹا پوائنٹس کا تجزیہ کرتے ہوئے متغیرات کے درمیان تعلقات سامنے لاتا ہے۔

اس سلسلے کے اسباق میں آپ خطی اور لاجسٹک ریگریشن کے فرق جانیں گے، اور یہ بھی کہ ایک کو دوسرے پر کب ترجیح دینی چاہیے۔

[![ابتدائی افراد کے لیے مشین لرننگ - مشین لرننگ کے ریگریشن ماڈلز کا تعارف](https://img.youtube.com/vi/XA3OaoW86R8/0.jpg)](https://youtu.be/XA3OaoW86R8 "ML for beginners - Introduction to Regression models for Machine Learning")

> 🎥 ریگریشن ماڈلز کی مختصر تعارفی ویڈیو دیکھنے کے لیے اوپر دی گئی تصویر پر کلک کریں۔

اسباق کے اس مجموعے میں آپ مشین لرننگ کے کام شروع کرنے کے لیے تیاری کریں گے، جس میں نوٹ بکس کے انتظام کے لیے Visual Studio Code ترتیب دینا شامل ہے؛ ڈیٹا سائنس دانوں کے لیے یہ ایک عام ماحول ہے۔ آپ مشین لرننگ کی لائبریری Scikit-learn سے واقف ہوں گے، اور اس باب میں ریگریشن ماڈلز پر توجہ دیتے ہوئے اپنے پہلے ماڈلز بنائیں گے۔

> ریگریشن ماڈلز کے ساتھ کام کرنا سیکھنے میں مدد دینے والے مفید کم کوڈ والے ٹولز موجود ہیں۔ اس کام کے لیے آزمائیں [Azure ML](https://docs.microsoft.com/learn/modules/create-regression-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

### اسباق

1. [استعمال ہونے والے ٹولز](1-Tools/README.md)
2. [ڈیٹا کا نظم](2-Data/README.md)
3. [خطی اور کثیر رقمی ریگریشن](3-Linear/README.md)
4. [لاجسٹک ریگریشن](4-Logistic/README.md)

---
### اعترافات

"ریگریشن کے ساتھ مشین لرننگ" تحریر کیا [جین لوپر](https://twitter.com/jenlooper)

♥️ کوئز میں تعاون کرنے والوں میں شامل ہیں: [محمد ثاقب خان عنان](https://twitter.com/Sakibinan) اور [اورنیلا آلتونیان](https://twitter.com/ornelladotcom)

کدوؤں کا ڈیٹا سیٹ تجویز کیا ہے [Kaggle پر اس منصوبے نے](https://www.kaggle.com/usda/a-year-of-pumpkin-prices) اور اس کا ڈیٹا حاصل کیا گیا ہے [خصوصی فصلوں کے ٹرمینل مارکیٹ کے معیاری رپورٹس سے](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) جو ریاستہائے متحدہ کے محکمۂ زراعت کے زیرِ اشاعت ہیں۔ ہم نے تقسیم کو معمول پر لانے کے لیے قسم کے لحاظ سے رنگ کے حوالے سے کچھ نکات شامل کیے ہیں۔ یہ ڈیٹا عوامی ملکیت ہے۔

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->