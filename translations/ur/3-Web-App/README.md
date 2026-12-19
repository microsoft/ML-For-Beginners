# اپنے ML ماڈل کو استعمال کرنے کے لیے ایک ویب ایپ بنائیں

نصاب کے اس حصے میں، آپ کو مشین لرننگ کے ایک عملی موضوع سے متعارف کرایا جائے گا: اپنے Scikit-learn ماڈل کو ایک فائل کے طور پر محفوظ کرنے کا طریقہ، تاکہ اسے ویب ایپلیکیشن میں پیش گوئیاں کرنے کے لیے استعمال کیا جا سکے۔ ماڈل محفوظ کرنے کے بعد، آپ سیکھیں گے کہ اسے Flask میں بنائی گئی ویب ایپ میں کیسے استعمال کیا جائے۔ آپ پہلے UFO دیکھے جانے سے متعلق کچھ ڈیٹا استعمال کرتے ہوئے ایک ماڈل بنائیں گے! اس کے بعد، آپ ایک ویب ایپ بنائیں گے جس میں آپ سیکنڈوں کی تعداد، عرضِ بلد اور طولِ بلد کی قدر درج کر کے یہ پیش گوئی کر سکیں گے کہ کس ملک نے UFO دیکھے جانے کی اطلاع دی تھی۔

![UFO پارکنگ](../../../translated_images/ur/ufo.9e787f5161da9d4d.webp)

تصویر از <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> پر <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## اسباق

1. [ایک ویب ایپ بنائیں](1-Web-App/README.md)

## تعاون کرنے والوں کے نام

"ایک ویب ایپ بنائیں" کو ♥️ کے ساتھ تحریر کیا [Jen Looper](https://twitter.com/jenlooper).

♥️ سوالات Rohan Raj نے تحریر کیے۔

اس ڈیٹاسیٹ میں National UFO Reporting Center کو موصول ہونے والی UFO دیکھے جانے کی اطلاعات شامل ہیں (NUFORC)۔ یہ اصل میں یہاں شائع کیا گیا تھا [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (محفوظ شدہ نقل)، اور اس ذخیرے میں یہ بطور [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

ویب ایپ کا آرکیٹیکچر جزوی طور پر تجویز کیا گیا تھا، جس کی بنیاد تھی [Abhinav Sagar کے کام پر](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->