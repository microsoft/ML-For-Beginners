# ہوٹل کے جائزوں کے ساتھ جذباتی تجزیہ — ڈیٹا کی پروسیسنگ

اس حصے میں آپ پچھلے اسباق میں سیکھی گئی تکنیکوں کو ایک بڑے ڈیٹا سیٹ کا کچھ ابتدائی تجزیہ کرنے کے لیے استعمال کریں گے۔ مختلف کالموں کی افادیت اچھی طرح سمجھ لینے کے بعد، آپ سیکھیں گے: 

- غیر ضروری کالم کیسے ہٹائے جائیں
- موجودہ کالموں کی بنیاد پر کچھ نیا ڈیٹا کیسے شمار کیا جائے
- حاصل شدہ ڈیٹا سیٹ کو آخری چیلنج میں استعمال کے لیے کیسے محفوظ کیا جائے

## [لیکچر سے پہلے کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### تعارف

اب تک آپ نے سیکھا ہے کہ متنی ڈیٹا عددی اقسام کے ڈیٹا سے کس قدر مختلف ہوتا ہے۔ اگر یہ متن کسی انسان نے لکھا یا بولا ہو، تو اس کا تجزیہ کرکے نمونے اور تعدد، جذبات اور معنی تلاش کیے جا سکتے ہیں۔ یہ سبق آپ کو ایک حقیقی ڈیٹا سیٹ اور حقیقی چیلنج سے روشناس کراتا ہے: **[یورپ میں ہوٹلوں کے 515K جائزوں کا ڈیٹا](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** اور اس میں شامل ہے [CC0: عوامی ڈومین لائسنس](https://creativecommons.org/publicdomain/zero/1.0/)۔ اسے Booking.com سے عوامی ذرائع کے ذریعے جمع کیا گیا تھا۔ ڈیٹا سیٹ کے تخلیق کار Jiashen Liu تھے۔

### تیاری

آپ کو درکار ہوگا:

* Python 3 استعمال کرتے ہوئے .ipynb نوٹ بکس چلانے کی صلاحیت
* pandas
* NLTK، [جسے آپ کو اپنے کمپیوٹر پر انسٹال کرنا چاہیے](https://www.nltk.org/install.html)
* Kaggle پر دستیاب ڈیٹا سیٹ [یورپ میں ہوٹلوں کے 515K جائزوں کا ڈیٹا](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)۔ اَن زِپ کرنے کے بعد اس کا حجم تقریباً 230 MB ہے۔ اسے اس روٹ `/data` فولڈر میں ڈاؤن لوڈ کریں جو ان NLP اسباق سے متعلق ہے۔

## ابتدائی ڈیٹا تجزیہ

اس چیلنج میں فرض کیا گیا ہے کہ آپ جذباتی تجزیے اور مہمانوں کے جائزوں کے اسکور استعمال کرتے ہوئے ہوٹل کی سفارش کرنے والا بوٹ بنا رہے ہیں۔ آپ جو ڈیٹا سیٹ استعمال کریں گے اس میں 6 شہروں کے 1493 مختلف ہوٹلوں کے جائزے شامل ہیں۔ 

Python، ہوٹل کے جائزوں کے ڈیٹا سیٹ اور NLTK کے جذباتی تجزیے کی مدد سے آپ یہ معلوم کر سکتے ہیں:

* جائزوں میں کون سے الفاظ اور فقرے سب سے زیادہ استعمال ہوتے ہیں؟
* کیا سرکاری *ٹیگز* جو ہوٹل کی وضاحت کرتے ہیں، جائزوں کے اسکور سے مطابقت رکھتے ہیں؟ (مثلاً، کیا کسی مخصوص ہوٹل کے بارے میں زیادہ منفی جائزے  *چھوٹے بچوں والے خاندان* کی طرف سے ہوتے ہیں، بجائے *تنہا سفر کرنے والوں*, کے؟ شاید اس سے ظاہر ہو کہ یہ ہوٹل بہتر ہے *تنہا سفر کرنے والوں کے لیے*?)
* کیا NLTK کے جذباتی اسکور ہوٹل کے جائزہ نگار کے عددی اسکور سے "متفق" ہوتے ہیں؟

#### ڈیٹا سیٹ

آئیے اس ڈیٹا سیٹ کا جائزہ لیتے ہیں جسے آپ نے ڈاؤن لوڈ کرکے اپنے کمپیوٹر پر محفوظ کیا ہے۔ فائل کو VS Code یا حتیٰ کہ Excel جیسے ایڈیٹر میں کھولیں۔

ڈیٹا سیٹ کے ہیڈرز یہ ہیں:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

یہاں انہیں اس انداز میں گروپ کیا گیا ہے جس سے ان کا جائزہ لینا شاید آسان ہو: 
##### ہوٹل کے کالم

* `Hotel_Name`, `Hotel_Address`, `lat` (عرض بلد), `lng` (طول بلد)
  * استعمال کرکے *lat* اور *lng* آپ Python سے ہوٹلوں کے مقامات کا نقشہ بنا سکتے ہیں (اور شاید منفی اور مثبت جائزوں کو مختلف رنگوں سے ظاہر کر سکتے ہیں)
  * Hotel_Address یہ ہمارے لیے بظاہر زیادہ مفید نہیں، اس لیے ممکن ہے ہم آسان ترتیب اور تلاش کے لیے اس کی جگہ ملک کا نام رکھیں

**ہوٹل کے میٹا جائزے کے کالم**

* `Average_Score`
  * ڈیٹا سیٹ کے تخلیق کار کے مطابق، اس کالم میں *ہوٹل کا اوسط اسکور درج ہے، جس کا حساب پچھلے سال کے تازہ ترین تبصرے کی بنیاد پر لگایا گیا ہے*. اسکور شمار کرنے کا یہ طریقہ غیر معمولی معلوم ہوتا ہے، لیکن چونکہ ڈیٹا اسی طرح جمع کیا گیا ہے، فی الحال ہم اسے جوں کا توں قبول کر سکتے ہیں۔ 
  
  ✅ اس ڈیٹا کے دوسرے کالموں کی بنیاد پر، کیا آپ اوسط اسکور شمار کرنے کا کوئی اور طریقہ سوچ سکتے ہیں؟

* `Total_Number_of_Reviews`
  * اس ہوٹل کو موصول ہونے والے جائزوں کی کل تعداد — یہ واضح نہیں (کچھ کوڈ لکھے بغیر) کہ آیا اس سے مراد ڈیٹا سیٹ میں موجود جائزے ہیں۔
* `Additional_Number_of_Scoring`
  * اس کا مطلب ہے کہ جائزے کا اسکور دیا گیا تھا، لیکن جائزہ نگار نے کوئی مثبت یا منفی جائزہ نہیں لکھا

**جائزوں کے کالم**

- `Reviewer_Score`
  - یہ ایک عددی قدر ہے جس میں اعشاریہ کے بعد زیادہ سے زیادہ ایک ہندسہ ہوتا ہے، اور اس کی حد 2.5 سے 10 تک ہے
  - یہ نہیں بتایا گیا کہ 2.5 سب سے کم ممکنہ اسکور کیوں ہے
- `Negative_Review`
  - اگر جائزہ نگار نے کچھ نہیں لکھا، تو اس فیلڈ میں "**کوئی منفی بات نہیں**"
  - نوٹ کریں کہ جائزہ نگار منفی جائزے کے کالم میں مثبت جائزہ بھی لکھ سکتا ہے (مثلاً، "اس ہوٹل کے بارے میں کوئی بری بات نہیں")
- `Review_Total_Negative_Word_Counts`
  - منفی الفاظ کی زیادہ تعداد کم اسکور کی نشاندہی کرتی ہے (جذباتی پہلو کی جانچ کیے بغیر)
- `Positive_Review`
  - اگر جائزہ نگار نے کچھ نہیں لکھا، تو اس فیلڈ میں "**کوئی مثبت بات نہیں**"
  - نوٹ کریں کہ جائزہ نگار مثبت جائزے کے کالم میں منفی جائزہ بھی لکھ سکتا ہے (مثلاً، "اس ہوٹل کے بارے میں بالکل بھی کوئی اچھی بات نہیں")
- `Review_Total_Positive_Word_Counts`
  - مثبت الفاظ کی زیادہ تعداد زیادہ اسکور کی نشاندہی کرتی ہے (جذباتی پہلو کی جانچ کیے بغیر)
- `Review_Date` اور `days_since_review`
  - جائزے کی تازگی یا پرانا ہونے کا پیمانہ لاگو کیا جا سکتا ہے (پرانے جائزے نئے جائزوں کی نسبت کم درست ہو سکتے ہیں، کیونکہ ہوٹل کا انتظام بدل گیا ہو، تزئین و آرائش ہوئی ہو، یا سوئمنگ پول شامل کیا گیا ہو وغیرہ۔)
- `Tags`
  - یہ مختصر وضاحتیں ہیں جنہیں جائزہ نگار اپنے مہمان ہونے کی نوعیت بیان کرنے کے لیے منتخب کر سکتا ہے (مثلاً تنہا مسافر یا خاندان)، ان کے کمرے کی قسم، قیام کی مدت اور جائزہ جمع کرانے کے طریقے کے بارے میں۔ 
  - بدقسمتی سے، ان ٹیگز کا استعمال مسئلہ خیز ہے؛ ذیل کا حصہ دیکھیں جس میں ان کی افادیت پر بات کی گئی ہے

**جائزہ نگار کے کالم**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - مثلاً، یہ سفارش کے ماڈل میں ایک عامل ہو سکتا ہے، اگر آپ یہ معلوم کر سکیں کہ سینکڑوں جائزے لکھنے والے زیادہ سرگرم جائزہ نگار مثبت کے بجائے منفی جائزہ دینے کا زیادہ امکان رکھتے ہیں۔ تاہم، کسی بھی مخصوص جائزے کے جائزہ نگار کی شناخت کسی منفرد کوڈ سے نہیں ہوتی، اس لیے اسے جائزوں کے کسی مجموعے سے منسلک نہیں کیا جا سکتا۔ 30 جائزہ نگار ایسے ہیں جن کے 100 یا اس سے زیادہ جائزے ہیں، لیکن یہ دیکھنا مشکل ہے کہ اس سے سفارش کے ماڈل کو کیسے فائدہ پہنچ سکتا ہے۔
- `Reviewer_Nationality`
  - کچھ لوگ سمجھ سکتے ہیں کہ قومی رجحان کی وجہ سے بعض قومیتوں کے لوگ مثبت یا منفی جائزہ دینے کا زیادہ امکان رکھتے ہیں۔ اپنے ماڈلز میں ایسے غیر مصدقہ تصورات شامل کرنے میں احتیاط کریں۔ یہ قومی (اور بعض اوقات نسلی) تعصبات ہیں؛ ہر جائزہ نگار ایک فرد تھا جس نے اپنے تجربے کی بنیاد پر جائزہ لکھا۔ اس تجربے پر کئی عوامل اثر انداز ہو سکتے ہیں، مثلاً پہلے ہوٹلوں میں قیام، سفر کا فاصلہ اور ان کا ذاتی مزاج۔ یہ جواز پیش کرنا مشکل ہے کہ جائزے کے اسکور کی وجہ ان کی قومیت تھی۔

##### مثالیں

| اوسط اسکور | جائزوں کی کل تعداد | جائزہ نگار کا اسکور | منفی <br />جائزہ                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | مثبت جائزہ                 | ٹیگز                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | فی الحال یہ ہوٹل نہیں بلکہ تعمیراتی جگہ ہے۔ طویل سفر کے بعد کمرے میں آرام کرتے اور کام کرتے ہوئے صبح سویرے سے سارا دن ناقابلِ برداشت تعمیراتی شور نے مجھے دہشت زدہ کیے رکھا۔ ساتھ والے کمروں میں لوگ سارا دن جیک ہیمر استعمال کر رہے تھے۔ میں نے کمرہ بدلنے کی درخواست کی، لیکن کوئی پُرسکون کمرہ دستیاب نہیں تھا۔ حالات کو مزید خراب کرنے کے لیے مجھ سے زیادہ رقم وصول کی گئی۔ میری پرواز بہت سویرے تھی، اس لیے میں شام کو چیک آؤٹ کر گیا اور مجھے مناسب بل ملا۔ ایک دن بعد ہوٹل نے میری اجازت کے بغیر بک کی گئی قیمت سے زیادہ رقم دوبارہ وصول کر لی۔ یہ ایک خوفناک جگہ ہے۔ یہاں بکنگ کرکے خود کو سزا نہ دیں | کچھ بھی نہیں۔ خوفناک جگہ، یہاں سے دور رہیں | کاروباری سفر                                جوڑا، معیاری ڈبل کمرہ، 2 راتیں قیام |

جیسا کہ آپ دیکھ سکتے ہیں، اس مہمان کا اس ہوٹل میں قیام خوشگوار نہیں تھا۔ ہوٹل کا اوسط اسکور 7.8 ہے اور اس کے 1945 جائزے ہیں، لیکن اس جائزہ نگار نے اسے 2.5 اسکور دیا اور اپنے قیام کے بارے میں 115 الفاظ میں منفی باتیں لکھیں۔ اگر اس نے Positive_Review کالم میں بالکل کچھ نہ لکھا ہوتا، تو آپ اندازہ لگا سکتے تھے کہ کوئی مثبت بات نہیں تھی، لیکن اس نے خبردار کرنے کے لیے 7 الفاظ لکھے۔ اگر ہم الفاظ کے معنی یا جذبات کے بجائے صرف الفاظ گنتے، تو جائزہ نگار کے ارادے کے بارے میں ہمارا تصور متعصبانہ ہو سکتا تھا۔ عجیب بات یہ ہے کہ ان کا 2.5 اسکور الجھن میں ڈالتا ہے، کیونکہ اگر ہوٹل میں قیام اتنا برا تھا تو انہوں نے کچھ پوائنٹس کیوں دیے؟ ڈیٹا سیٹ کا باریک بینی سے جائزہ لینے پر آپ دیکھیں گے کہ سب سے کم ممکنہ اسکور 0 نہیں بلکہ 2.5 ہے۔ سب سے زیادہ ممکنہ اسکور 10 ہے۔

##### ٹیگز

جیسا کہ اوپر ذکر کیا گیا ہے، پہلی نظر میں ڈیٹا کی درجہ بندی کے لیے `Tags` استعمال کرنے کا خیال معقول لگتا ہے۔ بدقسمتی سے یہ ٹیگز معیاری نہیں ہیں، جس کا مطلب ہے کہ کسی ایک ہوٹل میں اختیارات یہ ہو سکتے ہیں: *سنگل کمرہ*, *ٹوئن کمرہ*, اور *ڈبل کمرہ*, لیکن اگلے ہوٹل میں یہ ہوں گے: *ڈیلکس سنگل کمرہ*, *کلاسک کوئین کمرہ*, اور *ایگزیکٹو کنگ کمرہ*. یہ ایک جیسی چیزیں ہو سکتی ہیں، لیکن ان میں اتنے زیادہ فرق ہیں کہ انتخاب یہ رہ جاتا ہے:

1. تمام اصطلاحات کو ایک ہی معیار میں تبدیل کرنے کی کوشش کرنا، جو بہت مشکل ہے کیونکہ ہر معاملے میں تبدیلی کا طریقہ واضح نہیں (مثلاً، *کلاسک سنگل کمرہ* کا نقشہ بنتا ہے *سنگل کمرہ* سے، *لیکن صحن کے باغ یا شہر کے منظر والا سپیریئر کوئین کمرہ* کا نقشہ بنانا کہیں زیادہ مشکل ہے)

1. ہم NLP کا طریقہ اپنا کر بعض اصطلاحات کی تعدد ناپ سکتے ہیں، مثلاً *تنہا*, *کاروباری مسافر*, یا *چھوٹے بچوں والا خاندان* کی ہر ہوٹل کے لیے موجودگی، اور اسے سفارش میں شامل کر سکتے ہیں  

ٹیگز عموماً (لیکن ہمیشہ نہیں) ایک ہی فیلڈ ہوتے ہیں، جس میں کوما سے جدا کردہ 5 سے 6 قدریں ہوتی ہیں جو ان زمروں سے مطابقت رکھتی ہیں: *سفر کی نوعیت*, *مہمانوں کی نوعیت*, *کمرے کی قسم*, *راتوں کی تعداد*, اور *جائزہ جمع کرانے کے لیے استعمال ہونے والے آلے کی قسم*. تاہم، چونکہ بعض جائزہ نگار ہر فیلڈ نہیں بھرتے (وہ کوئی فیلڈ خالی چھوڑ سکتے ہیں)، اس لیے قدریں ہمیشہ ایک ہی ترتیب میں نہیں ہوتیں۔

مثال کے طور پر، یہ لیں: *گروپ کی قسم*. ڈیٹا سیٹ کے `Tags` کالم میں 1025 منفرد امکانات ہیں، اور بدقسمتی سے ان میں سے صرف کچھ کا تعلق گروپ سے ہے (کچھ کمرے کی قسم وغیرہ ہیں)۔ اگر آپ صرف خاندان کا ذکر کرنے والی قدروں کو فلٹر کریں، تو نتائج میں بہت سے *خاندانی کمرے* کی قسم کے نتائج شامل ہوں گے۔ اگر آپ اصطلاح *کے ساتھ*, شامل کریں، یعنی *خاندان کے ساتھ* والی قدروں کو شمار کریں، تو نتائج بہتر ہوں گے؛ 515,000 نتائج میں سے 80,000 سے زیادہ میں "چھوٹے بچوں والا خاندان" یا "بڑے بچوں والا خاندان" کا فقرہ موجود ہے۔

اس کا مطلب ہے کہ ٹیگز کا کالم ہمارے لیے بالکل بے کار نہیں، لیکن اسے مفید بنانے کے لیے کچھ کام کرنا ہوگا۔

##### ہوٹل کا اوسط اسکور

ڈیٹا سیٹ میں کئی عجیب باتیں یا تضادات ہیں جن کی وجہ میں نہیں سمجھ سکا۔ انہیں یہاں اس لیے دکھایا گیا ہے تاکہ اپنے ماڈلز بناتے وقت آپ ان سے آگاہ رہیں۔ اگر آپ اس کا حل معلوم کر لیں، تو براہِ کرم تبصرے کے حصے میں ہمیں بتائیں!

ڈیٹا سیٹ میں اوسط اسکور اور جائزوں کی تعداد سے متعلق درج ذیل کالم ہیں: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

اس ڈیٹا سیٹ میں سب سے زیادہ جائزوں والا واحد ہوٹل ہے *برٹانیہ انٹرنیشنل ہوٹل کینری وارف* جس کے 515,000 میں سے 4789 جائزے ہیں۔ لیکن اگر ہم اس ہوٹل کی `Total_Number_of_Reviews` قدر دیکھیں، تو یہ 9086 ہے۔ آپ اندازہ لگا سکتے ہیں کہ جائزوں کے بغیر بہت سے اسکور موجود ہیں، اس لیے شاید ہمیں کالم کی `Additional_Number_of_Scoring` قدر شامل کرنی چاہیے۔ وہ قدر 2682 ہے، اور اسے 4789 میں شامل کرنے سے 7,471 بنتے ہیں، جو اب بھی `Total_Number_of_Reviews`. 

سے 1615 کم ہے۔ اگر آپ `Average_Score` کالموں کو دیکھیں، تو آپ اندازہ لگا سکتے ہیں کہ یہ ڈیٹا سیٹ میں موجود جائزوں کا اوسط ہے، لیکن Kaggle کی وضاحت یہ ہے: "*ہوٹل کا اوسط اسکور، جس کا حساب پچھلے سال کے تازہ ترین تبصرے کی بنیاد پر لگایا گیا ہے*". یہ وضاحت زیادہ مفید معلوم نہیں ہوتی، لیکن ہم ڈیٹا سیٹ میں موجود جائزوں کے اسکور کی بنیاد پر اپنا اوسط نکال سکتے ہیں۔ اسی ہوٹل کو مثال کے طور پر لیں؛ ہوٹل کا اوسط اسکور 7.1 بتایا گیا ہے، لیکن حساب سے حاصل ہونے والا (جائزہ نگاروں کے اسکور کا اوسط *میں* ڈیٹا سیٹ) 6.8 ہے۔ یہ قریب تو ہے، مگر یکساں نہیں، اور ہم صرف اندازہ لگا سکتے ہیں کہ `Additional_Number_of_Scoring` جائزوں نے اوسط کو بڑھا کر 7.1 کر دیا۔ بدقسمتی سے، اس دعوے کو جانچنے یا ثابت کرنے کا کوئی طریقہ نہیں، اس لیے اسے استعمال کرنا یا اس پر بھروسا کرنا مشکل ہے `Average_Score`, `Additional_Number_of_Scoring` اور `Total_Number_of_Reviews` جب وہ ایسے ڈیٹا پر مبنی ہوں یا اس کا حوالہ دیں جو ہمارے پاس موجود نہیں۔

معاملہ مزید پیچیدہ یہ ہے کہ جائزوں کی دوسری سب سے بڑی تعداد والے ہوٹل کا حساب شدہ اوسط اسکور 8.12 ہے، جبکہ ڈیٹا سیٹ میں `Average_Score` 8.1 ہے۔ کیا یہ درست اسکور محض اتفاق ہے یا پہلے ہوٹل میں تضاد ہے؟ 

اس امکان کو مدنظر رکھتے ہوئے کہ یہ ہوٹل غیر معمولی ہے اور شاید زیادہ تر قدریں آپس میں مطابقت رکھتی ہوں (لیکن کچھ کسی وجہ سے مطابقت نہ رکھتی ہوں) اگلے مرحلے میں ہم ایک مختصر پروگرام لکھیں گے تاکہ ڈیٹا سیٹ کی قدروں کا جائزہ لیں اور ان کے درست استعمال کا تعین کریں (یا عدم استعمال) کا۔

> 🚨 احتیاطی نوٹ
>
> اس ڈیٹاسیٹ کے ساتھ کام کرتے ہوئے آپ ایسا کوڈ لکھیں گے جو متن کو خود پڑھے یا تجزیہ کیے بغیر اس سے کچھ حساب لگاتا ہے۔ یہی NLP کا جوہر ہے: کسی انسان سے یہ کام کروائے بغیر معنی یا احساس کی تشریح کرنا۔ تاہم، ممکن ہے کہ آپ کچھ منفی تبصرے پڑھیں۔ میری گزارش ہے کہ ایسا نہ کریں، کیونکہ اس کی ضرورت نہیں۔ ان میں سے کچھ مضحکہ خیز یا ہوٹل کے بارے میں غیر متعلقہ منفی تبصرے ہیں، مثلاً "موسم اچھا نہیں تھا"—یہ ایسی چیز ہے جو ہوٹل یا کسی اور کے اختیار میں نہیں۔ لیکن کچھ تبصروں کا ایک تاریک پہلو بھی ہے۔ بعض اوقات منفی تبصرے نسل پرستانہ، جنس پرستانہ یا عمر کی بنیاد پر امتیازی ہوتے ہیں۔ عوامی ویب سائٹ سے حاصل کیے گئے ڈیٹاسیٹ میں یہ بدقسمتی سے متوقع ہے۔ کچھ تبصرہ نگار ایسی باتیں لکھتے ہیں جو آپ کو ناگوار، بے آرام یا پریشان کن لگ سکتی ہیں۔ بہتر ہے کہ انہیں خود پڑھ کر پریشان ہونے کے بجائے کوڈ کو احساسات کی پیمائش کرنے دیں۔ یہ کہنے کے باوجود، ایسی باتیں لکھنے والے بہت کم ہیں، لیکن پھر بھی موجود ہیں۔ 

## مشق - ڈیٹا کی کھوج
### ڈیٹا لوڈ کریں

اب ڈیٹا کو بصری طور پر دیکھنا کافی ہے؛ اب آپ کچھ کوڈ لکھیں گے اور چند جوابات حاصل کریں گے! اس حصے میں pandas لائبریری استعمال ہوتی ہے۔ آپ کا پہلا کام یہ یقینی بنانا ہے کہ آپ CSV ڈیٹا لوڈ اور پڑھ سکتے ہیں۔ pandas لائبریری میں CSV لوڈ کرنے کا ایک تیز طریقہ موجود ہے، اور نتیجہ پچھلے اسباق کی طرح ایک ڈیٹا فریم میں رکھا جاتا ہے۔ ہم جو CSV لوڈ کر رہے ہیں اس میں پانچ لاکھ سے زیادہ قطاریں ہیں، لیکن صرف 17 کالم ہیں۔ pandas آپ کو ڈیٹا فریم کے ساتھ تعامل کے کئی طاقتور طریقے فراہم کرتا ہے، جن میں ہر قطار پر آپریشن کرنے کی صلاحیت بھی شامل ہے۔ 

اس سبق کے بقیہ حصے میں کوڈ کے ٹکڑے، کوڈ کی کچھ وضاحتیں اور نتائج کے مطلب پر گفتگو شامل ہوگی۔ شامل کردہ _notebook.ipynb_ اپنے کوڈ کے لیے استعمال کریں۔

آئیے، اس ڈیٹا فائل کو لوڈ کرنے سے آغاز کرتے ہیں جسے آپ استعمال کریں گے:

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

اب جب ڈیٹا لوڈ ہو چکا ہے، تو ہم اس پر کچھ آپریشن کر سکتے ہیں۔ اگلے حصے کے لیے اس کوڈ کو اپنے پروگرام کے شروع میں رکھیں۔

## ڈیٹا کی کھوج کریں

اس معاملے میں ڈیٹا پہلے ہی *صاف*, ہے، یعنی یہ کام کے لیے تیار ہے اور اس میں دوسری زبانوں کے حروف موجود نہیں جو صرف انگریزی حروف کی توقع رکھنے والے الگورتھمز کے لیے مسئلہ بن سکتے ہوں۔ 

✅ ممکن ہے کہ NLP تکنیکیں لاگو کرنے سے پہلے ڈیٹا کو فارمیٹ کرنے کے لیے آپ کو اس کی ابتدائی پروسیسنگ کرنی پڑے، لیکن اس بار ایسا نہیں ہے۔ اگر ایسا کرنا پڑتا، تو آپ غیر انگریزی حروف سے کیسے نمٹتے؟

ذرا وقت نکال کر یہ یقینی بنائیں کہ ڈیٹا لوڈ ہونے کے بعد آپ کوڈ کے ذریعے اس کی کھوج کر سکتے ہیں۔ اس پر توجہ مرکوز کرنا بہت آسان ہے `Negative_Review` اور `Positive_Review` کالموں پر۔ ان میں آپ کے NLP الگورتھمز کے لیے قدرتی زبان کا متن موجود ہے۔ لیکن ذرا رکیے! NLP اور احساسات کے تجزیے کی طرف بڑھنے سے پہلے، آپ کو نیچے دیا گیا کوڈ چلانا چاہیے تاکہ معلوم ہو سکے کہ ڈیٹاسیٹ میں دی گئی قدریں pandas کے ذریعے نکالی گئی قدروں سے مطابقت رکھتی ہیں یا نہیں۔

## ڈیٹا فریم کے آپریشنز

اس سبق کا پہلا کام یہ جانچنا ہے کہ آیا درج ذیل دعوے درست ہیں؛ اس کے لیے ڈیٹا فریم کا جائزہ لینے والا کوڈ لکھیں (اسے تبدیل کیے بغیر).

> پروگرامنگ کے بہت سے کاموں کی طرح، اسے مکمل کرنے کے بھی کئی طریقے ہیں، لیکن اچھا مشورہ یہ ہے کہ اسے ممکنہ حد تک سادہ اور آسان طریقے سے کریں، خاص طور پر اگر اس سے مستقبل میں اس کوڈ کو سمجھنا آسان ہو۔ ڈیٹا فریمز کے لیے ایک جامع API موجود ہے، جس میں اکثر آپ کے مطلوبہ کام کو مؤثر طریقے سے کرنے کا طریقہ مل جاتا ہے۔

درج ذیل سوالات کو کوڈنگ کے کام سمجھیں اور حل دیکھے بغیر ان کے جواب دینے کی کوشش کریں۔ 

1. پرنٹ کریں *shape* اس ڈیٹا فریم کی جو آپ نے ابھی لوڈ کیا ہے (shape سے مراد قطاروں اور کالموں کی تعداد ہے)
2. تبصرہ نگاروں کی قومیتوں کی تعدادی تقسیم معلوم کریں:
   1. کالم کے لیے کتنی منفرد قدریں ہیں `Reviewer_Nationality` اور وہ کون سی ہیں؟
   2. ڈیٹاسیٹ میں تبصرہ نگاروں کی کون سی قومیت سب سے عام ہے (ملک اور تبصروں کی تعداد پرنٹ کریں)?
   3. تعداد کے لحاظ سے اگلی 10 سب سے عام قومیتیں کون سی ہیں، اور ان کی تعداد کیا ہے؟
3. تبصرہ نگاروں کی 10 سب سے عام قومیتوں میں سے ہر ایک کے لیے سب سے زیادہ تبصرے کس ہوٹل پر تھے؟
4. ہر ہوٹل کے لیے کتنے تبصرے ہیں (ہوٹل کے تبصروں کی تعداد) ڈیٹاسیٹ میں؟
5. اگرچہ ڈیٹاسیٹ میں ہر ہوٹل کے لیے ایک `Average_Score` کالم موجود ہے، آپ اوسط اسکور بھی نکال سکتے ہیں (ہر ہوٹل کے لیے ڈیٹاسیٹ میں موجود تبصرہ نگاروں کے تمام اسکورز کی اوسط لے کر). اپنے ڈیٹا فریم میں ایک نیا کالم شامل کریں، جس کا کالم ہیڈر `Calc_Average_Score` ہو اور جس میں یہ حساب شدہ اوسط موجود ہو۔ 
6. کیا کسی ہوٹل کے (ایک اعشاری مقام تک گول کیے گئے) `Average_Score` اور `Calc_Average_Score`?
   1. ایک ایسا Python فنکشن لکھنے کی کوشش کریں جو ایک Series (قطار) کو آرگومنٹ کے طور پر لے اور قدروں کا موازنہ کرے، اور جب قدریں برابر نہ ہوں تو ایک پیغام پرنٹ کرے۔ پھر اس `.apply()` میتھڈ کے ذریعے فنکشن کو ہر قطار پر چلائیں۔
7. حساب لگائیں اور پرنٹ کریں کہ کتنی قطاروں میں کالم کی `Negative_Review` قدریں "No Negative" ہیں 
8. حساب لگائیں اور پرنٹ کریں کہ کتنی قطاروں میں کالم کی `Positive_Review` قدریں "No Positive" ہیں
9. حساب لگائیں اور پرنٹ کریں کہ کتنی قطاروں میں کالم کی `Positive_Review` قدریں "No Positive" ہیں **اور** `Negative_Review` قدریں "No Negative" ہیں
### کوڈ کے جوابات

1. پرنٹ کریں *shape* اس ڈیٹا فریم کی جو آپ نے ابھی لوڈ کیا ہے (shape سے مراد قطاروں اور کالموں کی تعداد ہے)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. تبصرہ نگاروں کی قومیتوں کی تعدادی تقسیم معلوم کریں:

   1. کالم کے لیے کتنی منفرد قدریں ہیں `Reviewer_Nationality` اور وہ کون سی ہیں؟
   2. ڈیٹاسیٹ میں تبصرہ نگاروں کی کون سی قومیت سب سے عام ہے (ملک اور تبصروں کی تعداد پرنٹ کریں)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. تعداد کے لحاظ سے اگلی 10 سب سے عام قومیتیں کون سی ہیں، اور ان کی تعداد کیا ہے؟

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. تبصرہ نگاروں کی 10 سب سے عام قومیتوں میں سے ہر ایک کے لیے سب سے زیادہ تبصرے کس ہوٹل پر تھے؟

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. ہر ہوٹل کے لیے کتنے تبصرے ہیں (ہوٹل کے تبصروں کی تعداد) ڈیٹاسیٹ میں؟

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |           135           |         10          |
   |            Hotel Gallitzinberg             |           173           |          8          |
   
   آپ نے شاید دیکھا ہو کہ ڈیٹاسیٹ میں *شمار کیے گئے* نتائج، اس قدر سے مطابقت نہیں رکھتے جو `Total_Number_of_Reviews`میں موجود ہے۔ یہ واضح نہیں کہ ڈیٹاسیٹ میں دی گئی یہ قدر ہوٹل کے کل تبصروں کی نمائندگی کرتی ہے، جن میں سے سب حاصل نہیں کیے گئے، یا یہ کسی اور حساب کا نتیجہ ہے۔ `Total_Number_of_Reviews` اس ابہام کی وجہ سے اسے ماڈل میں استعمال نہیں کیا گیا۔

5. اگرچہ ڈیٹاسیٹ میں ہر ہوٹل کے لیے ایک `Average_Score` کالم موجود ہے، آپ اوسط اسکور بھی نکال سکتے ہیں (ہر ہوٹل کے لیے ڈیٹاسیٹ میں موجود تبصرہ نگاروں کے تمام اسکورز کی اوسط لے کر). اپنے ڈیٹا فریم میں ایک نیا کالم شامل کریں، جس کا کالم ہیڈر `Calc_Average_Score` ہو اور جس میں یہ حساب شدہ اوسط موجود ہو۔ کالمز پرنٹ کریں `Hotel_Name`, `Average_Score`، اور `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   آپ یہ بھی سوچ سکتے ہیں کہ `Average_Score` قدر کیا ہے اور بعض اوقات یہ حساب شدہ اوسط اسکور سے مختلف کیوں ہوتی ہے۔ ہم یہ نہیں جان سکتے کہ کچھ قدریں ایک جیسی کیوں ہیں جبکہ دوسری مختلف ہیں، اس لیے اس معاملے میں محفوظ ترین طریقہ یہ ہے کہ دستیاب تبصروں کے اسکورز استعمال کرکے خود اوسط نکالیں۔ اس کے باوجود، فرق عموماً بہت معمولی ہوتے ہیں۔ ذیل میں وہ ہوٹل ہیں جن کے ڈیٹاسیٹ کی اوسط اور حساب شدہ اوسط میں سب سے زیادہ فرق ہے:

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   صرف ایک ہوٹل کے اسکور میں 1 سے زیادہ کا فرق ہے، اس لیے غالباً ہم یہ فرق نظر انداز کرکے حساب شدہ اوسط اسکور استعمال کر سکتے ہیں۔

6. حساب لگائیں اور پرنٹ کریں کہ کتنی قطاروں میں کالم کی `Negative_Review` قدریں "No Negative" ہیں 

7. حساب لگائیں اور پرنٹ کریں کہ کتنی قطاروں میں کالم کی `Positive_Review` قدریں "No Positive" ہیں

8. حساب لگائیں اور پرنٹ کریں کہ کتنی قطاروں میں کالم کی `Positive_Review` قدریں "No Positive" ہیں **اور** `Negative_Review` قدریں "No Negative" ہیں

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## ایک اور طریقہ

ایک اور طریقہ یہ ہے کہ Lambdas کے بغیر اشیا شمار کریں اور قطاروں کی گنتی کے لیے sum استعمال کریں:

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   آپ نے شاید دیکھا ہو کہ 127 قطاروں میں کالمز کے لیے "No Negative" اور "No Positive" دونوں قدریں موجود ہیں `Negative_Review` اور `Positive_Review` بالترتیب۔ اس کا مطلب ہے کہ تبصرہ نگار نے ہوٹل کو عددی اسکور دیا، لیکن مثبت یا منفی تبصرہ لکھنے سے گریز کیا۔ خوش قسمتی سے ایسی قطاریں بہت کم ہیں (515738 میں سے 127، یعنی 0.02%)، اس لیے غالباً اس سے ہمارا ماڈل یا نتائج کسی خاص سمت میں متاثر نہیں ہوں گے۔ تاہم، آپ نے شاید تبصروں کے ڈیٹاسیٹ میں ایسی قطاروں کی توقع نہ کی ہو جن میں کوئی تبصرہ موجود نہیں، اس لیے ایسی قطاروں کو دریافت کرنے کے لیے ڈیٹا کی کھوج کرنا مفید ہے۔

اب جب آپ ڈیٹاسیٹ کی کھوج کر چکے ہیں، تو اگلے سبق میں آپ ڈیٹا کو فلٹر کریں گے اور احساسات کا تجزیہ شامل کریں گے۔

---
## 🚀 چیلنج

یہ سبق، جیسا کہ ہم نے پچھلے اسباق میں دیکھا، واضح کرتا ہے کہ ڈیٹا پر آپریشن کرنے سے پہلے اس کی خوبیوں اور خامیوں کو سمجھنا کتنا اہم ہے۔ متن پر مبنی ڈیٹا، خاص طور پر، محتاط جانچ کا تقاضا کرتا ہے۔ مختلف ایسے ڈیٹاسیٹس کا باریک بینی سے جائزہ لیں جن میں متن بہت زیادہ ہو، اور دیکھیں کہ آیا آپ کو ایسے پہلو ملتے ہیں جو کسی ماڈل میں تعصب یا احساسات کے جھکاؤ کا باعث بن سکتے ہیں۔ 

## [لیکچر کے بعد کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## دہرائی اور خود مطالعہ

یہ [NLP پر مبنی Learning Path](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) دیکھیں تاکہ تقریر اور متن پر مبنی ماڈلز بناتے وقت آزمانے کے لیے ٹولز دریافت کر سکیں۔

## اسائنمنٹ 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->