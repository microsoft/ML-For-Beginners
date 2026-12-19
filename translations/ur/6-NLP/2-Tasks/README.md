# قدرتی زبان کی پروسیسنگ کے عام کام اور تکنیکیں

زیادہ تر *قدرتی زبان کی پروسیسنگ* کے کاموں میں زیرِ عمل متن کو ٹکڑوں میں تقسیم کرنا، اس کا جائزہ لینا، اور نتائج کو قواعد اور ڈیٹا سیٹس کے ساتھ محفوظ یا باہم منسلک کرنا ضروری ہوتا ہے۔ ان کاموں سے پروگرامر اخذ کر سکتا ہے _معنی_ یا _ارادہ_ یا صرف _تعدد_ کسی متن میں اصطلاحات اور الفاظ کا۔

## [لیکچر سے پہلے کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/33)

آئیے متن کی پروسیسنگ میں استعمال ہونے والی عام تکنیکیں دریافت کریں۔ مشین لرننگ کے ساتھ مل کر، یہ تکنیکیں آپ کو بڑی مقدار میں متن کا مؤثر تجزیہ کرنے میں مدد دیتی ہیں۔ تاہم، ان کاموں پر ML لاگو کرنے سے پہلے، آئیے ان مسائل کو سمجھیں جن کا سامنا NLP کے ماہر کو ہوتا ہے۔

## NLP کے عام کام

جس متن پر آپ کام کر رہے ہیں اس کا تجزیہ کرنے کے مختلف طریقے ہیں۔ آپ کئی کام انجام دے سکتے ہیں، اور ان کے ذریعے متن کو سمجھنے اور نتائج اخذ کرنے کے قابل ہوتے ہیں۔ عموماً آپ یہ کام ایک ترتیب سے کرتے ہیں۔

### ٹوکینائزیشن

ممکنہ طور پر NLP کے زیادہ تر الگورتھم کا پہلا کام متن کو ٹوکنز یا الفاظ میں تقسیم کرنا ہوتا ہے۔ اگرچہ یہ آسان لگتا ہے، لیکن رموزِ اوقاف اور مختلف زبانوں میں الفاظ اور جملوں کے الگ کرنے والے نشانات کا خیال رکھنا اسے مشکل بنا سکتا ہے۔ حدبندی کا تعین کرنے کے لیے آپ کو مختلف طریقے استعمال کرنے پڑ سکتے ہیں۔

![ٹوکینائزیشن](../../../../translated_images/ur/tokenization.1641a160c66cd2d9.webp)
> ایک جملے کی ٹوکینائزیشن از **Pride and Prejudice**. انفوگرافک از [Jen Looper](https://twitter.com/jenlooper)

### ایمبیڈنگز

[لفظی ایمبیڈنگز](https://wikipedia.org/wiki/Word_embedding) آپ کے متنی ڈیٹا کو عددی صورت میں تبدیل کرنے کا ایک طریقہ ہیں۔ ایمبیڈنگز اس طرح بنائی جاتی ہیں کہ ملتے جلتے معنی والے یا ایک ساتھ استعمال ہونے والے الفاظ ایک ہی گروہ میں آ جاتے ہیں۔

![لفظی ایمبیڈنگز](../../../../translated_images/ur/embedding.2cf8953c4b3101d1.webp)
> ”مجھے آپ کے اعصاب کا بے حد احترام ہے، وہ میرے پرانے دوست ہیں۔“ — جملے کی لفظی ایمبیڈنگز از **Pride and Prejudice**. انفوگرافک از [Jen Looper](https://twitter.com/jenlooper)

✅ آزمائیں [یہ دلچسپ ٹول](https://projector.tensorflow.org/) لفظی ایمبیڈنگز کے ساتھ تجربہ کرنے کے لیے۔ کسی لفظ پر کلک کرنے سے ملتے جلتے الفاظ کے گروہ دکھائی دیتے ہیں: 'toy' کا گروہ 'disney'، 'lego'، 'playstation' اور 'console' کے ساتھ بنتا ہے۔

### پارسنگ اور Part-of-speech ٹیگنگ

ہر ٹوکینائز کیے گئے لفظ کو کسی لفظی قسم کے طور پر ٹیگ کیا جا سکتا ہے—اسم، فعل یا صفت۔ جملے `the quick red fox jumped over the lazy brown dog` کی POS ٹیگنگ اس طرح ہو سکتی ہے: fox = اسم، jumped = فعل۔

![پارسنگ](../../../../translated_images/ur/parse.d0c5bbe1106eae8f.webp)

> ایک جملے کی پارسنگ از **Pride and Prejudice**. انفوگرافک از [Jen Looper](https://twitter.com/jenlooper)

پارسنگ سے مراد یہ پہچاننا ہے کہ جملے میں کون سے الفاظ ایک دوسرے سے متعلق ہیں—مثلاً `the quick red fox jumped` ایک صفت-اسم-فعل کی ترتیب ہے جو اس سے الگ ہے `lazy brown dog` ترتیب۔  

### الفاظ اور فقروں کی تعداد

متن کے ایک بڑے ذخیرے کا تجزیہ کرتے وقت ایک مفید طریقہ یہ ہے کہ ہر دلچسپ لفظ یا فقرے اور اس کے ظاہر ہونے کی تعداد کی لغت بنائی جائے۔ فقرہ `the quick red fox jumped over the lazy brown dog` میں لفظ the کی تعداد 2 ہے۔

آئیے ایک نمونہ متن دیکھتے ہیں جس میں ہم الفاظ کی تعداد گنتے ہیں۔ Rudyard Kipling کی نظم The Winners میں یہ بند شامل ہے:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

چونکہ فقروں کی تعداد ضرورت کے مطابق بڑے اور چھوٹے حروف میں فرق کیے بغیر یا فرق کرتے ہوئے گنی جا سکتی ہے، اس لیے فقرہ `a friend` کی تعداد 2 ہے اور `the` کی تعداد 6 ہے، جبکہ `travels` کی تعداد 2 ہے۔

### این گرامز

متن کو مقررہ طوالت کے الفاظ کی ترتیبوں میں تقسیم کیا جا سکتا ہے: ایک لفظ (یونی گرام)، دو الفاظ (بائی گرامز)، تین الفاظ (ٹرائی گرامز) یا کسی بھی تعداد کے الفاظ (این گرامز).

مثلاً `the quick red fox jumped over the lazy brown dog` دو کے n-gram اسکور کے ساتھ یہ n-grams بنتے ہیں:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

اسے جملے کے اوپر سرکتی ہوئی ایک کھڑکی کے طور پر دیکھنا شاید آسان ہو۔ یہاں تین الفاظ کے n-grams کی مثال ہے؛ ہر جملے میں n-gram کو نمایاں کیا گیا ہے:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![این گرامز کی سرکتی کھڑکی](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> 3 کی n-gram قدر: انفوگرافک از [Jen Looper](https://twitter.com/jenlooper)

### اسم کا فقرہ نکالنا

زیادہ تر جملوں میں ایک اسم ہوتا ہے جو جملے کا فاعل یا مفعول ہوتا ہے۔ انگریزی میں، اکثر اس کی شناخت اس سے پہلے آنے والے 'a'، 'an' یا 'the' سے کی جا سکتی ہے۔ کسی جملے کے فاعل یا مفعول کی شناخت کے لیے 'اسم کے فقرے کو نکالنا'، جملے کا مطلب سمجھنے کی کوشش میں NLP کا ایک عام کام ہے۔

✅ جملے میں ”I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.“ کیا آپ اسم کے فقروں کی شناخت کر سکتے ہیں؟

جملے `the quick red fox jumped over the lazy brown dog` میں اسم کے 2 فقرے ہیں: **quick red fox** اور **lazy brown dog**.

### جذبات کا تجزیہ

کسی جملے یا متن کا جذبات کے لحاظ سے تجزیہ کیا جا سکتا ہے، یعنی یہ دیکھا جا سکتا ہے کہ وہ کتنا *مثبت* یا *منفی* ہے۔ جذبات کو *قطبیت* اور *معروضیت/موضوعیت*. قطبیت کو -1.0 سے 1.0 تک ناپا جاتا ہے (منفی سے مثبت تک) اور 0.0 سے 1.0 تک (سب سے زیادہ معروضی سے سب سے زیادہ موضوعی تک).

✅ آگے آپ سیکھیں گے کہ مشین لرننگ کے ذریعے جذبات کا تعین کرنے کے مختلف طریقے ہیں۔ ایک طریقہ یہ ہے کہ کسی انسانی ماہر کی جانب سے مثبت یا منفی قرار دیے گئے الفاظ اور فقروں کی فہرست بنائی جائے اور اس ماڈل کو متن پر لاگو کر کے قطبیت کا اسکور نکالا جائے۔ کیا آپ سمجھ سکتے ہیں کہ یہ طریقہ کن حالات میں کام کرے گا اور کن میں کم مؤثر ہوگا؟

NLP ٹولز اس متن سے پیٹرن سیکھتے ہیں جسے انہیں بنانے کے لیے استعمال کیا جاتا ہے، اس لیے مختلف زبانوں، بولیوں اور ثقافتی سیاق و سباق میں ان کا برتاؤ مختلف ہو سکتا ہے۔ جذبات کا اسکور طنز، محاوروں، نفی یا آس پاس کی گفتگو کو نظر انداز کر سکتا ہے۔ اس اسکور کو کھوج لگانے کے لیے ایک اشارہ سمجھیں، کسی شخص کے بارے میں فیصلہ نہیں۔

### صیغوں کی تبدیلی

صیغوں کی تبدیلی سے آپ کسی لفظ کی واحد یا جمع صورت حاصل کر سکتے ہیں۔

### لیماٹائزیشن

ایک *لیما* الفاظ کے ایک مجموعے کا بنیادی لفظ یا سرلفظ ہوتا ہے، مثلاً *flew*, *flies*, *flying* فعل *fly*.

NLP کے محقق کے لیے کچھ مفید ڈیٹا بیس بھی دستیاب ہیں، خاص طور پر:

### WordNet

[WordNet](https://wordnet.princeton.edu/) الفاظ، مترادفات، متضاد الفاظ اور ہر لفظ سے متعلق بہت سی دوسری تفصیلات کا ایک ڈیٹا بیس ہے، جو کئی مختلف زبانوں کے الفاظ پر مشتمل ہے۔ ترجمے، املا جانچنے والے پروگرام یا کسی بھی قسم کے لسانی ٹولز بنانے کی کوشش میں یہ بے حد مفید ہے۔

## NLP لائبریریز

خوش قسمتی سے، آپ کو یہ تمام تکنیکیں خود بنانے کی ضرورت نہیں، کیونکہ Python کی بہترین لائبریریاں دستیاب ہیں جو ان ڈویلپرز کے لیے بھی ان تکنیکوں تک رسائی آسان بناتی ہیں جو قدرتی زبان کی پروسیسنگ یا مشین لرننگ میں مہارت نہیں رکھتے۔ اگلے اسباق میں ان کی مزید مثالیں شامل ہیں، لیکن یہاں آپ کچھ ایسی مفید مثالیں سیکھیں گے جو اگلے کام میں آپ کی مدد کریں گی۔

### مشق — استعمال کرتے ہوئے `TextBlob` لائبریری

آئیے TextBlob نامی لائبریری استعمال کریں، کیونکہ اس میں اس قسم کے کاموں کے لیے مددگار APIs موجود ہیں۔ TextBlob، “ان کے کندھوں پر کھڑا ہے جنہوں نے پہلے عظیم کام کیا، یعنی [NLTK](https://nltk.org) اور [pattern](https://github.com/clips/pattern)، اور دونوں کے ساتھ بخوبی کام کرتا ہے۔“ اس کے API میں کافی مقدار میں ML شامل ہے۔

> نوٹ: ایک مفید [فوری آغاز کی](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) رہنما TextBlob کے لیے دستیاب ہے، جس کی تجربہ کار Python ڈویلپرز کو سفارش کی جاتی ہے 

شناخت کرنے کی کوشش کرتے وقت *اسم کے فقرے*, TextBlob اسم کے فقرے تلاش کرنے کے لیے ایکسٹریکٹرز کے کئی اختیارات فراہم کرتا ہے۔ 

1. ملاحظہ کریں `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > یہاں کیا ہو رہا ہے؟ [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) ”اسم کے فقروں کا ایک ایکسٹریکٹر ہے جو ConLL-2000 تربیتی کارپس پر تربیت یافتہ chunk parsing استعمال کرتا ہے۔“ ConLL-2000 سے مراد Computational Natural Language Learning کی 2000 کی کانفرنس ہے۔ ہر سال اس کانفرنس میں NLP کے ایک مشکل مسئلے سے نمٹنے کے لیے ورکشاپ منعقد ہوتی تھی، اور 2000 میں موضوع noun chunking تھا۔ ایک ماڈل Wall Street Journal پر تربیت یافتہ تھا، جس میں ”حصے 15-18 تربیتی ڈیٹا کے طور پر (211727 ٹوکنز) اور حصہ 20 آزمائشی ڈیٹا کے طور پر (47377 ٹوکنز)“۔ آپ پڑھ سکتے ہیں [مشترکہ کام کا مقالہ](https://aclanthology.org/W00-0726/) اور [نتائج](https://ifarm.nl/erikt/research/np-chunking.html).

### چیلنج — NLP کے ذریعے اپنے بوٹ کو بہتر بنائیں

پچھلے سبق میں آپ نے ایک بہت سادہ سوال و جواب والا بوٹ بنایا تھا۔ اب آپ اپنے ان پٹ کے جذبات کا تجزیہ کر کے اور ان کے مطابق جواب دکھا کر Marvin کو کچھ زیادہ ہمدرد بنائیں گے۔ آپ کو ایک `noun_phrase` کی شناخت بھی کرنی ہوگی اور اس کے بارے میں پوچھنا ہوگا۔

بہتر مکالماتی بوٹ بناتے وقت آپ کے مراحل:

1. صارف کو بوٹ کے ساتھ تعامل کرنے کا طریقہ بتانے والی ہدایات دکھائیں
2. لوپ شروع کریں 
   1. صارف کا ان پٹ لیں
   2. اگر صارف نے باہر نکلنے کے لیے کہا ہو تو باہر نکلیں
   3. صارف کے ان پٹ پر عمل کریں اور جذبات کے مطابق مناسب جواب متعین کریں
   4. اگر جذبات میں اسم کا کوئی فقرہ ملے تو اسے جمع میں تبدیل کریں اور اس موضوع پر مزید ان پٹ طلب کریں
   5. جواب دکھائیں
3. واپس مرحلہ 2 پر جائیں

یہ TextBlob کا استعمال کرتے ہوئے جذبات متعین کرنے کا کوڈ کا ٹکڑا ہے۔ یاد رہے کہ صرف چار *درجے* جذباتی جواب کے ہیں (اگر چاہیں تو مزید رکھ سکتے ہیں):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

رہنمائی کے لیے کچھ نمونہ آؤٹ پٹ یہ ہے (صارف کا ان پٹ ان سطروں پر ہے جن کا آغاز >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

کام کا ایک ممکنہ حل یہ ہے [یہاں](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ علم کی جانچ

1. کیا آپ کے خیال میں ہمدردانہ جوابات کسی کو یہ سوچنے پر مجبور کر سکتے ہیں کہ بوٹ نے واقعی اسے سمجھ لیا ہے؟
2. کیا اسم کے فقرے کی شناخت سے بوٹ زیادہ ”قابلِ یقین“ بن جاتا ہے؟
3. جملے سے ”اسم کا فقرہ“ نکالنا مفید کیوں ہو سکتا ہے؟

---

پچھلی علم کی جانچ میں بوٹ بنائیں اور اسے کسی دوست پر آزمائیں۔ کیا یہ اسے دھوکا دے سکتا ہے؟ کیا آپ اپنے بوٹ کو زیادہ ”قابلِ یقین“ بنا سکتے ہیں؟

## 🚀 چیلنج

پچھلی علم کی جانچ میں سے کوئی کام لیں اور اسے نافذ کرنے کی کوشش کریں۔ بوٹ کو کسی دوست پر آزمائیں۔ کیا یہ اسے دھوکا دے سکتا ہے؟ کیا آپ اپنے بوٹ کو زیادہ ”قابلِ یقین“ بنا سکتے ہیں؟

## [لیکچر کے بعد کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## دہرائی اور خود مطالعہ

اگلے چند اسباق میں آپ جذبات کے تجزیے کے بارے میں مزید سیکھیں گے۔ اس دلچسپ تکنیک پر ان جیسی تحریروں میں تحقیق کریں [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## اسائنمنٹ 

[ایسا بوٹ بنائیں جو جواب دے](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->