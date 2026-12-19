# تحليل المشاعر باستخدام مراجعات الفنادق - معالجة البيانات

في هذا القسم، ستستخدم التقنيات التي تعلمتها في الدروس السابقة لإجراء بعض التحليلات الاستكشافية للبيانات على مجموعة بيانات كبيرة. بعد أن تتكوّن لديك فكرة جيدة عن فائدة الأعمدة المختلفة، ستتعلم: 

- كيفية إزالة الأعمدة غير الضرورية
- كيفية حساب بعض البيانات الجديدة استنادًا إلى الأعمدة الموجودة
- كيفية حفظ مجموعة البيانات الناتجة لاستخدامها في التحدي النهائي

## [اختبار ما قبل المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### مقدمة

تعلمت حتى الآن أن البيانات النصية تختلف كثيرًا عن البيانات الرقمية. إذا كان النص مكتوبًا أو منطوقًا بواسطة إنسان، فيمكن تحليله لاكتشاف الأنماط والتكرارات والمشاعر والمعاني. يأخذك هذا الدرس إلى مجموعة بيانات حقيقية وتحدٍ حقيقي: **[515 ألف مراجعة للفنادق في أوروبا](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** ويتضمن [ترخيص CC0: الملكية العامة](https://creativecommons.org/publicdomain/zero/1.0/). جُمعت البيانات آليًا من مصادر عامة على Booking.com. منشئ مجموعة البيانات هو Jiashen Liu.

### التحضير

ستحتاج إلى:

* القدرة على تشغيل دفاتر الملاحظات .ipynb باستخدام Python 3
* pandas
* NLTK، [الذي ينبغي تثبيته محليًا](https://www.nltk.org/install.html)
* مجموعة البيانات المتاحة على Kaggle [515 ألف مراجعة للفنادق في أوروبا](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). يبلغ حجمها نحو 230 ميغابايت بعد فك ضغطها. نزّلها إلى المجلد الجذر `/data` المرتبط بدروس معالجة اللغة الطبيعية هذه.

## تحليل البيانات الاستكشافي

يفترض هذا التحدي أنك تنشئ روبوتًا للتوصية بالفنادق باستخدام تحليل المشاعر وتقييمات مراجعات النزلاء. تتضمن مجموعة البيانات التي ستستخدمها مراجعات لـ 1493 فندقًا مختلفًا في 6 مدن. 

باستخدام Python ومجموعة بيانات مراجعات الفنادق وتحليل المشاعر في NLTK، يمكنك معرفة ما يلي:

* ما الكلمات والعبارات الأكثر تكرارًا في المراجعات؟
* هل ترتبط *الوسوم الرسمية* التي تصف الفندق بتقييمات المراجعات، (مثلًا، هل المراجعات الأكثر سلبية لفندق معين صادرة عن  *عائلات لديها أطفال صغار* أكثر من *مسافر منفرد*, وربما يشير ذلك إلى أن الفندق أفضل لـ *المسافرين المنفردين*?)
* هل تتفق درجات تحليل المشاعر في NLTK مع الدرجة الرقمية التي يمنحها مراجع الفندق؟

#### مجموعة البيانات

لنستكشف مجموعة البيانات التي نزّلتها وحفظتها محليًا. افتح الملف في محرر مثل VS Code أو حتى Excel.

رؤوس الأعمدة في مجموعة البيانات هي كما يلي:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

إليك تجميعها بطريقة قد تجعل فحصها أسهل: 
##### أعمدة الفندق

* `Hotel_Name`, `Hotel_Address`, `lat` (خط العرض), `lng` (خط الطول)
  * باستخدام *خط العرض* و *خط الطول* يمكنك رسم خريطة باستخدام Python تُظهر مواقع الفنادق (وربما تلوينها بحسب المراجعات السلبية والإيجابية)
  * Hotel_Address لا يبدو مفيدًا لنا على نحو واضح، وربما نستبدله باسم البلد لتسهيل الفرز والبحث

**أعمدة البيانات الوصفية لمراجعات الفندق**

* `Average_Score`
  * بحسب منشئ مجموعة البيانات، فإن هذا العمود هو *متوسط تقييم الفندق، ويُحسب استنادًا إلى أحدث تعليق خلال السنة الماضية*. تبدو هذه طريقة غير مألوفة لحساب التقييم، لكن هذه هي البيانات التي جُمعت آليًا، لذا يمكننا قبولها كما هي في الوقت الحالي. 
  
  ✅ استنادًا إلى الأعمدة الأخرى في هذه البيانات، هل يمكنك التفكير في طريقة أخرى لحساب متوسط التقييم؟

* `Total_Number_of_Reviews`
  * إجمالي عدد المراجعات التي تلقاها هذا الفندق؛ وليس واضحًا (من دون كتابة بعض التعليمات البرمجية) ما إذا كان ذلك يشير إلى المراجعات الموجودة في مجموعة البيانات.
* `Additional_Number_of_Scoring`
  * هذا يعني أنه تم تقديم تقييم للمراجعة، لكن المراجع لم يكتب مراجعة إيجابية أو سلبية

**أعمدة المراجعات**

- `Reviewer_Score`
  - هذه قيمة رقمية لا تتجاوز منزلة عشرية واحدة، وتقع بين الحدين الأدنى والأعلى 2.5 و10
  - لم يُوضَّح سبب كون 2.5 أدنى تقييم ممكن
- `Negative_Review`
  - إذا لم يكتب المراجع شيئًا، فسيحتوي هذا الحقل على "**لا توجد نقاط سلبية**"
  - لاحظ أن المراجع قد يكتب مراجعة إيجابية في عمود المراجعة السلبية (مثلًا: «لا يوجد شيء سيئ في هذا الفندق»)
- `Review_Total_Negative_Word_Counts`
  - تشير زيادة عدد الكلمات السلبية إلى تقييم أقل (من دون التحقق من المشاعر)
- `Positive_Review`
  - إذا لم يكتب المراجع شيئًا، فسيحتوي هذا الحقل على "**لا توجد نقاط إيجابية**"
  - لاحظ أن المراجع قد يكتب مراجعة سلبية في عمود المراجعة الإيجابية (مثلًا: «لا يوجد أي شيء جيد في هذا الفندق على الإطلاق»)
- `Review_Total_Positive_Word_Counts`
  - تشير زيادة عدد الكلمات الإيجابية إلى تقييم أعلى (من دون التحقق من المشاعر)
- `Review_Date` و `days_since_review`
  - قد يُستخدم مقياس لمدى حداثة المراجعة أو تقادمها (قد لا تكون المراجعات الأقدم دقيقة بقدر الأحدث، بسبب تغيّر إدارة الفندق أو إجراء تجديدات أو إضافة مسبح، وما إلى ذلك.)
- `Tags`
  - هذه أوصاف موجزة قد يختارها المراجع لوصف نوع النزيل الذي كانه (مثلًا، مسافر منفرد أو عائلة)، ونوع الغرفة التي أقام فيها، ومدة الإقامة، وكيفية إرسال المراجعة. 
  - للأسف، يسبب استخدام هذه الوسوم مشكلات؛ راجع القسم أدناه الذي يناقش مدى فائدتها

**أعمدة المراجعين**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - قد يرى البعض أن هذا عامل يمكن أخذه في الحسبان في نموذج التوصيات؛ فعلى سبيل المثال، إذا أمكنك تحديد أن المراجعين الأكثر نشاطًا، ممن كتبوا مئات المراجعات، يميلون إلى السلبية أكثر من الإيجابية. لكن لا يوجد معرّف فريد يحدد مراجع أي مراجعة بعينها، ولذلك لا يمكن ربطه بمجموعة من المراجعات. هناك 30 مراجعًا كتب كل منهم 100 مراجعة أو أكثر، لكن يصعب معرفة كيف يمكن أن يساعد ذلك نموذج التوصيات.
- `Reviewer_Nationality`
  - قد يعتقد البعض أن جنسيات معينة تميل إلى تقديم مراجعات إيجابية أو سلبية بسبب نزعة وطنية. توخَّ الحذر عند تضمين مثل هذه الآراء المستندة إلى الحكايات في نماذجك. فهذه صور نمطية وطنية (وأحيانًا عرقية،) وكان كل مراجع فردًا كتب مراجعة بناءً على تجربته. وربما تأثرت التجربة بعوامل كثيرة، مثل إقامات سابقة في الفنادق، والمسافة المقطوعة، والمزاج الشخصي. يصعب تبرير اعتبار الجنسية سببًا لدرجة المراجعة.

##### أمثلة

| متوسط التقييم | إجمالي عدد المراجعات | تقييم المراجع | المراجعة <br />السلبية                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | المراجعة الإيجابية                 | الوسوم                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | هذا ليس فندقًا حاليًا، بل موقع إنشاءات. تعرضت للرعب منذ الصباح الباكر وطوال اليوم بسبب ضجيج أعمال البناء غير المقبول، بينما كنت أستريح بعد رحلة طويلة وأعمل في الغرفة. كان الناس يعملون طوال اليوم، مثلًا باستخدام آلات ثقب في الغرف المجاورة. طلبت تغيير الغرفة، لكن لم تتوفر غرفة هادئة. وزاد الأمر سوءًا أنني دُفعت إلى دفع مبلغ زائد. غادرت الفندق مساءً لأن عليّ المغادرة مبكرًا جدًا للحاق برحلتي، وتلقيت فاتورة مناسبة. بعد يوم، فرض الفندق رسومًا أخرى من دون موافقتي، تجاوزت السعر المحجوز. إنه مكان مروّع. لا تعاقب نفسك بالحجز هنا | لا شيء. مكان مروّع. ابتعد عنه | رحلة عمل                                زوجان، غرفة مزدوجة قياسية، الإقامة ليلتين |

كما ترى، لم تكن إقامة هذا النزيل في الفندق مريحة. متوسط تقييم الفندق جيد، إذ يبلغ 7.8 وله 1945 مراجعة، لكن هذا المراجع منحه 2.5 وكتب 115 كلمة عن مدى سوء إقامته. لو لم يكتب شيئًا في عمود Positive_Review Positive_Review، لربما استنتجت أنه لم يكن هناك شيء إيجابي، لكنه كتب، للأسف، 7 كلمات تحذيرية. إذا اكتفينا بعدّ الكلمات بدلًا من النظر إلى معانيها أو مشاعرها، فقد نحصل على صورة مشوهة عن قصد المراجع. ومن الغريب أن تقييمه البالغ 2.5 محيّر؛ فإذا كانت الإقامة سيئة إلى هذا الحد، فلماذا منح الفندق أي نقاط أصلًا؟ عند التدقيق في مجموعة البيانات، ستلاحظ أن أدنى تقييم ممكن هو 2.5، وليس 0. أما أعلى تقييم ممكن فهو 10.

##### الوسوم

كما ذُكر أعلاه، تبدو فكرة استخدام `Tags` لتصنيف البيانات منطقية للوهلة الأولى. لكن هذه الوسوم غير موحّدة، ما يعني أن الخيارات في فندق معين قد تكون *غرفة مفردة*, *غرفة بسريرين منفردين*, و *غرفة مزدوجة*, بينما تكون في الفندق التالي *غرفة مفردة فاخرة*, *غرفة كوين كلاسيكية*, و *غرفة كينغ تنفيذية*. قد تكون هذه الأشياء متماثلة، لكن كثرة الاختلافات تجعل الخيارات كالتالي:

1. محاولة توحيد جميع المصطلحات وفق معيار واحد، وهي مهمة صعبة للغاية، إذ ليس من الواضح كيفية تحديد طريقة التحويل في كل حالة (مثلًا، *غرفة مفردة كلاسيكية* تُحوَّل إلى *غرفة مفردة* لكن *غرفة كوين سوبيريور مع إطلالة على حديقة الفناء أو المدينة* يصعب تحويلها إلى مصطلح موحّد أكثر بكثير)

1. يمكننا اتباع نهج معالجة اللغة الطبيعية وقياس تكرار مصطلحات معينة مثل *مسافر منفرد*, *مسافر بغرض العمل*, أو *عائلة لديها أطفال صغار* عند استخدامها لوصف كل فندق، وإدراج ذلك في حساب التوصيات  

تكون الوسوم عادةً (لكن ليس دائمًا) حقلًا واحدًا يحتوي على قائمة من 5 إلى 6 قيم مفصولة بفواصل، وتشمل *نوع الرحلة*, *نوع النزلاء*, *نوع الغرفة*, *عدد الليالي*, و *نوع الجهاز الذي أُرسلت منه المراجعة*. لكن بعض المراجعين لا يملؤون كل حقل، (وقد يتركون أحدها فارغًا)، لذا لا تكون القيم بالترتيب نفسه دائمًا.

لنأخذ مثالًا، *نوع المجموعة*. هناك 1025 احتمالًا فريدًا لهذا الحقل في `Tags` العمود، وللأسف لا يشير سوى بعضها إلى مجموعة (فبعضها يشير إلى نوع الغرفة، وما إلى ذلك). إذا رشّحت النتائج لتشمل تلك التي تذكر العائلة فقط، فستجد الكثير من *غرفة عائلية* النتائج من هذا النوع. وإذا أضفت المصطلح *مع*, أي احتساب قيم *عائلة مع* ، فستكون النتائج أفضل؛ إذ تحتوي أكثر من 80,000 نتيجة من أصل 515,000 على العبارة «عائلة مع أطفال صغار» أو «عائلة مع أطفال أكبر سنًا».

وهذا يعني أن عمود الوسوم ليس عديم الفائدة تمامًا بالنسبة إلينا، لكنه سيتطلب بعض العمل ليصبح مفيدًا.

##### متوسط تقييم الفندق

هناك عدد من الأمور الغريبة أو التناقضات في مجموعة البيانات لا أستطيع تفسيرها، لكنني أعرضها هنا لتكون على دراية بها عند إنشاء نماذجك. إذا توصلت إلى تفسيرها، فأخبرنا بذلك في قسم النقاش!

تحتوي مجموعة البيانات على الأعمدة التالية المتعلقة بمتوسط التقييم وعدد المراجعات: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

الفندق الوحيد الذي لديه أكبر عدد من المراجعات في مجموعة البيانات هذه هو *Britannia International Hotel Canary Wharf* إذ لديه 4789 مراجعة من أصل 515,000. لكن إذا نظرنا إلى قيمة `Total_Number_of_Reviews` Total_Number_of_Reviews لهذا الفندق، فسنجد أنها 9086. قد تستنتج أن هناك تقييمات كثيرة من دون مراجعات، لذا ربما ينبغي أن نضيف قيمة العمود `Additional_Number_of_Scoring` Additional_Number_of_Scoring. تبلغ تلك القيمة 2682، وإضافتها إلى 4789 تعطينا 7,471، وهو ما يزال أقل بـ 1615 من `Total_Number_of_Reviews`. 

إذا أخذت `Average_Score` الأعمدة، فقد تستنتج أن هذا هو متوسط المراجعات في مجموعة البيانات، لكن وصف مجموعة البيانات على Kaggle هو "*متوسط تقييم الفندق، ويُحسب استنادًا إلى أحدث تعليق خلال السنة الماضية*". لا يبدو ذلك مفيدًا جدًا، لكن يمكننا حساب متوسطنا الخاص استنادًا إلى درجات المراجعات في مجموعة البيانات. وباستخدام الفندق نفسه مثالًا، يبلغ متوسط تقييم الفندق 7.1، بينما يبلغ التقييم المحسوب (متوسط تقييم المراجعين *في* مجموعة البيانات) 6.8. وهذا قريب، لكنه ليس القيمة نفسها، ولا يسعنا إلا أن نخمن أن التقييمات التي منحتها `Additional_Number_of_Scoring` المراجعات رفعت المتوسط إلى 7.1. وللأسف، من دون وسيلة لاختبار هذا الافتراض أو إثباته، يصعب استخدام `Average_Score`, `Additional_Number_of_Scoring` و `Total_Number_of_Reviews` الثقة بالقيم عندما تستند إلى بيانات لا نملكها أو تشير إليها.

ولزيادة الأمر تعقيدًا، يبلغ متوسط التقييم المحسوب للفندق الذي يحتل المرتبة الثانية من حيث عدد المراجعات 8.12، بينما قيمة مجموعة البيانات `Average_Score` هي 8.1. فهل هذا التقارب مصادفة، أم أن هناك تناقضًا في بيانات الفندق الأول؟ 

وبالنظر إلى احتمال أن يكون هذا الفندق حالة شاذة، وأن معظم القيم الأخرى قد تكون متطابقة (لكن بعضها لا يتطابق لسبب ما،) سنكتب في الخطوة التالية برنامجًا قصيرًا لاستكشاف القيم في مجموعة البيانات وتحديد الاستخدام الصحيح (أو عدم الاستخدام) للقيم.

> 🚨 ملاحظة تحذيرية
>
> عند العمل مع مجموعة البيانات هذه، ستكتب شيفرة تحسب شيئًا من النص من دون الحاجة إلى قراءة النص أو تحليله بنفسك. هذا هو جوهر معالجة اللغة الطبيعية (NLP): تفسير المعنى أو المشاعر من دون الحاجة إلى أن يقوم بذلك شخص. ومع ذلك، قد تقرأ بعض التقييمات السلبية. أنصحك بألّا تفعل ذلك، لأنك لست مضطرًا إليه. بعض هذه التقييمات سخيف أو سلبي بشأن الفندق لأسباب غير ذات صلة، مثل «لم يكن الطقس رائعًا»، وهو أمر خارج عن سيطرة الفندق أو أي شخص آخر. لكن بعض التقييمات تنطوي أيضًا على جانب مظلم. فأحيانًا تكون التقييمات السلبية عنصرية أو متحيزة جنسيًا أو عمريًا. وهذا مؤسف، لكنه متوقع في مجموعة بيانات جُمعت من موقع ويب عام. يكتب بعض المقيّمين تقييمات قد تجدها غير مستساغة أو مزعجة أو مؤلمة. من الأفضل أن تدع الشيفرة تقيس المشاعر بدلًا من قراءتها بنفسك والانزعاج منها. ومع ذلك، فإن من يكتبون مثل هذه الأمور أقلية، لكنهم موجودون على أي حال. 

## تمرين - استكشاف البيانات
### تحميل البيانات

يكفي فحص البيانات بصريًا؛ حان الوقت الآن لكتابة بعض الشيفرات والحصول على بعض الإجابات! يستخدم هذا القسم مكتبة pandas. مهمتك الأولى هي التأكد من قدرتك على تحميل بيانات CSV وقراءتها. تحتوي مكتبة pandas على أداة سريعة لتحميل ملفات CSV، وتُخزَّن النتيجة في إطار بيانات، كما في الدروس السابقة. يحتوي ملف CSV الذي سنحمّله على أكثر من نصف مليون صف، لكن 17 عمودًا فقط. تتيح لك pandas طرقًا كثيرة وفعالة للتعامل مع إطار البيانات، بما في ذلك إمكانية إجراء عمليات على كل صف. 

من الآن فصاعدًا في هذا الدرس، ستجد مقتطفات شيفرة وبعض الشروح للشيفرة ونقاشًا حول معنى النتائج. استخدم _notebook.ipynb_ المرفق لكتابة شيفرتك.

لنبدأ بتحميل ملف البيانات الذي ستستخدمه:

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

بعد تحميل البيانات، يمكننا إجراء بعض العمليات عليها. أبقِ هذه الشيفرة في أعلى برنامجك للجزء التالي.

## استكشاف البيانات

في هذه الحالة، البيانات *منظَّفة*, أي إنها جاهزة للاستخدام، ولا تحتوي على أحرف بلغات أخرى قد تربك الخوارزميات التي تتوقع أحرفًا إنجليزية فقط. 

✅ قد تضطر إلى العمل على بيانات تحتاج إلى معالجة أولية لتنسيقها قبل تطبيق تقنيات معالجة اللغة الطبيعية، لكن ليس هذه المرة. لو اضطررت إلى ذلك، فكيف ستتعامل مع الأحرف غير الإنجليزية؟

خذ لحظة للتأكد من أنه يمكنك استكشاف البيانات بالشيفرة بعد تحميلها. من السهل جدًا أن ترغب في التركيز على `Negative_Review` و `Positive_Review` الأعمدة. فهي تحتوي على نصوص طبيعية ستعالجها خوارزميات معالجة اللغة الطبيعية لديك. لكن انتظر! قبل الانتقال إلى معالجة اللغة الطبيعية وتحليل المشاعر، اتبع الشيفرة أدناه للتحقق مما إذا كانت القيم الواردة في مجموعة البيانات تطابق القيم التي تحسبها باستخدام pandas.

## عمليات إطار البيانات

المهمة الأولى في هذا الدرس هي التحقق من صحة التأكيدات التالية، وذلك بكتابة شيفرة تفحص إطار البيانات (من دون تغييره).

> كما هو الحال في كثير من مهام البرمجة، توجد عدة طرق لإنجاز ذلك، لكن النصيحة الجيدة هي اختيار أبسط الطرق وأسهلها، لا سيما إن كان ذلك سيسهّل عليك فهم الشيفرة عند الرجوع إليها مستقبلًا. توفر إطارات البيانات واجهة برمجية شاملة، وغالبًا ما تتضمن طريقة فعالة لتنفيذ ما تريد.

تعامل مع الأسئلة التالية على أنها مهام برمجية، وحاول الإجابة عنها من دون الاطلاع على الحل. 

1. اطبع *شكل* إطار البيانات الذي حمّلته للتو (الشكل هو عدد الصفوف والأعمدة)
2. احسب عدد مرات ظهور جنسيات المقيّمين:
   1. كم عدد القيم المتميزة في العمود `Reviewer_Nationality` وما هي؟
   2. ما جنسية المقيّمين الأكثر شيوعًا في مجموعة البيانات؟ (اطبع البلد وعدد التقييمات)?
   3. ما الجنسيات العشر التالية الأكثر تكرارًا، وما عدد مرات ظهور كل منها؟
3. ما الفندق الذي حصل على أكبر عدد من التقييمات لكل واحدة من الجنسيات العشر الأكثر شيوعًا بين المقيّمين؟
4. كم عدد التقييمات لكل فندق (عدد مرات ظهور الفندق) في مجموعة البيانات؟
5. مع أن هناك `Average_Score` عمودًا لكل فندق في مجموعة البيانات، يمكنك أيضًا حساب متوسط الدرجة (بأخذ متوسط درجات جميع المقيّمين في مجموعة البيانات لكل فندق). أضف عمودًا جديدًا إلى إطار البيانات بعنوان العمود `Calc_Average_Score` ويحتوي على ذلك المتوسط المحسوب. 
6. هل توجد فنادق لها القيمة نفسها لـ (بعد التقريب إلى منزلة عشرية واحدة) `Average_Score` و `Calc_Average_Score`?
   1. حاول كتابة دالة Python تأخذ Series (صف) بوصفه وسيطًا، وتقارن القيم وتطبع رسالة عندما لا تتساوى. ثم استخدم الطريقة `.apply()` لمعالجة كل صف باستخدام الدالة.
7. احسب واطبع عدد الصفوف التي تحتوي في العمود `Negative_Review` على القيمة "No Negative" 
8. احسب واطبع عدد الصفوف التي تحتوي في العمود `Positive_Review` على القيمة "No Positive"
9. احسب واطبع عدد الصفوف التي تحتوي في العمود `Positive_Review` على القيمة "No Positive" **و** `Negative_Review` على القيمة "No Negative"
### إجابات الشيفرة

1. اطبع *شكل* إطار البيانات الذي حمّلته للتو (الشكل هو عدد الصفوف والأعمدة)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. احسب عدد مرات ظهور جنسيات المقيّمين:

   1. كم عدد القيم المتميزة في العمود `Reviewer_Nationality` وما هي؟
   2. ما جنسية المقيّمين الأكثر شيوعًا في مجموعة البيانات؟ (اطبع البلد وعدد التقييمات)?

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

   3. ما الجنسيات العشر التالية الأكثر تكرارًا، وما عدد مرات ظهور كل منها؟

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

3. ما الفندق الذي حصل على أكبر عدد من التقييمات لكل واحدة من الجنسيات العشر الأكثر شيوعًا بين المقيّمين؟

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

4. كم عدد التقييمات لكل فندق (عدد مرات ظهور الفندق) في مجموعة البيانات؟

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
   
   قد تلاحظ أن *العدد المحسوب في مجموعة البيانات* لا يطابق القيمة في `Total_Number_of_Reviews`. ليس واضحًا ما إذا كانت هذه القيمة في مجموعة البيانات تمثل إجمالي عدد التقييمات التي حصل عليها الفندق، مع عدم جمعها كلها، أم أنها ناتجة عن عملية حسابية أخرى. `Total_Number_of_Reviews` لا تُستخدم في النموذج بسبب هذا الغموض.

5. مع أن هناك `Average_Score` عمودًا لكل فندق في مجموعة البيانات، يمكنك أيضًا حساب متوسط الدرجة (بأخذ متوسط درجات جميع المقيّمين في مجموعة البيانات لكل فندق). أضف عمودًا جديدًا إلى إطار البيانات بعنوان العمود `Calc_Average_Score` ويحتوي على ذلك المتوسط المحسوب. اطبع الأعمدة `Hotel_Name`, `Average_Score`، و `Calc_Average_Score`.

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

   قد تتساءل أيضًا عن قيمة `Average_Score` وعن سبب اختلافها أحيانًا عن متوسط الدرجة المحسوب. بما أننا لا نستطيع معرفة سبب تطابق بعض القيم واختلاف غيرها، فمن الأسلم في هذه الحالة استخدام درجات التقييمات المتاحة لدينا لحساب المتوسط بأنفسنا. ومع ذلك، تكون الفروق صغيرة جدًا عادةً. إليك الفنادق التي سجّلت أكبر انحراف بين متوسط مجموعة البيانات والمتوسط المحسوب:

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

   بما أن فندقًا واحدًا فقط لديه فرق في الدرجة أكبر من 1، فربما يمكننا تجاهل الفرق واستخدام متوسط الدرجة المحسوب.

6. احسب واطبع عدد الصفوف التي تحتوي في العمود `Negative_Review` على القيمة "No Negative" 

7. احسب واطبع عدد الصفوف التي تحتوي في العمود `Positive_Review` على القيمة "No Positive"

8. احسب واطبع عدد الصفوف التي تحتوي في العمود `Positive_Review` على القيمة "No Positive" **و** `Negative_Review` على القيمة "No Negative"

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

## طريقة أخرى

طريقة أخرى لعد العناصر من دون استخدام تعبيرات Lambda، واستخدام sum لعد الصفوف:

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

   ربما لاحظت وجود 127 صفًا يحتوي فيها العمودان على القيمتين "No Negative" و"No Positive" `Negative_Review` و `Positive_Review` على التوالي. وهذا يعني أن المقيّم أعطى الفندق درجة رقمية، لكنه امتنع عن كتابة تقييم إيجابي أو سلبي. ولحسن الحظ، عدد هذه الصفوف قليل (127 من أصل 515738، أي 0.02%)لذا من المرجح ألا يؤثر ذلك في نموذجنا أو نتائجنا بأي اتجاه محدد. لكن ربما لم تتوقع وجود صفوف بلا تقييمات في مجموعة بيانات للتقييمات، لذا يجدر استكشاف البيانات لاكتشاف مثل هذه الصفوف.

بعد استكشاف مجموعة البيانات، ستعمل في الدرس التالي على تصفية البيانات وإضافة بعض تحليلات المشاعر.

---
## 🚀 تحدٍّ

يوضح هذا الدرس، كما رأينا في الدروس السابقة، مدى الأهمية القصوى لفهم بياناتك وخصائصها قبل إجراء العمليات عليها. وتتطلب البيانات النصية على وجه الخصوص تدقيقًا متأنيًا. استكشف مجموعات بيانات متنوعة غنية بالنصوص، وانظر إن كان بإمكانك اكتشاف جوانب قد تُدخل تحيزًا أو تشوّه المشاعر في النموذج. 

## [اختبار ما بعد المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## مراجعة ودراسة ذاتية

استكشف [مسار التعلّم هذا حول معالجة اللغة الطبيعية](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) للتعرّف على الأدوات التي يمكنك تجربتها عند إنشاء نماذج تعتمد بكثافة على الكلام والنصوص.

## واجب 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->