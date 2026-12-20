# تحلیل احساسات با استفاده از نقدهای هتل‌ها — پردازش داده‌ها

در این بخش، از فنون درس‌های پیشین برای انجام تحلیل اکتشافی داده‌ها روی یک مجموعه‌دادهٔ بزرگ استفاده می‌کنید. پس از آن‌که با کاربرد ستون‌های مختلف به‌خوبی آشنا شدید، یاد می‌گیرید: 

- چگونه ستون‌های غیرضروری را حذف کنید
- چگونه بر اساس ستون‌های موجود، داده‌های جدیدی محاسبه کنید
- چگونه مجموعه‌دادهٔ حاصل را برای استفاده در چالش پایانی ذخیره کنید

## [آزمون پیش از درس](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### مقدمه

تا اینجا آموخته‌اید که داده‌های متنی با داده‌های عددی تفاوت زیادی دارند. اگر متن را انسان نوشته یا بیان کرده باشد، می‌توان آن را برای یافتن الگوها و بسامدها، احساسات و معنا تحلیل کرد. در این درس با یک مجموعه‌دادهٔ واقعی و چالشی واقعی روبه‌رو می‌شوید: **[داده‌های 515K نقد هتل در اروپا](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** و دارای مجوز [CC0: مالکیت عمومی](https://creativecommons.org/publicdomain/zero/1.0/). این داده‌ها از منابع عمومی Booking.com استخراج شده‌اند. سازندهٔ مجموعه‌داده Jiashen Liu است.

### آماده‌سازی

به موارد زیر نیاز دارید:

* توانایی اجرای دفترچه‌های یادداشت .ipynb با Python 3
* pandas
* NLTK، [که باید آن را به‌صورت محلی نصب کنید](https://www.nltk.org/install.html)
* مجموعه‌داده‌ای که در Kaggle در دسترس است [داده‌های 515K نقد هتل در اروپا](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). حجم آن پس از بازکردن فشرده‌سازی حدود ۲۳۰ مگابایت است. آن را در پوشهٔ ریشه `/data` مربوط به این درس‌های NLP دانلود کنید.

## تحلیل اکتشافی داده‌ها

در این چالش فرض می‌شود که با استفاده از تحلیل احساسات و امتیازهای نقد مهمانان، در حال ساخت یک ربات پیشنهاددهندهٔ هتل هستید. مجموعه‌داده‌ای که استفاده می‌کنید شامل نقدهای ۱۴۹۳ هتل مختلف در ۶ شهر است. 

با استفاده از Python، مجموعه‌دادهٔ نقدهای هتل و تحلیل احساسات NLTK می‌توانید دریابید:

* کدام واژه‌ها و عبارت‌ها در نقدها بیشترین کاربرد را دارند؟
* آیا *برچسب‌های* رسمی توصیف‌کنندهٔ هتل با امتیازهای نقد همبستگی دارند؟ (برای مثال، آیا نقدهای منفی‌تر دربارهٔ یک هتل خاص از سوی  *خانواده‌های دارای فرزندان خردسال* است تا از سوی *مسافران تنها*, که شاید نشان دهد آن هتل برای *مسافران تنها*?)
* مناسب‌تر است؟ آیا امتیازهای احساسات NLTK با امتیاز عددیِ منتقد هتل «هم‌خوانی» دارند؟

#### مجموعه‌داده

بیایید مجموعه‌داده‌ای را که دانلود کرده و به‌صورت محلی ذخیره کرده‌اید بررسی کنیم. فایل را در ویرایشگری مانند VS Code یا حتی Excel باز کنید.

سرستون‌های مجموعه‌داده به این شرح‌اند:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

در اینجا آن‌ها را به شکلی گروه‌بندی کرده‌ایم که شاید بررسی‌شان آسان‌تر باشد: 
##### ستون‌های هتل

* `Hotel_Name`, `Hotel_Address`, `lat` (عرض جغرافیایی), `lng` (طول جغرافیایی)
  * با استفاده از *lat* و *lng* می‌توانید با Python نقشه‌ای رسم کنید که موقعیت هتل‌ها را نشان دهد (و شاید آن‌ها را بر اساس نقدهای مثبت و منفی رنگ‌بندی کنید)
  * Hotel_Address برای ما کاربرد آشکاری ندارد و احتمالاً برای آسان‌ترکردن مرتب‌سازی و جست‌وجو، آن را با نام یک کشور جایگزین می‌کنیم

**ستون‌های فرادادهٔ هتل**

* `Average_Score`
  * به گفتهٔ سازندهٔ مجموعه‌داده، این ستون نشان‌دهندهٔ *میانگین امتیاز هتل است که بر اساس جدیدترین نظر در یک سال گذشته محاسبه شده*. این روش محاسبهٔ امتیاز کمی نامتعارف به نظر می‌رسد، اما داده‌ها به همین شکل استخراج شده‌اند؛ بنابراین فعلاً می‌توانیم آن را همان‌طور که هست بپذیریم. 
  
  ✅ با توجه به ستون‌های دیگر این داده‌ها، می‌توانید روش دیگری برای محاسبهٔ میانگین امتیاز پیشنهاد کنید؟

* `Total_Number_of_Reviews`
  * تعداد کل نقدهایی که این هتل دریافت کرده است؛ مشخص نیست (بدون نوشتن مقداری کد) که آیا منظور نقدهای موجود در مجموعه‌داده است یا نه.
* `Additional_Number_of_Scoring`
  * یعنی امتیاز نقد ثبت شده، اما منتقد نقد مثبت یا منفی‌ای ننوشته است

**ستون‌های نقد**

- `Reviewer_Score`
  - این یک مقدار عددی با حداکثر یک رقم اعشار است که بین کمینه و بیشینهٔ ۲٫۵ و ۱۰ قرار دارد
  - توضیح داده نشده که چرا ۲٫۵ کمترین امتیاز ممکن است
- `Negative_Review`
  - اگر منتقد چیزی ننوشته باشد، این فیلد مقدار "**بدون مورد منفی**"
  - توجه داشته باشید که ممکن است منتقد در ستون نقد منفی، نقدی مثبت بنویسد (برای مثال، «هیچ چیز بدی در این هتل نیست»)
- `Review_Total_Negative_Word_Counts`
  - تعداد بیشتر واژه‌های منفی نشان‌دهندهٔ امتیاز پایین‌تر است (بدون بررسی بار احساسی متن)
- `Positive_Review`
  - اگر منتقد چیزی ننوشته باشد، این فیلد مقدار "**بدون مورد مثبت**"
  - توجه داشته باشید که ممکن است منتقد در ستون نقد مثبت، نقدی منفی بنویسد (برای مثال، «اصلاً هیچ چیز خوبی در این هتل نیست»)
- `Review_Total_Positive_Word_Counts`
  - تعداد بیشتر واژه‌های مثبت نشان‌دهندهٔ امتیاز بالاتر است (بدون بررسی بار احساسی متن)
- `Review_Date` و `days_since_review`
  - ممکن است معیاری برای تازگی یا کهنگی نقد در نظر گرفته شود (نقدهای قدیمی‌تر شاید به‌اندازهٔ نقدهای جدید دقیق نباشند، چون مدیریت هتل عوض شده، بازسازی انجام گرفته یا مثلاً استخری ساخته شده است)
- `Tags`
  - این‌ها توصیف‌های کوتاهی هستند که منتقد می‌تواند برای شرح نوع مهمانی که بوده انتخاب کند (برای مثال، مسافر تنها یا خانواده)، نوع اتاق، مدت اقامت و شیوهٔ ارسال نقد. 
  - متأسفانه استفاده از این برچسب‌ها مسئله‌ساز است؛ بخش زیر را که دربارهٔ کاربرد آن‌ها بحث می‌کند بررسی کنید

**ستون‌های منتقد**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - برای نمونه، اگر می‌توانستید تشخیص دهید که منتقدان پُرکارتر با صدها نقد، بیشتر احتمال دارد نقد منفی بنویسند تا مثبت، شاید این عامل در یک مدل پیشنهاددهنده مفید باشد. بااین‌حال، منتقد هر نقد مشخص با کدی یکتا شناسایی نشده است؛ بنابراین نمی‌توان نقدها را به مجموعه‌ای از نقدهای او پیوند داد. ۳۰ منتقد وجود دارند که هرکدام دست‌کم ۱۰۰ نقد نوشته‌اند، اما مشخص نیست این موضوع چگونه می‌تواند به مدل پیشنهاددهنده کمک کند.
- `Reviewer_Nationality`
  - برخی ممکن است تصور کنند که به‌دلیل گرایش ملی، احتمال دارد برخی ملیت‌ها نقدهای مثبت‌تر یا منفی‌تری بنویسند. مراقب باشید چنین برداشت‌های حکایت‌محوری را وارد مدل‌هایتان نکنید. این‌ها کلیشه‌های ملی (و گاهی نژادی) هستند؛ هر منتقد فردی بوده که بر اساس تجربهٔ خود نقدی نوشته است. این تجربه ممکن است از صافی عوامل گوناگونی گذشته باشد، مانند اقامت‌های قبلی در هتل، مسافت سفر و خلق‌وخوی شخصی. توجیه این‌که ملیت فرد علت امتیاز نقدش بوده، دشوار است.

##### نمونه‌ها

| میانگین امتیاز | تعداد کل نقدها | امتیاز منتقد | نقد <br />منفی                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | نقد مثبت                 | برچسب‌ها                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | این مکان در حال حاضر هتل نیست و کارگاه ساختمانی است. از صبح زود و در تمام طول روز، هنگام استراحت پس از سفری طولانی و کار در اتاق، با سروصدای غیرقابل‌قبول ساخت‌وساز وحشت‌زده شدم. تمام روز در اتاق‌های مجاور کار می‌کردند، مثلاً با چکش‌های بادی. درخواست کردم اتاقم را عوض کنند، اما اتاق ساکتی موجود نبود. بدتر از همه، مبلغی بیش از حد از من گرفتند. چون پروازم خیلی زود بود، عصر تسویه‌حساب کردم و صورت‌حساب مناسبی دریافت کردم. یک روز بعد، هتل بدون اجازهٔ من و بیش از مبلغ رزروشده، هزینهٔ دیگری دریافت کرد. جای وحشتناکی است. با رزرو اینجا خودتان را عذاب ندهید | هیچ‌چیز. جای وحشتناکی است؛ از آن دوری کنید | سفر کاری                                زوج، اتاق دونفرهٔ استاندارد، اقامت ۲ شب |

همان‌طور که می‌بینید، این مهمان اقامت خوشایندی در این هتل نداشته است. میانگین امتیاز هتل ۷٫۸ و تعداد نقدها ۱۹۴۵ است، اما این منتقد به آن امتیاز ۲٫۵ داده و ۱۱۵ واژه دربارهٔ ناخوشایندبودن اقامتش نوشته است. اگر در ستون Positive_Review چیزی نمی‌نوشت، شاید می‌شد حدس زد که هیچ نکتهٔ مثبتی وجود نداشته است؛ اما او ۷ واژهٔ هشداردهنده نوشته است. اگر به‌جای معنا یا احساس واژه‌ها، فقط تعدادشان را می‌شمردیم، ممکن بود برداشت نادرستی از قصد منتقد داشته باشیم. عجیب است که امتیاز ۲٫۵ او گیج‌کننده است؛ چون اگر اقامت در آن هتل تا این حد بد بوده، چرا اصلاً امتیازی داده است؟ با بررسی دقیق مجموعه‌داده می‌بینید که کمترین امتیاز ممکن ۲٫۵ است، نه صفر. بیشترین امتیاز ممکن ۱۰ است.

##### برچسب‌ها

همان‌طور که پیش‌تر اشاره شد، در نگاه اول، استفاده از `Tags` برای دسته‌بندی داده‌ها منطقی به نظر می‌رسد. متأسفانه این برچسب‌ها استاندارد نیستند؛ بنابراین ممکن است گزینه‌های یک هتل *اتاق یک‌نفره*, *اتاق دوتخته*, و *اتاق دونفره*, باشند، اما در هتل بعدی گزینه‌ها این‌طور باشند: *اتاق یک‌نفرهٔ لوکس*, *اتاق کویین کلاسیک*, و *اتاق کینگ اجرایی*. ممکن است این‌ها به یک چیز اشاره کنند، اما تنوع آن‌ها آن‌قدر زیاد است که باید یکی از این راه‌ها را انتخاب کرد:

1. تلاش کنیم همهٔ اصطلاحات را به یک استاندارد واحد تبدیل کنیم؛ کاری بسیار دشوار، چون در هر مورد مسیر تبدیل مشخص نیست (برای مثال، *اتاق یک‌نفرهٔ کلاسیک* به *اتاق یک‌نفره* تبدیل می‌شود، اما *اتاق کویین سوپریور با دید به حیاط یا شهر* تبدیل دشوارتری دارد)

1. می‌توانیم از رویکرد NLP استفاده کنیم و بسامد اصطلاحات مشخصی را اندازه بگیریم، مانند *تنها*, *مسافر کاری*, یا *خانواده با فرزندان خردسال* در هر هتل و آن را در پیشنهاددهی لحاظ کنیم  

برچسب‌ها معمولاً (اما نه همیشه) در یک فیلد واحد قرار می‌گیرند و شامل فهرستی از ۵ تا ۶ مقدار جداشده با ویرگول هستند که با این موارد مطابقت دارند: *نوع سفر*, *نوع مهمانان*, *نوع اتاق*, *تعداد شب‌ها*, و *نوع دستگاهی که نقد با آن ارسال شده است*. بااین‌حال، چون برخی منتقدان همهٔ فیلدها را پر نمی‌کنند (ممکن است یکی از آن‌ها را خالی بگذارند)، مقادیر همیشه به ترتیب یکسانی قرار ندارند.

برای نمونه، *نوع گروه*. در این فیلد ۱۰۲۵ حالت منحصربه‌فرد وجود دارد؛ در `Tags` ستون، و متأسفانه فقط بعضی از آن‌ها به گروه اشاره دارند (و برخی به نوع اتاق و غیره مربوط‌اند). اگر فقط مواردی را فیلتر کنید که به خانواده اشاره دارند، نتایج زیادی شامل *اتاق خانوادگی* می‌شوند. اگر عبارت *با*, را هم در نظر بگیرید؛ یعنی مقادیر *خانواده با* را بشمارید، نتایج بهتر می‌شوند؛ از میان ۵۱۵٬۰۰۰ نتیجه، بیش از ۸۰٬۰۰۰ مورد عبارت «خانواده با فرزندان خردسال» یا «خانواده با فرزندان بزرگ‌تر» را دارند.

پس ستون برچسب‌ها کاملاً بی‌فایده نیست، اما برای مفیدکردنش باید کمی روی آن کار کنیم.

##### میانگین امتیاز هتل

چند مورد عجیب یا ناسازگاری در مجموعه‌داده وجود دارد که نمی‌توانم دلیلشان را پیدا کنم؛ اما آن‌ها را اینجا نشان می‌دهم تا هنگام ساخت مدل‌هایتان از وجودشان آگاه باشید. اگر علت را پیدا کردید، لطفاً در بخش گفت‌وگو به ما اطلاع دهید!

مجموعه‌داده ستون‌های زیر را دربارهٔ میانگین امتیاز و تعداد نقدها دارد: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

هتلی که در این مجموعه‌داده بیشترین تعداد نقد را دارد، *هتل بریتانیا اینترنشنال کانری وارف* است و ۴۷۸۹ نقد از مجموع ۵۱۵٬۰۰۰ نقد دارد. اما اگر مقدار `Total_Number_of_Reviews` این هتل را بررسی کنیم، ۹۰۸۶ است. شاید حدس بزنید که امتیازهای بسیار بیشتری بدون نقد وجود دارد؛ پس شاید باید مقدار ستون `Additional_Number_of_Scoring` را هم اضافه کنیم. آن مقدار ۲۶۸۲ است و با افزودنش به ۴۷۸۹، عدد ۷۴۷۱ به دست می‌آید که هنوز ۱۶۱۵ تا از `Total_Number_of_Reviews`. 

کمتر است. اگر ستون‌های `Average_Score` را بررسی کنید، شاید حدس بزنید که این مقدار میانگین نقدهای موجود در مجموعه‌داده است؛ اما توضیحات Kaggle چنین است: "*میانگین امتیاز هتل که بر اساس جدیدترین نظر در یک سال گذشته محاسبه شده است*". این چندان مفید به نظر نمی‌رسد، اما می‌توانیم میانگین خودمان را بر اساس امتیازهای نقد موجود در مجموعه‌داده محاسبه کنیم. اگر همان هتل را مثال بگیریم، میانگین امتیاز هتل ۷٫۱ اعلام شده، اما امتیاز محاسبه‌شده (میانگین امتیاز منتقدان *در* مجموعه‌داده) ۶٫۸ است. این مقدار نزدیک است، اما یکسان نیست؛ تنها می‌توان حدس زد که امتیازهای داده‌شده در `Additional_Number_of_Scoring` نقدها میانگین را به ۷٫۱ رسانده‌اند. متأسفانه، بدون راهی برای آزمودن یا اثبات این ادعا، استفاده از آن یا اعتماد به آن دشوار است `Average_Score`, `Additional_Number_of_Scoring` و `Total_Number_of_Reviews` وقتی این مقادیر بر پایهٔ داده‌هایی باشند که در اختیار نداریم، یا به آن‌ها ارجاع دهند.

برای پیچیده‌ترشدن موضوع، میانگین امتیاز محاسبه‌شدهٔ هتلی که دومین تعداد نقد را دارد ۸٫۱۲ است و مقدار مجموعه‌داده `Average_Score` برابر با ۸٫۱ است. آیا این تطابق امتیاز درست تصادفی است یا هتل اول ناسازگاری دارد؟ 

با توجه به این احتمال که این هتل‌ها داده‌های پرت باشند و شاید بیشتر مقادیر با هم سازگار باشند، (اما بعضی به دلیلی سازگار نباشند،) در مرحلهٔ بعد برنامه‌ای کوتاه می‌نویسیم تا مقادیر موجود در مجموعه‌داده را بررسی کنیم و کاربرد درستشان را مشخص کنیم (یا مشخص کنیم که نباید از آن‌ها استفاده کرد) .

> 🚨 نکته‌ای برای احتیاط
>
> هنگام کار با این مجموعه‌داده، کدی می‌نویسید که چیزی را از متن محاسبه می‌کند، بی‌آنکه لازم باشد خودتان متن را بخوانید یا تحلیل کنید. این اساس NLP است: تفسیر معنا یا احساسات بدون نیاز به انجام این کار توسط انسان. بااین‌حال، ممکن است بعضی از نظرهای منفی را بخوانید. از شما می‌خواهم این کار را نکنید، چون نیازی به آن نیست. بعضی از این نظرها بی‌اهمیت یا نامربوط‌اند؛ مانند نظر منفی دربارهٔ هتل که می‌گوید «هوا خوب نبود»؛ چیزی که از کنترل هتل، یا درواقع هر کس دیگری، خارج است. اما بعضی نظرها روی تاریک‌تری هم دارند. گاهی نظرهای منفی نژادپرستانه، جنسیت‌زده یا سن‌گرایانه هستند. این مایهٔ تأسف است، اما در مجموعه‌داده‌ای که از یک وب‌سایت عمومی استخراج شده باشد، دور از انتظار نیست. بعضی از نظر‌دهندگان نظرهایی می‌گذارند که ممکن است آن‌ها را ناخوشایند، ناراحت‌کننده یا آزاردهنده بیابید. بهتر است بگذارید کد احساسات را بسنجد تا اینکه خودتان نظرها را بخوانید و ناراحت شوید. البته فقط اقلیتی چنین چیزهایی می‌نویسند، اما به‌هرحال چنین افرادی وجود دارند. 

## تمرین - کاوش داده‌ها
### بارگذاری داده‌ها

دیگر به‌اندازهٔ کافی داده‌ها را به‌صورت بصری بررسی کرده‌اید؛ حالا کدی می‌نویسید و پاسخ‌هایی به دست می‌آورید! این بخش از کتابخانهٔ pandas استفاده می‌کند. نخستین کاری که باید انجام دهید، اطمینان از توانایی‌تان در بارگذاری و خواندن داده‌های CSV است. کتابخانهٔ pandas بارگذار سریعی برای CSV دارد و نتیجه، مانند درس‌های پیشین، در یک dataframe قرار می‌گیرد. فایل CSV که بارگذاری می‌کنیم بیش از نیم میلیون ردیف، اما فقط ۱۷ ستون دارد. Pandas راه‌های قدرتمند بسیاری برای کار با dataframe در اختیارتان می‌گذارد، ازجمله امکان انجام عملیات روی تک‌تک ردیف‌ها. 

از اینجا به بعدِ درس، قطعه‌کدهایی خواهید دید که همراه با توضیحاتی دربارهٔ کد و بحثی دربارهٔ معنای نتایج هستند. از _notebook.ipynb_ پیوست برای نوشتن کدتان استفاده کنید.

بیایید با بارگذاری فایل داده‌ای که قرار است استفاده کنید شروع کنیم:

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

حالا که داده‌ها بارگذاری شده‌اند، می‌توانیم عملیاتی روی آن‌ها انجام دهیم. این کد را برای بخش بعدی، در بالای برنامه‌تان نگه دارید.

## کاوش داده‌ها

در این مورد، داده‌ها از قبل *پاک‌سازی‌شده‌اند*, ، یعنی آمادهٔ کار هستند و نویسه‌هایی از زبان‌های دیگر ندارند که ممکن است الگوریتم‌هایی را که انتظار دارند فقط با نویسه‌های انگلیسی سروکار داشته باشند، دچار مشکل کنند. 

✅ ممکن است لازم باشد با داده‌هایی کار کنید که پیش از به‌کارگیری روش‌های NLP به پردازش اولیه و قالب‌بندی نیاز دارند، اما این بار چنین نیست. اگر لازم بود، با نویسه‌های غیرا‌نگلیسی چطور برخورد می‌کردید؟

لحظه‌ای وقت بگذارید و مطمئن شوید پس از بارگذاری داده‌ها می‌توانید با کد آن‌ها را کاوش کنید. خیلی راحت ممکن است بخواهید روی ستون‌های `Negative_Review` و `Positive_Review` تمرکز کنید! این ستون‌ها از متن طبیعی پر شده‌اند تا الگوریتم‌های NLP شما آن‌ها را پردازش کنند. اما صبر کنید! پیش از آنکه سراغ NLP و تحلیل احساسات بروید، کد زیر را دنبال کنید تا مشخص شود آیا مقادیر درج‌شده در مجموعه‌داده با مقادیری که با pandas محاسبه می‌کنید مطابقت دارند یا نه.

## عملیات dataframe

نخستین کار در این درس، بررسی درستی گزاره‌های زیر است؛ برای این کار کدی بنویسید که dataframe را بررسی کند (بی‌آنکه آن را تغییر دهد).

> مانند بسیاری از کارهای برنامه‌نویسی، برای انجام این کار چندین راه وجود دارد؛ اما توصیهٔ خوب این است که کار را تا جای ممکن به ساده‌ترین و آسان‌ترین روش انجام دهید، به‌ویژه اگر این کار باعث شود وقتی در آینده دوباره به کدتان برمی‌گردید، فهم آن آسان‌تر باشد. برای dataframeها، یک API جامع وجود دارد که اغلب روشی برای انجام کار موردنظرتان به‌شکلی کارآمد در اختیار می‌گذارد.

پرسش‌های زیر را به‌عنوان تمرین‌های کدنویسی در نظر بگیرید و سعی کنید بدون نگاه‌کردن به پاسخ، آن‌ها را حل کنید. 

1. چاپ کنید *shape* دیتافریمی را که همین حالا بارگذاری کرده‌اید (shape تعداد ردیف‌ها و ستون‌هاست)
2. فراوانی ملیت‌های نظر‌دهندگان را محاسبه کنید:
   1. چند مقدار متمایز برای ستون وجود دارد `Reviewer_Nationality` و آن مقادیر کدام‌اند؟
   2. کدام ملیتِ نظر‌دهنده در مجموعه‌داده از همه رایج‌تر است (کشور و تعداد نظرها را چاپ کنید)?
   3. ۱۰ ملیت بعدی که بیشترین فراوانی را دارند کدام‌اند و فراوانی هرکدام چقدر است؟
3. برای هر یک از ۱۰ ملیتِ نظر‌دهندهٔ رایج، کدام هتل بیشترین تعداد نظر را داشته است؟
4. برای هر هتل چند نظر وجود دارد (فراوانی هتل) در مجموعه‌داده؟
5. بااینکه یک ستون `Average_Score` برای هر هتل در مجموعه‌داده وجود دارد، می‌توانید میانگین امتیاز را نیز محاسبه کنید (یعنی میانگین تمام امتیازهای نظر‌دهندگان در مجموعه‌داده را برای هر هتل به دست آورید). یک ستون جدید با سرستون `Calc_Average_Score` به dataframe خود اضافه کنید تا میانگین محاسبه‌شده را دربر بگیرد. 
6. آیا هتل‌هایی وجود دارند که (گردشده تا یک رقم اعشار) `Average_Score` برابر داشته باشند؟ `Calc_Average_Score`?
   1. سعی کنید تابعی در Python بنویسید که یک Series (ردیف) را به‌عنوان آرگومان بگیرد و مقادیر را با هم مقایسه کند و هرگاه برابر نبودند، پیامی چاپ کند. سپس از روش `.apply()` برای اجرای تابع روی تک‌تک ردیف‌ها استفاده کنید.
7. محاسبه و چاپ کنید چند ردیف مقدار ستون `Negative_Review` برابر با «No Negative» دارند 
8. محاسبه و چاپ کنید چند ردیف مقدار ستون `Positive_Review` برابر با «No Positive» دارند
9. محاسبه و چاپ کنید چند ردیف مقدار ستون `Positive_Review` برابر با «No Positive» دارند **و** `Negative_Review` مقدار «No Negative» دارند
### پاسخ‌های کدنویسی

1. چاپ کنید *shape* دیتافریمی را که همین حالا بارگذاری کرده‌اید (shape تعداد ردیف‌ها و ستون‌هاست)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. فراوانی ملیت‌های نظر‌دهندگان را محاسبه کنید:

   1. چند مقدار متمایز برای ستون وجود دارد `Reviewer_Nationality` و آن مقادیر کدام‌اند؟
   2. کدام ملیتِ نظر‌دهنده در مجموعه‌داده از همه رایج‌تر است (کشور و تعداد نظرها را چاپ کنید)?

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

   3. ۱۰ ملیت بعدی که بیشترین فراوانی را دارند کدام‌اند و فراوانی هرکدام چقدر است؟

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

3. برای هر یک از ۱۰ ملیتِ نظر‌دهندهٔ رایج، کدام هتل بیشترین تعداد نظر را داشته است؟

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

4. برای هر هتل چند نظر وجود دارد (فراوانی هتل) در مجموعه‌داده؟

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
   
   شاید متوجه شده باشید که تعدادِ *ثبت‌شده در مجموعه‌داده* با مقدارِ `Total_Number_of_Reviews`مطابقت ندارد. مشخص نیست این مقدار در مجموعه‌داده نشان‌دهندهٔ تعداد کل نظرهای هتل بوده، اما همهٔ آن‌ها استخراج نشده‌اند، یا بر اساس محاسبه‌ای دیگر به دست آمده است. `Total_Number_of_Reviews` به‌دلیل این ابهام، در مدل استفاده نمی‌شود.

5. بااینکه یک ستون `Average_Score` برای هر هتل در مجموعه‌داده وجود دارد، می‌توانید میانگین امتیاز را نیز محاسبه کنید (یعنی میانگین تمام امتیازهای نظر‌دهندگان در مجموعه‌داده را برای هر هتل به دست آورید). یک ستون جدید با سرستون `Calc_Average_Score` به dataframe خود اضافه کنید تا میانگین محاسبه‌شده را دربر بگیرد. ستون‌های `Hotel_Name`, `Average_Score`و `Calc_Average_Score`.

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

   همچنین ممکن است دربارهٔ مقدار `Average_Score` و اینکه چرا گاهی با میانگین امتیاز محاسبه‌شده تفاوت دارد، کنجکاو باشید. چون نمی‌توانیم بدانیم چرا بعضی از مقادیر با هم مطابقت دارند و بعضی دیگر تفاوت دارند، در این مورد بهتر است برای محاسبهٔ میانگین، از امتیازهای نظرهایی که در اختیار داریم استفاده کنیم. البته این تفاوت‌ها معمولاً بسیار ناچیزند؛ در ادامه هتل‌هایی آمده‌اند که بیشترین انحراف را از میانگین مجموعه‌داده و میانگین محاسبه‌شده دارند:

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

   ازآنجاکه فقط اختلاف امتیاز یک هتل بیشتر از ۱ است، احتمالاً می‌توانیم از این تفاوت چشم‌پوشی کنیم و از میانگین امتیاز محاسبه‌شده استفاده کنیم.

6. محاسبه و چاپ کنید چند ردیف مقدار ستون `Negative_Review` برابر با «No Negative» دارند 

7. محاسبه و چاپ کنید چند ردیف مقدار ستون `Positive_Review` برابر با «No Positive» دارند

8. محاسبه و چاپ کنید چند ردیف مقدار ستون `Positive_Review` برابر با «No Positive» دارند **و** `Negative_Review` مقدار «No Negative» دارند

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

## روش دیگر

روش دیگری برای شمارش موارد، بدون Lambda و با استفاده از sum برای شمارش ردیف‌ها:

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

   شاید متوجه شده باشید که ۱۲۷ ردیف، برای ستون‌های `Negative_Review` و `Positive_Review` به‌ترتیب، هم مقدار «No Negative» و هم مقدار «No Positive» دارند. این یعنی نظر‌دهنده به هتل امتیاز عددی داده، اما از نوشتن نظر مثبت یا منفی خودداری کرده است. خوشبختانه تعداد این ردیف‌ها کم است (۱۲۷ مورد از ۵۱۵۷۳۸، یا ۰٫۰۲٪)؛ بنابراین احتمالاً مدل یا نتایج ما را به هیچ‌یک از جهت‌ها منحرف نمی‌کند. بااین‌حال، شاید انتظار نداشته باشید مجموعه‌داده‌ای از نظرها ردیف‌هایی بدون هیچ نظری داشته باشد؛ پس بهتر است داده‌ها را بررسی کنید تا چنین ردیف‌هایی را پیدا کنید.

حالا که مجموعه‌داده را کاوش کرده‌اید، در درس بعدی داده‌ها را فیلتر می‌کنید و تحلیل احساسات را به آن‌ها می‌افزایید.

---
## 🚀 چالش

این درس، همان‌طور که در درس‌های پیشین دیدیم، نشان می‌دهد که پیش از انجام عملیات روی داده‌ها، شناخت دقیق آن‌ها و ویژگی‌های خاصشان تا چه اندازه مهم است. داده‌های متنی، به‌خصوص، نیازمند بررسی دقیق‌اند. مجموعه‌داده‌های گوناگون و سرشار از متن را با دقت بررسی کنید و ببینید آیا می‌توانید مواردی را پیدا کنید که ممکن است باعث ایجاد سوگیری یا انحراف احساسات در مدل شوند. 

## [آزمون پس از درس](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## مرور و مطالعهٔ خودآموز

این [مسیر یادگیری NLP را دنبال کنید](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) تا با ابزارهایی آشنا شوید که هنگام ساخت مدل‌های مبتنی بر گفتار و متن می‌توانید امتحان کنید.

## تکلیف 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->