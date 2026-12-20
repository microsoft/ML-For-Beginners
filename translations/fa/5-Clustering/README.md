# مدل‌های خوشه‌بندی برای یادگیری ماشین

خوشه‌بندی یکی از وظایف یادگیری ماشین است که در آن تلاش می‌شود اشیای شبیه به هم پیدا شوند و در گروه‌هایی به نام خوشه دسته‌بندی شوند. تفاوت خوشه‌بندی با رویکردهای دیگر در یادگیری ماشین این است که همه‌چیز به‌طور خودکار انجام می‌شود؛ در واقع، می‌توان گفت نقطهٔ مقابل یادگیری نظارت‌شده است.

## موضوع منطقه‌ای: مدل‌های خوشه‌بندی برای سلیقهٔ موسیقایی مخاطبان نیجریه 🎧

مخاطبان نیجریه سلیقه‌های موسیقایی گوناگونی دارند. با استفاده از داده‌هایی که از Spotify گردآوری شده‌اند (با الهام از [این مقاله](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421))، نگاهی به برخی از موسیقی‌های محبوب در نیجریه می‌اندازیم. این مجموعه‌داده شامل اطلاعاتی دربارهٔ امتیاز «رقص‌پذیری»، «آکوستیک‌بودن»، بلندی صدا، «گفتارگونگی»، محبوبیت و انرژی آهنگ‌های مختلف است. کشف الگوها در این داده‌ها جالب خواهد بود!

![یک صفحه‌گردان](../../../translated_images/fa/turntable.f2b86b13c53302dc.webp)

> عکس از <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> در <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
در این مجموعه درس‌ها، با روش‌های تازه‌ای برای تحلیل داده‌ها با استفاده از تکنیک‌های خوشه‌بندی آشنا می‌شوید. خوشه‌بندی به‌ویژه زمانی کاربرد دارد که مجموعه‌دادهٔ شما برچسب نداشته باشد. اگر مجموعه‌داده برچسب داشته باشد، ممکن است تکنیک‌های طبقه‌بندی، مانند آنچه در درس‌های قبلی آموختید، مفیدتر باشند. اما وقتی می‌خواهید داده‌های بدون برچسب را گروه‌بندی کنید، خوشه‌بندی راهی عالی برای کشف الگوهاست.

> ابزارهای کم‌کدنویسیِ مفیدی وجود دارند که می‌توانند به شما در یادگیری کار با مدل‌های خوشه‌بندی کمک کنند. برای این کار، [Azure ML را امتحان کنید](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## درس‌ها

1. [مقدمه‌ای بر خوشه‌بندی](1-Visualize/README.md)
2. [خوشه‌بندی K-Means](2-K-Means/README.md)

## قدردانی‌ها

این درس‌ها با 🎶 نوشته شده‌اند به‌دست [Jen Looper](https://www.twitter.com/jenlooper) و با بازبینی‌های ارزشمندِ [Rishit Dagli](https://twitter.com/rishit_dagli) و [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

مجموعه‌دادهٔ [آهنگ‌های نیجریه](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) از Kaggle تهیه شده و از Spotify گردآوری شده است.

از نمونه‌های مفید K-Means که در تهیهٔ این درس کمک کردند، می‌توان به این مورد اشاره کرد: [کاوش در مجموعه‌دادهٔ iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering)، این [دفترچهٔ مقدماتی](https://www.kaggle.com/prashant111/k-means-clustering-with-python)، و نمونه‌ای فرضی از یک سازمان غیردولتی به‌دست کاربر Kaggle با نام ankandash که دیگر در دسترس نیست.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->