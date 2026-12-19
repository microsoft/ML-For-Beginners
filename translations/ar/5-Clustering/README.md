# نماذج التجميع للتعلّم الآلي

التجميع مهمة في التعلّم الآلي تهدف إلى العثور على عناصر متشابهة وتجميعها في مجموعات تُسمّى عناقيد. وما يميّز التجميع عن الأساليب الأخرى في التعلّم الآلي هو أن الأمور تتم تلقائيًا؛ بل يمكن القول إنه نقيض التعلّم الخاضع للإشراف.

## موضوع إقليمي: نماذج التجميع لأذواق الجمهور النيجيري الموسيقية 🎧

يتميّز الجمهور النيجيري بتنوّع أذواقه الموسيقية. وباستخدام بيانات جُمعت من Spotify (استلهامًا من [هذا المقال](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421))، لنلقِ نظرة على بعض الموسيقى الرائجة في نيجيريا. تتضمن مجموعة البيانات معلومات عن درجات «قابلية الرقص» و«الطابع الصوتي» ومستوى الصوت و«كثافة الكلام» والشعبية والطاقة لأغانٍ مختلفة. سيكون من الممتع اكتشاف الأنماط في هذه البيانات!

![قرص دوّار](../../../translated_images/ar/turntable.f2b86b13c53302dc.webp)

> الصورة من تصوير <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> على <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
في هذه السلسلة من الدروس، ستكتشف طرقًا جديدة لتحليل البيانات باستخدام تقنيات التجميع. يكون التجميع مفيدًا على نحو خاص عندما تفتقر مجموعة بياناتك إلى التسميات. وإذا كانت تحتوي على تسميات، فقد تكون تقنيات التصنيف، مثل تلك التي تعلمتها في الدروس السابقة، أكثر فائدة. لكن عندما تريد تجميع بيانات غير مصنّفة، يكون التجميع وسيلة رائعة لاكتشاف الأنماط.

> تتوفر أدوات مفيدة تتطلب كتابة قدر قليل من التعليمات البرمجية، ويمكنها مساعدتك على تعلّم العمل مع نماذج التجميع. جرّب [Azure ML لهذه المهمة](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## الدروس

1. [مقدمة إلى التجميع](1-Visualize/README.md)
2. [التجميع باستخدام K-Means](2-K-Means/README.md)

## الشكر والتقدير

أُعدّت هذه الدروس بمصاحبة 🎶 على يد [Jen Looper](https://www.twitter.com/jenlooper) وبمراجعات قيّمة من [Rishit Dagli](https://twitter.com/rishit_dagli) و [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

مجموعة بيانات [الأغاني النيجيرية](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) مستمدة من Kaggle، وهي مبنية على بيانات جُمعت من Spotify.

من أمثلة K-Means المفيدة التي أسهمت في إعداد هذا الدرس هذا [استكشاف بيانات iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering)، وهذا [دفتر الملاحظات التمهيدي](https://www.kaggle.com/prashant111/k-means-clustering-with-python)، ومثال افتراضي لمنظمة غير حكومية قدّمه مستخدم Kaggle ankandash، ولم يعد متاحًا.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->