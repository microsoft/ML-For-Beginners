# أنشئ تطبيق ويب لاستخدام نموذج تعلّم الآلة الخاص بك

في هذا القسم من المنهج، ستتعرّف على موضوع تطبيقي في تعلّم الآلة: كيفية حفظ نموذج Scikit-learn كملف يمكن استخدامه لإجراء التنبؤات ضمن تطبيق ويب. بعد حفظ النموذج، ستتعلّم كيفية استخدامه في تطبيق ويب مبني باستخدام Flask. ستبدأ بإنشاء نموذج باستخدام بعض البيانات المتعلقة بمشاهدات الأجسام الطائرة المجهولة! بعد ذلك، ستنشئ تطبيق ويب يتيح لك إدخال عدد من الثواني وقيمتي خط العرض وخط الطول للتنبؤ بالدولة التي أبلغت عن مشاهدة جسم طائر مجهول.

![موقف سيارات للأجسام الطائرة المجهولة](../../../translated_images/ar/ufo.9e787f5161da9d4d.webp)

الصورة من <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> على <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## الدروس

1. [أنشئ تطبيق ويب](1-Web-App/README.md)

## شكر وتقدير

كُتب «أنشئ تطبيق ويب» بكل حب ❤️ بواسطة [Jen Looper](https://twitter.com/jenlooper).

❤️ كتب Rohan Raj الاختبارات القصيرة.

تتضمن مجموعة البيانات مشاهدات للأجسام الطائرة المجهولة أُبلغ عنها إلى المركز الوطني للإبلاغ عن الأجسام الطائرة المجهولة (NUFORC). نُشرت في الأصل على [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (نسخة مؤرشفة)، ويتضمنها هذا المستودع باسم [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

استُلهمت بنية تطبيق الويب جزئيًا من عمل [Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->