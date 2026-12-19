# ساخت یک برنامهٔ وب برای استفاده از مدل یادگیری ماشینتان

در این بخش از برنامهٔ آموزشی، با موضوعی کاربردی در یادگیری ماشین آشنا می‌شوید: اینکه چگونه مدل Scikit-learn خود را به‌صورت فایلی ذخیره کنید که بتوان از آن برای پیش‌بینی در یک برنامهٔ وب استفاده کرد. پس از ذخیرهٔ مدل، یاد می‌گیرید چگونه از آن در یک برنامهٔ وب ساخته‌شده با Flask استفاده کنید. ابتدا با استفاده از داده‌هایی دربارهٔ مشاهدهٔ UFOها، مدلی ایجاد می‌کنید! سپس برنامه‌ای وب می‌سازید که به شما امکان می‌دهد با وارد کردن تعداد ثانیه‌ها و مقادیر عرض و طول جغرافیایی، پیش‌بینی کنید کدام کشور گزارش مشاهدهٔ UFO را ثبت کرده است.

![پارکینگ UFO](../../../translated_images/fa/ufo.9e787f5161da9d4d.webp)

عکس از <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> در <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## درس‌ها

1. [ساخت یک برنامهٔ وب](1-Web-App/README.md)

## قدردانی‌ها

«ساخت یک برنامهٔ وب» با عشق ❤️ توسط [Jen Looper](https://twitter.com/jenlooper).

❤️ آزمون‌ها را Rohan Raj نوشته است.

مجموعه‌داده شامل گزارش‌های مشاهدهٔ UFO است که به مرکز ملی گزارش مشاهدهٔ UFO ارسال شده‌اند (NUFORC). این مجموعه‌داده نخستین بار در [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (نسخهٔ بایگانی‌شده)منتشر شد و این مخزن آن را با نام [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

معماری برنامهٔ وب تا حدی با پیشنهاد [کار Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->