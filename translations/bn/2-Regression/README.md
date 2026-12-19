# মেশিন লার্নিংয়ের জন্য রিগ্রেশন মডেল
## আঞ্চলিক বিষয়: উত্তর আমেরিকায় কুমড়ার দামের রিগ্রেশন মডেল 🎃

উত্তর আমেরিকায় হ্যালোউইনে কুমড়ায় প্রায়ই ভয়ংকর মুখ খোদাই করা হয়। চলুন, এই আকর্ষণীয় সবজি সম্পর্কে আরও জানি!

![জ্যাক-ও’-ল্যান্টার্ন](../../../translated_images/bn/jack-o-lanterns.181c661a9212457d.webp)
> ছবি তুলেছেন <a href="https://unsplash.com/@teutschmann?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Beth Teutschmann</a> এ <a href="https://unsplash.com/s/photos/jack-o-lanterns?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
## আপনি যা শিখবেন

[![রিগ্রেশনের পরিচিতি](https://img.youtube.com/vi/5QnJtDad4iQ/0.jpg)](https://youtu.be/5QnJtDad4iQ "Regression Introduction video - Click to Watch!")
> 🎥 এই পাঠের সংক্ষিপ্ত পরিচিতিমূলক ভিডিও দেখতে ওপরের ছবিতে ক্লিক করুন

এই বিভাগের পাঠগুলোতে মেশিন লার্নিংয়ের প্রেক্ষাপটে বিভিন্ন ধরনের রিগ্রেশন নিয়ে আলোচনা করা হয়েছে। রিগ্রেশন মডেলগুলো নির্ণয়ে সাহায্য করতে পারে _সম্পর্ক_ চলকের মধ্যে। এই ধরনের মডেল দৈর্ঘ্য, তাপমাত্রা বা বয়সের মতো মানের পূর্বাভাস দিতে পারে, ফলে ডেটা পয়েন্ট বিশ্লেষণের সময় চলকগুলোর মধ্যকার সম্পর্কও উন্মোচিত হয়।

এই পাঠমালায় আপনি লিনিয়ার ও লজিস্টিক রিগ্রেশনের পার্থক্য এবং কখন একটির পরিবর্তে অন্যটি বেছে নেওয়া উচিত, তা জানতে পারবেন।

[![নতুনদের জন্য ML - মেশিন লার্নিংয়ের রিগ্রেশন মডেলের পরিচিতি](https://img.youtube.com/vi/XA3OaoW86R8/0.jpg)](https://youtu.be/XA3OaoW86R8 "ML for beginners - Introduction to Regression models for Machine Learning")

> 🎥 রিগ্রেশন মডেলের পরিচিতিমূলক সংক্ষিপ্ত ভিডিও দেখতে ওপরের ছবিতে ক্লিক করুন।

এই পাঠগুলোর সমষ্টিতে আপনি মেশিন লার্নিংয়ের কাজ শুরু করার জন্য প্রয়োজনীয় প্রস্তুতি নেবেন; এর মধ্যে থাকবে নোটবুক পরিচালনার জন্য Visual Studio Code কনফিগার করা, যা ডেটা বিজ্ঞানীদের ব্যবহৃত একটি প্রচলিত পরিবেশ। আপনি মেশিন লার্নিংয়ের একটি লাইব্রেরি Scikit-learn সম্পর্কে জানবেন এবং এই অধ্যায়ে রিগ্রেশন মডেলের ওপর জোর দিয়ে আপনার প্রথম মডেল তৈরি করবেন।

> রিগ্রেশন মডেল নিয়ে কাজ শেখায় সহায়তা করতে পারে এমন কিছু কার্যকর লো-কোড টুল রয়েছে। এই কাজের জন্য চেষ্টা করুন [Azure ML](https://docs.microsoft.com/learn/modules/create-regression-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

### পাঠসমূহ

1. [প্রয়োজনীয় সরঞ্জাম](1-Tools/README.md)
2. [ডেটা পরিচালনা](2-Data/README.md)
3. [লিনিয়ার ও বহুপদী রিগ্রেশন](3-Linear/README.md)
4. [লজিস্টিক রিগ্রেশন](4-Logistic/README.md)

---
### কৃতজ্ঞতা

"রিগ্রেশনসহ ML" ভালোবাসা দিয়ে লিখেছেন [Jen Looper](https://twitter.com/jenlooper)

♥️ কুইজে অবদানকারীদের মধ্যে রয়েছেন: [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan) এবং [Ornella Altunyan](https://twitter.com/ornelladotcom)

কুমড়ার ডেটাসেটটি প্রস্তাব করেছে [Kaggle-এর এই প্রকল্প](https://www.kaggle.com/usda/a-year-of-pumpkin-prices) এবং এর ডেটা নেওয়া হয়েছে [বিশেষায়িত ফসলের টার্মিনাল বাজারের মানক প্রতিবেদন](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) যুক্তরাষ্ট্রের কৃষি বিভাগ কর্তৃক বিতরণ করা। বণ্টনকে স্বাভাবিক করতে আমরা জাতভেদে রঙের ভিত্তিতে কয়েকটি পয়েন্ট যোগ করেছি। এই ডেটা সর্বসাধারণের জন্য উন্মুক্ত।

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->