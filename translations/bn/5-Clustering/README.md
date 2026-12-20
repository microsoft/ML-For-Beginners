# মেশিন লার্নিংয়ের জন্য ক্লাস্টারিং মডেল

ক্লাস্টারিং হলো মেশিন লার্নিংয়ের এমন একটি কাজ, যেখানে পরস্পরের সঙ্গে সাদৃশ্যপূর্ণ বস্তু খুঁজে বের করে সেগুলোকে ক্লাস্টার নামে পরিচিত দলে ভাগ করা হয়। মেশিন লার্নিংয়ের অন্যান্য পদ্ধতির সঙ্গে ক্লাস্টারিংয়ের পার্থক্য হলো, এতে সবকিছু স্বয়ংক্রিয়ভাবে ঘটে। আসলে একে তত্ত্বাবধানে শেখার ঠিক বিপরীত বলা যায়।

## আঞ্চলিক বিষয়: নাইজেরীয় শ্রোতাদের সংগীতরুচি নিয়ে ক্লাস্টারিং মডেল 🎧

নাইজেরিয়ার বৈচিত্র্যময় শ্রোতাদের সংগীতরুচিও বৈচিত্র্যময়। Spotify থেকে স্ক্র্যাপ করা ডেটা ব্যবহার করে (যার অনুপ্রেরণা [এই নিবন্ধ](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), চলুন নাইজেরিয়ায় জনপ্রিয় কিছু সংগীতের দিকে নজর দিই। এই ডেটাসেটে বিভিন্ন গানের ‘নাচযোগ্যতা’ স্কোর, ‘অ্যাকুস্টিকনেস’, লাউডনেস, ‘স্পিচিনেস’, জনপ্রিয়তা এবং এনার্জি সম্পর্কিত তথ্য রয়েছে। এই ডেটায় কী কী ধরন খুঁজে পাওয়া যায়, তা জানা বেশ আকর্ষণীয় হবে!

![একটি রেকর্ড প্লেয়ার](../../../translated_images/bn/turntable.f2b86b13c53302dc.webp)

> ছবি তুলেছেন <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> এ <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
এই পাঠমালায় ক্লাস্টারিং কৌশল ব্যবহার করে ডেটা বিশ্লেষণের নতুন উপায় আবিষ্কার করবেন। আপনার ডেটাসেটে লেবেল না থাকলে ক্লাস্টারিং বিশেষভাবে কাজে লাগে। লেবেল থাকলে, আগের পাঠগুলোতে শেখা শ্রেণিবিন্যাসের মতো কৌশল আরও কার্যকর হতে পারে। তবে লেবেলবিহীন ডেটাকে দলে ভাগ করতে চাইলে, বিভিন্ন ধরন খুঁজে বের করার জন্য ক্লাস্টারিং একটি দারুণ উপায়।

> ক্লাস্টারিং মডেল নিয়ে কাজ করা শিখতে সাহায্য করতে পারে—এমন কিছু কার্যকর লো-কোড টুল রয়েছে। এই কাজের জন্য ব্যবহার করে দেখুন [Azure ML](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## পাঠসমূহ

1. [ক্লাস্টারিংয়ের পরিচিতি](1-Visualize/README.md)
2. [K-Means ক্লাস্টারিং](2-K-Means/README.md)

## স্বীকৃতি

এই পাঠগুলো 🎶সহ লিখেছেন [Jen Looper](https://www.twitter.com/jenlooper) সহায়ক পর্যালোচনা করেছেন [Rishit Dagli](https://twitter.com/rishit_dagli) এবং [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

এই [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) ডেটাসেটটি Kaggle থেকে নেওয়া হয়েছে; এটি Spotify থেকে স্ক্র্যাপ করা হয়েছিল।

এই পাঠটি তৈরি করতে সহায়তা করেছে এমন K-Means-এর দরকারি উদাহরণগুলোর মধ্যে রয়েছে এই [iris অনুসন্ধান](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering)এটি [প্রারম্ভিক নোটবুক](https://www.kaggle.com/prashant111/k-means-clustering-with-python)এবং Kaggle ব্যবহারকারী ankandash-এর একটি কাল্পনিক NGO-সংক্রান্ত উদাহরণ, যা এখন আর উপলভ্য নেই।

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->