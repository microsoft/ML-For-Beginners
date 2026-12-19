# আপনার ML মডেল ব্যবহার করার জন্য একটি ওয়েব অ্যাপ তৈরি করুন

এই পাঠ্যক্রমের এই অংশে, আপনাকে একটি প্রয়োগমূলক ML বিষয়ের সঙ্গে পরিচয় করিয়ে দেওয়া হবে: কীভাবে আপনার Scikit-learn মডেলকে একটি ফাইল হিসেবে সংরক্ষণ করবেন, যা ওয়েব অ্যাপ্লিকেশনের মধ্যে পূর্বাভাস দিতে ব্যবহার করা যায়। মডেলটি সংরক্ষণ করার পর, Flask-এ তৈরি ওয়েব অ্যাপে এটি কীভাবে ব্যবহার করতে হয় তা শিখবেন। প্রথমে UFO দেখার ঘটনা সম্পর্কিত কিছু ডেটা ব্যবহার করে একটি মডেল তৈরি করবেন! এরপর, আপনি এমন একটি ওয়েব অ্যাপ তৈরি করবেন, যেখানে কয়েক সেকেন্ডের সংখ্যা, অক্ষাংশ এবং দ্রাঘিমাংশের মান ইনপুট দিয়ে অনুমান করা যাবে, কোন দেশের মানুষ UFO দেখার খবর দিয়েছে।

![UFO পার্কিং](../../../translated_images/bn/ufo.9e787f5161da9d4d.webp)

ছবি তুলেছেন <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> এ <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## পাঠসমূহ

1. [একটি ওয়েব অ্যাপ তৈরি করুন](1-Web-App/README.md)

## কৃতজ্ঞতা

“একটি ওয়েব অ্যাপ তৈরি করুন” ♥️ দিয়ে লিখেছেন [Jen Looper](https://twitter.com/jenlooper).

♥️ কুইজগুলো লিখেছেন Rohan Raj।

ডেটাসেটে National UFO Reporting Center-এ রিপোর্ট করা UFO দেখার ঘটনাগুলো রয়েছে (NUFORC)। এটি মূলত প্রকাশিত হয়েছিল [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (সংরক্ষিত কপি)এবং এই রিপোজিটরিতে এটি রয়েছে [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

ওয়েব অ্যাপের কাঠামো আংশিকভাবে প্রস্তাব করা হয়েছে [Abhinav Sagar-এর কাজের ভিত্তিতে](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->