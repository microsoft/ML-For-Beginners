# ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਦੀ ਜਾਣ-ਪਛਾਣ

ਪਾਠਕ੍ਰਮ ਦੇ ਇਸ ਭਾਗ ਵਿੱਚ, ਤੁਹਾਨੂੰ ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਦੇ ਬੁਨਿਆਦੀ ਸੰਕਲਪਾਂ ਨਾਲ ਜਾਣੂ ਕਰਵਾਇਆ ਜਾਵੇਗਾ—ਇਹ ਕੀ ਹੈ, ਇਸਦਾ ਇਤਿਹਾਸ ਕੀ ਹੈ, ਅਤੇ ਖੋਜਕਰਤਾ ਇਸਨੂੰ ਅਸਲ-ਦੁਨੀਆ ਦੇ ਹਾਲਾਤਾਂ ਵਿੱਚ ਲਾਗੂ ਕਰਨ ਲਈ ਕਿਹੜੀਆਂ ਤਕਨੀਕਾਂ ਵਰਤਦੇ ਹਨ। ਆਓ, ML ਦੀ ਇਸ ਦਿਲਚਸਪ ਦੁਨੀਆ ਦੀ ਇਕੱਠੇ ਪੜਚੋਲ ਕਰੀਏ!

![ਦੁਨੀਆ ਦਾ ਗੋਲਾ](../../../translated_images/pa/globe.59f26379ceb40428.webp)
> ਫੋਟੋ <a href="https://unsplash.com/@bill_oxford?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Bill Oxford</a> ਤੇ <a href="https://unsplash.com/s/photos/globe?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
### ਪਾਠ

1. [ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਦੀ ਜਾਣ-ਪਛਾਣ](1-intro-to-ML/README.md)
1. [ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਅਤੇ AI ਦਾ ਇਤਿਹਾਸ](2-history-of-ML/README.md)
1. [ਨਿਰਪੱਖਤਾ ਅਤੇ ਮਸ਼ੀਨ ਲਰਨਿੰਗ](3-fairness/README.md)
1. [ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਦੀਆਂ ਤਕਨੀਕਾਂ](4-techniques-of-ML/README.md)
### ਧੰਨਵਾਦ

“ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਦੀ ਜਾਣ-ਪਛਾਣ” ♥️ ਨਾਲ ਇੱਕ ਟੀਮ ਵੱਲੋਂ ਲਿਖਿਆ ਗਿਆ ਸੀ, ਜਿਸ ਵਿੱਚ ਸ਼ਾਮਲ ਹਨ [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan), [Ornella Altunyan](https://twitter.com/ornelladotcom) ਅਤੇ [Jen Looper](https://twitter.com/jenlooper)

“ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਦਾ ਇਤਿਹਾਸ” ♥️ ਨਾਲ ਲਿਖਿਆ ਗਿਆ ਸੀ [Jen Looper](https://twitter.com/jenlooper) ਅਤੇ [Amy Boyd](https://twitter.com/AmyKateNicho)

“ਨਿਰਪੱਖਤਾ ਅਤੇ ਮਸ਼ੀਨ ਲਰਨਿੰਗ” ♥️ ਨਾਲ ਲਿਖਿਆ ਗਿਆ ਸੀ [Tomomi Imura](https://twitter.com/girliemac) 

“ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਦੀਆਂ ਤਕਨੀਕਾਂ” ♥️ ਨਾਲ ਲਿਖੀਆਂ ਗਈਆਂ ਸਨ [Jen Looper](https://twitter.com/jenlooper) ਅਤੇ [Chris Noring](https://twitter.com/softchris)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->