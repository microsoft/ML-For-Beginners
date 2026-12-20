# ਪੁਨਰਲੇਖ: ਕਲਾਸੀਕੀ ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਦੇ ਅਸਲ ਦੁਨੀਆ ਵਿੱਚ ਉਪਯੋਗ

ਇਸ ਪਾਠਕ੍ਰਮ ਦੇ ਇਸ ਭਾਗ ਵਿੱਚ, ਤੁਹਾਨੂੰ ਕਲਾਸੀਕੀ ML ਦੇ ਕੁਝ ਅਸਲ-ਦੁਨੀਆ ਵਾਲੇ ਉਪਯੋਗਾਂ ਨਾਲ ਜਾਣੂ ਕਰਵਾਇਆ ਜਾਵੇਗਾ। ਅਸੀਂ ਇੰਟਰਨੈੱਟ ਖੰਗਾਲ ਕੇ ਇਨ੍ਹਾਂ ਰਣਨੀਤੀਆਂ ਦੀ ਵਰਤੋਂ ਕਰਨ ਵਾਲੇ ਉਪਯੋਗਾਂ ਬਾਰੇ ਵ੍ਹਾਈਟ ਪੇਪਰ ਅਤੇ ਲੇਖ ਲੱਭੇ ਹਨ, ਅਤੇ ਨਿਊਰਲ ਨੈੱਟਵਰਕ, ਡੀਪ ਲਰਨਿੰਗ ਅਤੇ AI ਤੋਂ ਜਿੰਨਾ ਹੋ ਸਕੇ ਬਚਿਆ ਹੈ। ਜਾਣੋ ਕਿ ML ਦੀ ਵਰਤੋਂ ਵਪਾਰਕ ਪ੍ਰਣਾਲੀਆਂ, ਵਾਤਾਵਰਣਕ ਉਪਯੋਗਾਂ, ਵਿੱਤ, ਕਲਾ ਅਤੇ ਸੱਭਿਆਚਾਰ ਆਦਿ ਵਿੱਚ ਕਿਵੇਂ ਕੀਤੀ ਜਾਂਦੀ ਹੈ।

![ਸ਼ਤਰੰਜ](../../../translated_images/pa/chess.e704a268781bdad8.webp)

> ਫ਼ੋਟੋ <a href="https://unsplash.com/@childeye?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Alexis Fauvet</a> ਵੱਲੋਂ <a href="https://unsplash.com/s/photos/artificial-intelligence?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash 'ਤੇ</a>
  
## ਪਾਠ

1. [ML ਲਈ ਅਸਲ-ਦੁਨੀਆ ਦੇ ਉਪਯੋਗ](1-Applications/README.md)
2. [Responsible AI ਡੈਸ਼ਬੋਰਡ ਦੇ ਭਾਗਾਂ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਵਿੱਚ ਮਾਡਲ ਡੀਬੱਗਿੰਗ](2-Debugging-ML-Models/README.md)

## ਸਿਹਰਾ

“ਅਸਲ-ਦੁਨੀਆ ਦੇ ਉਪਯੋਗ” ਨੂੰ ਲਿਖਣ ਵਾਲੀ ਟੀਮ ਵਿੱਚ ਇਹ ਸ਼ਾਮਲ ਸਨ: [Jen Looper](https://twitter.com/jenlooper) ਅਤੇ [Ornella Altunyan](https://twitter.com/ornelladotcom).

“Responsible AI ਡੈਸ਼ਬੋਰਡ ਦੇ ਭਾਗਾਂ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਵਿੱਚ ਮਾਡਲ ਡੀਬੱਗਿੰਗ” ਨੂੰ ਲਿਖਿਆ ਸੀ [Ruth Yakubu](https://twitter.com/ruthieyakubu)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->