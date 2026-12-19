# ਆਪਣੇ ML ਮਾਡਲ ਦੀ ਵਰਤੋਂ ਕਰਨ ਲਈ ਇੱਕ ਵੈੱਬ ਐਪ ਬਣਾਓ

ਪਾਠਕ੍ਰਮ ਦੇ ਇਸ ਭਾਗ ਵਿੱਚ, ਤੁਹਾਨੂੰ ਲਾਗੂ ML ਦੇ ਇੱਕ ਵਿਸ਼ੇ ਨਾਲ ਜਾਣੂ ਕਰਵਾਇਆ ਜਾਵੇਗਾ: ਆਪਣੇ Scikit-learn ਮਾਡਲ ਨੂੰ ਇੱਕ ਅਜਿਹੀ ਫ਼ਾਈਲ ਵਜੋਂ ਕਿਵੇਂ ਸੁਰੱਖਿਅਤ ਕਰਨਾ ਹੈ ਜਿਸਦੀ ਵਰਤੋਂ ਵੈੱਬ ਐਪਲੀਕੇਸ਼ਨ ਵਿੱਚ ਅਨੁਮਾਨ ਲਗਾਉਣ ਲਈ ਕੀਤੀ ਜਾ ਸਕੇ। ਮਾਡਲ ਸੁਰੱਖਿਅਤ ਕਰਨ ਤੋਂ ਬਾਅਦ, ਤੁਸੀਂ ਸਿੱਖੋਗੇ ਕਿ Flask ਵਿੱਚ ਬਣੀ ਵੈੱਬ ਐਪ ਵਿੱਚ ਇਸਦੀ ਵਰਤੋਂ ਕਿਵੇਂ ਕਰਨੀ ਹੈ। ਤੁਸੀਂ ਪਹਿਲਾਂ UFO ਦੇਖੇ ਜਾਣ ਬਾਰੇ ਡਾਟੇ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਇੱਕ ਮਾਡਲ ਬਣਾਓਗੇ! ਫਿਰ, ਤੁਸੀਂ ਇੱਕ ਵੈੱਬ ਐਪ ਬਣਾਓਗੇ ਜਿਸ ਵਿੱਚ ਸਕਿੰਟਾਂ ਦੀ ਗਿਣਤੀ, ਅਕਸ਼ਾਂਸ਼ ਅਤੇ ਦੇਸ਼ਾਂਤਰ ਦਾ ਮੁੱਲ ਦਰਜ ਕਰਕੇ ਅਨੁਮਾਨ ਲਗਾਇਆ ਜਾ ਸਕੇਗਾ ਕਿ ਕਿਸ ਦੇਸ਼ ਨੇ UFO ਦੇਖੇ ਜਾਣ ਦੀ ਰਿਪੋਰਟ ਕੀਤੀ ਸੀ।

![UFO ਪਾਰਕਿੰਗ](../../../translated_images/pa/ufo.9e787f5161da9d4d.webp)

ਫ਼ੋਟੋ ਖਿੱਚੀ <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> ਵੱਲੋਂ <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## ਪਾਠ

1. [ਇੱਕ ਵੈੱਬ ਐਪ ਬਣਾਓ](1-Web-App/README.md)

## ਸਿਹਰਾ

“ਇੱਕ ਵੈੱਬ ਐਪ ਬਣਾਓ” ♥️ ਨਾਲ ਲਿਖਿਆ ਗਿਆ [Jen Looper](https://twitter.com/jenlooper).

♥️ ਕਵਿਜ਼ Rohan Raj ਨੇ ਲਿਖੇ।

ਇਸ ਡਾਟਾਸੈੱਟ ਵਿੱਚ National UFO Reporting Center ਨੂੰ ਰਿਪੋਰਟ ਕੀਤੇ ਗਏ UFO ਦੇਖੇ ਜਾਣ ਦੇ ਮਾਮਲੇ ਸ਼ਾਮਲ ਹਨ (NUFORC). ਇਹ ਪਹਿਲਾਂ ਪ੍ਰਕਾਸ਼ਿਤ ਕੀਤਾ ਗਿਆ ਸੀ [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (ਪੁਰਾਲੇਖਬੱਧ ਕਾਪੀ)ਅਤੇ ਇਸ ਰਿਪੋਜ਼ਟਰੀ ਵਿੱਚ ਇਹ ਇਸ ਨਾਂ ਨਾਲ ਸ਼ਾਮਲ ਹੈ [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

ਵੈੱਬ ਐਪ ਦੀ ਆਰਕੀਟੈਕਚਰ ਲਈ ਅੰਸ਼ਕ ਤੌਰ 'ਤੇ ਸੁਝਾਅ ਲਿਆ ਗਿਆ [Abhinav Sagar ਦੇ ਕੰਮ ਤੋਂ](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->