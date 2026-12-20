# ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਲਈ ਕਲੱਸਟਰਿੰਗ ਮਾਡਲ

ਕਲੱਸਟਰਿੰਗ ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਦਾ ਇੱਕ ਕੰਮ ਹੈ, ਜਿਸ ਵਿੱਚ ਮਿਲਦੀਆਂ-ਜੁਲਦੀਆਂ ਵਸਤੂਆਂ ਲੱਭ ਕੇ ਉਹਨਾਂ ਨੂੰ ਕਲੱਸਟਰ ਕਹੇ ਜਾਣ ਵਾਲੇ ਸਮੂਹਾਂ ਵਿੱਚ ਵੰਡਿਆ ਜਾਂਦਾ ਹੈ। ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਦੇ ਹੋਰ ਤਰੀਕਿਆਂ ਤੋਂ ਕਲੱਸਟਰਿੰਗ ਇਸ ਗੱਲ ਵਿੱਚ ਵੱਖਰੀ ਹੈ ਕਿ ਇਸ ਵਿੱਚ ਸਭ ਕੁਝ ਆਪਣੇ ਆਪ ਹੁੰਦਾ ਹੈ। ਅਸਲ ਵਿੱਚ, ਇਹ ਕਹਿਣਾ ਠੀਕ ਹੋਵੇਗਾ ਕਿ ਇਹ ਸੁਪਰਵਾਈਜ਼ਡ ਲਰਨਿੰਗ ਦੇ ਉਲਟ ਹੈ।

## ਖੇਤਰੀ ਵਿਸ਼ਾ: ਨਾਈਜੀਰੀਆਈ ਦਰਸ਼ਕਾਂ ਦੇ ਸੰਗੀਤਕ ਰੁਝਾਨਾਂ ਲਈ ਕਲੱਸਟਰਿੰਗ ਮਾਡਲ 🎧

ਨਾਈਜੀਰੀਆ ਦੇ ਵਿਭਿੰਨ ਦਰਸ਼ਕਾਂ ਦੀਆਂ ਸੰਗੀਤਕ ਪਸੰਦਾਂ ਵੀ ਵਿਭਿੰਨ ਹਨ। Spotify ਤੋਂ ਸਕ੍ਰੇਪ ਕੀਤੇ ਡੇਟਾ ਦੀ ਵਰਤੋਂ ਕਰਦਿਆਂ (ਤੋਂ ਪ੍ਰੇਰਿਤ [ਇਸ ਲੇਖ](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), ਆਓ ਨਾਈਜੀਰੀਆ ਵਿੱਚ ਪ੍ਰਸਿੱਧ ਸੰਗੀਤ ਬਾਰੇ ਜਾਣੀਏ। ਇਸ ਡੇਟਾਸੈੱਟ ਵਿੱਚ ਵੱਖ-ਵੱਖ ਗੀਤਾਂ ਦੇ 'ਡਾਂਸੇਬਿਲਿਟੀ' ਸਕੋਰ, 'ਐਕੌਸਟਿਕਨੈੱਸ', ਲਾਊਡਨੈੱਸ, 'ਸਪੀਚਿਨੈੱਸ', ਪ੍ਰਸਿੱਧੀ ਅਤੇ ਊਰਜਾ ਬਾਰੇ ਡੇਟਾ ਸ਼ਾਮਲ ਹੈ। ਇਸ ਡੇਟਾ ਵਿੱਚ ਪੈਟਰਨ ਲੱਭਣਾ ਦਿਲਚਸਪ ਹੋਵੇਗਾ!

![ਇੱਕ ਰਿਕਾਰਡ ਪਲੇਅਰ](../../../translated_images/pa/turntable.f2b86b13c53302dc.webp)

> ਫੋਟੋ <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> 'ਤੇ <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
ਇਸ ਪਾਠ-ਲੜੀ ਵਿੱਚ, ਤੁਸੀਂ ਕਲੱਸਟਰਿੰਗ ਤਕਨੀਕਾਂ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਡੇਟਾ ਦਾ ਵਿਸ਼ਲੇਸ਼ਣ ਕਰਨ ਦੇ ਨਵੇਂ ਤਰੀਕੇ ਸਿੱਖੋਗੇ। ਜਦੋਂ ਤੁਹਾਡੇ ਡੇਟਾਸੈੱਟ ਵਿੱਚ ਲੇਬਲ ਨਹੀਂ ਹੁੰਦੇ, ਤਾਂ ਕਲੱਸਟਰਿੰਗ ਖਾਸ ਤੌਰ 'ਤੇ ਲਾਭਦਾਇਕ ਹੁੰਦੀ ਹੈ। ਜੇ ਇਸ ਵਿੱਚ ਲੇਬਲ ਹਨ, ਤਾਂ ਪਿਛਲੇ ਪਾਠਾਂ ਵਿੱਚ ਸਿੱਖੀਆਂ ਵਰਗੀਕਰਨ ਤਕਨੀਕਾਂ ਵਧੇਰੇ ਲਾਭਦਾਇਕ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਪਰ ਜਦੋਂ ਤੁਸੀਂ ਬਿਨਾਂ ਲੇਬਲ ਵਾਲੇ ਡੇਟਾ ਨੂੰ ਸਮੂਹਾਂ ਵਿੱਚ ਵੰਡਣਾ ਚਾਹੁੰਦੇ ਹੋ, ਤਾਂ ਪੈਟਰਨ ਲੱਭਣ ਲਈ ਕਲੱਸਟਰਿੰਗ ਇੱਕ ਵਧੀਆ ਤਰੀਕਾ ਹੈ।

> ਕੁਝ ਲਾਭਦਾਇਕ ਘੱਟ-ਕੋਡ ਵਾਲੇ ਟੂਲ ਹਨ ਜੋ ਕਲੱਸਟਰਿੰਗ ਮਾਡਲਾਂ ਨਾਲ ਕੰਮ ਕਰਨਾ ਸਿੱਖਣ ਵਿੱਚ ਤੁਹਾਡੀ ਮਦਦ ਕਰ ਸਕਦੇ ਹਨ। ਇਸ ਕੰਮ ਲਈ [Azure ML ਅਜ਼ਮਾਓ](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## ਪਾਠ

1. [ਕਲੱਸਟਰਿੰਗ ਨਾਲ ਜਾਣ-ਪਛਾਣ](1-Visualize/README.md)
2. [K-Means ਕਲੱਸਟਰਿੰਗ](2-K-Means/README.md)

## ਧੰਨਵਾਦ

ਇਹ ਪਾਠ 🎶 ਦੇ ਸਹਿਯੋਗ ਨਾਲ ਲਿਖੇ ਗਏ [Jen Looper](https://www.twitter.com/jenlooper) ਅਤੇ ਮਦਦਗਾਰ ਸਮੀਖਿਆਵਾਂ ਦਿੱਤੀਆਂ [Rishit Dagli](https://twitter.com/rishit_dagli) ਅਤੇ [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

ਇਹ [ਨਾਈਜੀਰੀਆਈ ਗੀਤਾਂ ਦਾ](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) ਡੇਟਾਸੈੱਟ Kaggle ਤੋਂ ਲਿਆ ਗਿਆ ਸੀ ਅਤੇ Spotify ਤੋਂ ਸਕ੍ਰੇਪ ਕੀਤਾ ਗਿਆ ਸੀ।

ਇਸ ਪਾਠ ਨੂੰ ਤਿਆਰ ਕਰਨ ਵਿੱਚ ਮਦਦ ਕਰਨ ਵਾਲੀਆਂ K-Means ਦੀਆਂ ਲਾਭਦਾਇਕ ਉਦਾਹਰਨਾਂ ਵਿੱਚ ਇਹ [ਆਈਰਿਸ ਡੇਟਾ ਦੀ ਪੜਚੋਲ](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering)ਇਹ [ਸ਼ੁਰੂਆਤੀ ਨੋਟਬੁੱਕ](https://www.kaggle.com/prashant111/k-means-clustering-with-python)ਅਤੇ Kaggle ਵਰਤੋਂਕਾਰ ankandash ਦੀ ਇੱਕ ਕਾਲਪਨਿਕ NGO ਉਦਾਹਰਨ ਸ਼ਾਮਲ ਹਨ, ਜੋ ਹੁਣ ਉਪਲਬਧ ਨਹੀਂ ਹੈ।

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->