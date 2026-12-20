# ಯಂತ್ರ ಕಲಿಕೆಗಾಗಿ ಕ್ಲಸ್ಟರಿಂಗ್ ಮಾದರಿಗಳು

ಕ್ಲಸ್ಟರಿಂಗ್ ಎನ್ನುವುದು ಯಂತ್ರ ಕಲಿಕೆಯ ಒಂದು ಕಾರ್ಯವಾಗಿದ್ದು, ಪರಸ್ಪರ ಹೋಲುವ ವಸ್ತುಗಳನ್ನು ಹುಡುಕಿ, ಅವುಗಳನ್ನು ಕ್ಲಸ್ಟರ್‌ಗಳು ಎಂದು ಕರೆಯುವ ಗುಂಪುಗಳಾಗಿ ವಿಂಗಡಿಸುತ್ತದೆ. ಯಂತ್ರ ಕಲಿಕೆಯ ಇತರ ವಿಧಾನಗಳಿಗಿಂತ ಕ್ಲಸ್ಟರಿಂಗ್ ಅನ್ನು ವಿಭಿನ್ನಗೊಳಿಸುವುದು, ಇಲ್ಲಿ ಎಲ್ಲವೂ ಸ್ವಯಂಚಾಲಿತವಾಗಿ ನಡೆಯುತ್ತದೆ; ವಾಸ್ತವವಾಗಿ, ಇದು ಮೇಲ್ವಿಚಾರಿತ ಕಲಿಕೆಯ ವಿರುದ್ಧವಾದದ್ದು ಎಂದು ಹೇಳುವುದು ನ್ಯಾಯಸಮ್ಮತ.

## ಪ್ರಾದೇಶಿಕ ವಿಷಯ: ನೈಜೀರಿಯಾದ ಪ್ರೇಕ್ಷಕರ ಸಂಗೀತದ ಅಭಿರುಚಿಗೆ ಕ್ಲಸ್ಟರಿಂಗ್ ಮಾದರಿಗಳು 🎧

ನೈಜೀರಿಯಾದ ವೈವಿಧ್ಯಮಯ ಪ್ರೇಕ್ಷಕರಿಗೆ ವೈವಿಧ್ಯಮಯ ಸಂಗೀತದ ಅಭಿರುಚಿಗಳಿವೆ. Spotify ನಿಂದ ಸ್ಕ್ರೇಪ್ ಮಾಡಿದ ಡೇಟಾವನ್ನು ಬಳಸಿ (ಪ್ರೇರಿತವಾದ [ಈ ಲೇಖನದಿಂದ](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), ನೈಜೀರಿಯಾದಲ್ಲಿ ಜನಪ್ರಿಯವಾಗಿರುವ ಕೆಲವು ಸಂಗೀತವನ್ನು ನೋಡೋಣ. ಈ ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ ವಿವಿಧ ಹಾಡುಗಳ 'ನೃತ್ಯಸಾಧ್ಯತೆ' ಸ್ಕೋರ್, 'ಅಕೌಸ್ಟಿಕ್‌ನೆಸ್', ಧ್ವನಿಯ ಜೋರಿನ ಮಟ್ಟ, 'ಮಾತಿನ ಪ್ರಮಾಣ', ಜನಪ್ರಿಯತೆ ಮತ್ತು ಶಕ್ತಿಯ ಕುರಿತಾದ ಡೇಟಾ ಇದೆ. ಈ ಡೇಟಾದಲ್ಲಿ ಮಾದರಿಗಳನ್ನು ಕಂಡುಹಿಡಿಯುವುದು ಆಸಕ್ತಿಕರವಾಗಿರುತ್ತದೆ!

![ರೆಕಾರ್ಡ್ ಪ್ಲೇಯರ್](../../../translated_images/kn/turntable.f2b86b13c53302dc.webp)

> ಛಾಯಾಚಿತ್ರ <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> ಅವರಿಂದ <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash‌ನಲ್ಲಿ</a>
  
ಈ ಪಾಠಗಳ ಸರಣಿಯಲ್ಲಿ, ಕ್ಲಸ್ಟರಿಂಗ್ ತಂತ್ರಗಳನ್ನು ಬಳಸಿಕೊಂಡು ಡೇಟಾವನ್ನು ವಿಶ್ಲೇಷಿಸುವ ಹೊಸ ವಿಧಾನಗಳನ್ನು ನೀವು ಕಂಡುಕೊಳ್ಳುವಿರಿ. ನಿಮ್ಮ ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ ಲೇಬಲ್‌ಗಳಿಲ್ಲದಿದ್ದಾಗ ಕ್ಲಸ್ಟರಿಂಗ್ ವಿಶೇಷವಾಗಿ ಉಪಯುಕ್ತವಾಗಿದೆ. ಲೇಬಲ್‌ಗಳಿದ್ದರೆ, ಹಿಂದಿನ ಪಾಠಗಳಲ್ಲಿ ನೀವು ಕಲಿತ ವರ್ಗೀಕರಣ ತಂತ್ರಗಳು ಹೆಚ್ಚು ಉಪಯುಕ್ತವಾಗಬಹುದು. ಆದರೆ ಲೇಬಲ್ ಇಲ್ಲದ ಡೇಟಾವನ್ನು ಗುಂಪುಗಳಾಗಿ ವಿಂಗಡಿಸಲು ಬಯಸುವ ಸಂದರ್ಭಗಳಲ್ಲಿ, ಮಾದರಿಗಳನ್ನು ಕಂಡುಹಿಡಿಯಲು ಕ್ಲಸ್ಟರಿಂಗ್ ಉತ್ತಮ ಮಾರ್ಗವಾಗಿದೆ.

> ಕ್ಲಸ್ಟರಿಂಗ್ ಮಾದರಿಗಳೊಂದಿಗೆ ಕೆಲಸ ಮಾಡುವುದನ್ನು ಕಲಿಯಲು ಸಹಾಯ ಮಾಡುವ ಕಡಿಮೆ-ಕೋಡ್‌ನ ಉಪಯುಕ್ತ ಸಾಧನಗಳಿವೆ. ಪ್ರಯತ್ನಿಸಿ [ಈ ಕಾರ್ಯಕ್ಕಾಗಿ Azure ML](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## ಪಾಠಗಳು

1. [ಕ್ಲಸ್ಟರಿಂಗ್ ಪರಿಚಯ](1-Visualize/README.md)
2. [K-Means ಕ್ಲಸ್ಟರಿಂಗ್](2-K-Means/README.md)

## ಕೃತಜ್ಞತೆಗಳು

ಈ ಪಾಠಗಳನ್ನು 🎶 ಸಹಿತ ರಚಿಸಿದವರು [Jen Looper](https://www.twitter.com/jenlooper) ಸಹಾಯಕ ಪರಿಶೀಲನೆ ನೀಡಿದವರು [Rishit Dagli](https://twitter.com/rishit_dagli) ಮತ್ತು [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

ಈ [ನೈಜೀರಿಯಾದ ಹಾಡುಗಳ](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) ಡೇಟಾಸೆಟ್ ಅನ್ನು Spotify ನಿಂದ ಸ್ಕ್ರೇಪ್ ಮಾಡಿ Kaggle ನಿಂದ ಪಡೆಯಲಾಗಿದೆ.

ಈ ಪಾಠವನ್ನು ರಚಿಸಲು ಸಹಾಯವಾದ ಉಪಯುಕ್ತ K-Means ಉದಾಹರಣೆಗಳಲ್ಲಿ ಇವು ಸೇರಿವೆ: [ಐರಿಸ್ ಪರಿಶೀಲನೆ](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), ಈ [ಪರಿಚಯಾತ್ಮಕ ನೋಟ್‌ಬುಕ್](https://www.kaggle.com/prashant111/k-means-clustering-with-python), ಮತ್ತು Kaggle ಬಳಕೆದಾರ ankandash ಅವರ ಈಗ ಲಭ್ಯವಿಲ್ಲದ ಒಂದು ಕಾಲ್ಪನಿಕ NGO ಉದಾಹರಣೆ.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->