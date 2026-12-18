# ಪೋಸ್ಟ್‌ಸ್ಕ್ರಿಪ್ಟ್: ಶಾಸ್ತ್ರೀಯ ಯಂತ್ರ ಕಲಿಕೆಯ ನೈಜ-ಜಗತ್ತಿನ ಅನ್ವಯಗಳು

ಈ ಪಠ್ಯಕ್ರಮದ ಈ ವಿಭಾಗದಲ್ಲಿ, ಶಾಸ್ತ್ರೀಯ ML‌ನ ಕೆಲವು ನೈಜ-ಜಗತ್ತಿನ ಅನ್ವಯಗಳ ಪರಿಚಯವನ್ನು ನಿಮಗೆ ಮಾಡಿಕೊಡಲಾಗುತ್ತದೆ. ನರಜಾಲಗಳು, ಆಳವಾದ ಕಲಿಕೆ ಮತ್ತು AI ಅನ್ನು ಸಾಧ್ಯವಾದಷ್ಟು ತಪ್ಪಿಸಿ, ಈ ತಂತ್ರಗಳನ್ನು ಬಳಸಿರುವ ಅನ್ವಯಗಳ ಕುರಿತು ಶ್ವೇತಪತ್ರಗಳು ಮತ್ತು ಲೇಖನಗಳನ್ನು ಹುಡುಕಲು ನಾವು ಇಂಟರ್ನೆಟ್ ಅನ್ನು ಜಾಲಾಡಿದ್ದೇವೆ. ವ್ಯವಹಾರ ವ್ಯವಸ್ಥೆಗಳು, ಪರಿಸರ ಅನ್ವಯಗಳು, ಹಣಕಾಸು, ಕಲೆ ಮತ್ತು ಸಂಸ್ಕೃತಿ ಹಾಗೂ ಇತರ ಕ್ಷೇತ್ರಗಳಲ್ಲಿ ML ಅನ್ನು ಹೇಗೆ ಬಳಸಲಾಗುತ್ತದೆ ಎಂಬುದನ್ನು ತಿಳಿಯಿರಿ.

![ಚದುರಂಗ](../../../translated_images/kn/chess.e704a268781bdad8.webp)

> ಛಾಯಾಚಿತ್ರ ತೆಗೆದವರು <a href="https://unsplash.com/@childeye?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Alexis Fauvet</a> ನಲ್ಲಿ <a href="https://unsplash.com/s/photos/artificial-intelligence?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
## ಪಾಠ

1. [ML‌ನ ನೈಜ-ಜಗತ್ತಿನ ಅನ್ವಯಗಳು](1-Applications/README.md)
2. [ಜವಾಬ್ದಾರಿಯುತ AI ಡ್ಯಾಶ್‌ಬೋರ್ಡ್ ಘಟಕಗಳನ್ನು ಬಳಸಿಕೊಂಡು ಯಂತ್ರ ಕಲಿಕೆಯಲ್ಲಿ ಮಾದರಿ ದೋಷನಿವಾರಣೆ](2-Debugging-ML-Models/README.md)

## ಕೃತಜ್ಞತೆಗಳು

"ನೈಜ-ಜಗತ್ತಿನ ಅನ್ವಯಗಳು" ಲೇಖನವನ್ನು ಒಳಗೊಂಡ ತಂಡದವರು ಬರೆದಿದ್ದಾರೆ: [Jen Looper](https://twitter.com/jenlooper) ಮತ್ತು [Ornella Altunyan](https://twitter.com/ornelladotcom).

"ಜವಾಬ್ದಾರಿಯುತ AI ಡ್ಯಾಶ್‌ಬೋರ್ಡ್ ಘಟಕಗಳನ್ನು ಬಳಸಿಕೊಂಡು ಯಂತ್ರ ಕಲಿಕೆಯಲ್ಲಿ ಮಾದರಿ ದೋಷನಿವಾರಣೆ" ಲೇಖನವನ್ನು ಬರೆದವರು [Ruth Yakubu](https://twitter.com/ruthieyakubu)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->