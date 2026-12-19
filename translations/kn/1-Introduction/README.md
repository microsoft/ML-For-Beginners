# ಯಂತ್ರ ಕಲಿಕೆಗೆ ಪರಿಚಯ

ಈ ಪಠ್ಯಕ್ರಮದ ಈ ವಿಭಾಗದಲ್ಲಿ, ಯಂತ್ರ ಕಲಿಕೆಯ ಮೂಲಭೂತ ಪರಿಕಲ್ಪನೆಗಳನ್ನು ನಿಮಗೆ ಪರಿಚಯಿಸಲಾಗುತ್ತದೆ. ಇದರಲ್ಲಿ ಯಂತ್ರ ಕಲಿಕೆ ಎಂದರೇನು, ಅದರ ಇತಿಹಾಸವೇನು ಮತ್ತು ನೈಜ ಜಗತ್ತಿನ ಸಂದರ್ಭಗಳಲ್ಲಿ ಅದನ್ನು ಅನ್ವಯಿಸಲು ಸಂಶೋಧಕರು ಬಳಸುವ ತಂತ್ರಗಳು ಯಾವುವು ಎಂಬುದೂ ಸೇರಿವೆ. ಬನ್ನಿ, ML‌ನ ಈ ರೋಮಾಂಚಕ ಲೋಕವನ್ನು ಒಟ್ಟಿಗೆ ಅನ್ವೇಷಿಸೋಣ!

![ಭೂಗೋಳ](../../../translated_images/kn/globe.59f26379ceb40428.webp)
> ಚಿತ್ರ: <a href="https://unsplash.com/@bill_oxford?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Bill Oxford</a> ಪ್ರಕಟಣಾ ತಾಣ: <a href="https://unsplash.com/s/photos/globe?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
### ಪಾಠಗಳು

1. [ಯಂತ್ರ ಕಲಿಕೆಗೆ ಪರಿಚಯ](1-intro-to-ML/README.md)
1. [ಯಂತ್ರ ಕಲಿಕೆ ಮತ್ತು ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆಯ ಇತಿಹಾಸ](2-history-of-ML/README.md)
1. [ನ್ಯಾಯಸಮ್ಮತತೆ ಮತ್ತು ಯಂತ್ರ ಕಲಿಕೆ](3-fairness/README.md)
1. [ಯಂತ್ರ ಕಲಿಕೆಯ ತಂತ್ರಗಳು](4-techniques-of-ML/README.md)
### ಕೃತಜ್ಞತೆಗಳು

"ಯಂತ್ರ ಕಲಿಕೆಗೆ ಪರಿಚಯ"ವನ್ನು ♥️ ಪ್ರೀತಿಯಿಂದ ರಚಿಸಿದ ತಂಡದಲ್ಲಿ ಇವರೂ ಸೇರಿದ್ದಾರೆ: [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan), [Ornella Altunyan](https://twitter.com/ornelladotcom) ಮತ್ತು [Jen Looper](https://twitter.com/jenlooper)

"ಯಂತ್ರ ಕಲಿಕೆಯ ಇತಿಹಾಸ"ವನ್ನು ♥️ ಪ್ರೀತಿಯಿಂದ ರಚಿಸಿದವರು [Jen Looper](https://twitter.com/jenlooper) ಮತ್ತು [Amy Boyd](https://twitter.com/AmyKateNicho)

"ನ್ಯಾಯಸಮ್ಮತತೆ ಮತ್ತು ಯಂತ್ರ ಕಲಿಕೆ"ಯನ್ನು ♥️ ಪ್ರೀತಿಯಿಂದ ರಚಿಸಿದವರು [Tomomi Imura](https://twitter.com/girliemac) 

"ಯಂತ್ರ ಕಲಿಕೆಯ ತಂತ್ರಗಳು"ಯನ್ನು ♥️ ಪ್ರೀತಿಯಿಂದ ರಚಿಸಿದವರು [Jen Looper](https://twitter.com/jenlooper) ಮತ್ತು [Chris Noring](https://twitter.com/softchris)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->