# ನಿಮ್ಮ ML ಮಾದರಿಯನ್ನು ಬಳಸಲು ವೆಬ್ ಆಪ್ ನಿರ್ಮಿಸಿ

ಈ ಪಠ್ಯಕ್ರಮದ ವಿಭಾಗದಲ್ಲಿ, ಅನ್ವಯಿಕ ML ವಿಷಯವೊಂದನ್ನು ನಿಮಗೆ ಪರಿಚಯಿಸಲಾಗುತ್ತದೆ: ನಿಮ್ಮ Scikit-learn ಮಾದರಿಯನ್ನು ವೆಬ್ ಅಪ್ಲಿಕೇಶನ್‌ನಲ್ಲಿ ಭವಿಷ್ಯವಾಣಿಗಳನ್ನು ಮಾಡಲು ಬಳಸಬಹುದಾದ ಫೈಲ್ ಆಗಿ ಹೇಗೆ ಉಳಿಸುವುದು ಎಂಬುದು. ಮಾದರಿಯನ್ನು ಉಳಿಸಿದ ನಂತರ, Flask ನಲ್ಲಿ ನಿರ್ಮಿಸಿದ ವೆಬ್ ಆಪ್‌ನಲ್ಲಿ ಅದನ್ನು ಹೇಗೆ ಬಳಸುವುದು ಎಂದು ನೀವು ಕಲಿಯುವಿರಿ. UFO ವೀಕ್ಷಣೆಗಳ ಕುರಿತಾದ ಕೆಲವು ಡೇಟಾವನ್ನು ಬಳಸಿ ಮೊದಲು ನೀವು ಒಂದು ಮಾದರಿಯನ್ನು ರಚಿಸುವಿರಿ! ನಂತರ, ಸೆಕೆಂಡುಗಳ ಸಂಖ್ಯೆ, ಅಕ್ಷಾಂಶ ಮತ್ತು ರೇಖಾಂಶದ ಮೌಲ್ಯಗಳನ್ನು ನಮೂದಿಸಿ, UFO ಕಂಡಿದ್ದಾಗಿ ಯಾವ ದೇಶ ವರದಿ ಮಾಡಿದೆ ಎಂದು ಊಹಿಸಲು ಸಹಾಯ ಮಾಡುವ ವೆಬ್ ಆಪ್ ಅನ್ನು ನೀವು ನಿರ್ಮಿಸುವಿರಿ.

![UFO ಪಾರ್ಕಿಂಗ್](../../../translated_images/kn/ufo.9e787f5161da9d4d.webp)

ಛಾಯಾಚಿತ್ರ ತೆಗೆದವರು <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> ಮೂಲ <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## ಪಾಠಗಳು

1. [ವೆಬ್ ಆಪ್ ನಿರ್ಮಿಸಿ](1-Web-App/README.md)

## ಕೃತಜ್ಞತೆಗಳು

"ವೆಬ್ ಆಪ್ ನಿರ್ಮಿಸಿ" ಅನ್ನು ♥️ ಸಹಿತ ಬರೆದವರು [Jen Looper](https://twitter.com/jenlooper).

♥️ ರಸಪ್ರಶ್ನೆಗಳನ್ನು Rohan Raj ಬರೆದಿದ್ದಾರೆ.

ಈ ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ National UFO Reporting Center ಗೆ ವರದಿಯಾದ UFO ವೀಕ್ಷಣೆಗಳು ಇವೆ (NUFORC). ಇದನ್ನು ಮೂಲತಃ ಇಲ್ಲಿ ಪ್ರಕಟಿಸಲಾಗಿತ್ತು [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (ಆರ್ಕೈವ್ ಮಾಡಿದ ಪ್ರತಿ), ಮತ್ತು ಈ ರೆಪೊಸಿಟರಿಯಲ್ಲಿ ಇದನ್ನು ಈ ಹೆಸರಿನಲ್ಲಿ ಸೇರಿಸಲಾಗಿದೆ [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

ವೆಬ್ ಆಪ್‌ನ ವಾಸ್ತುಶಿಲ್ಪಕ್ಕೆ ಭಾಗಶಃ ಸಲಹೆ ನೀಡಿದ್ದು [Abhinav Sagar ಅವರ ಕೆಲಸ](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->