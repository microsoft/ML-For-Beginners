# അനുബന്ധം: ക്ലാസിക്കൽ മെഷീൻ ലേണിങ്ങിന്റെ യഥാർത്ഥ ലോക പ്രയോഗങ്ങൾ

പാഠ്യപദ്ധതിയുടെ ഈ ഭാഗത്ത്, ക്ലാസിക്കൽ ML-ന്റെ യഥാർത്ഥ ലോകത്തിലെ ചില പ്രയോഗങ്ങൾ നിങ്ങൾക്ക് പരിചയപ്പെടുത്തും. ന്യൂറൽ നെറ്റ്‌വർക്കുകൾ, ഡീപ് ലേണിങ്, AI എന്നിവ പരമാവധി ഒഴിവാക്കി, ഈ തന്ത്രങ്ങൾ ഉപയോഗിച്ച പ്രയോഗങ്ങളെക്കുറിച്ചുള്ള വൈറ്റ് പേപ്പറുകളും ലേഖനങ്ങളും കണ്ടെത്താൻ ഞങ്ങൾ ഇന്റർനെറ്റിൽ തിരഞ്ഞു. ബിസിനസ് സിസ്റ്റങ്ങൾ, പാരിസ്ഥിതിക പ്രയോഗങ്ങൾ, ധനകാര്യം, കലയും സംസ്കാരവും എന്നിവയിലും മറ്റും ML എങ്ങനെ ഉപയോഗിക്കുന്നു എന്ന് മനസ്സിലാക്കുക.

![ചെസ്സ്](../../../translated_images/ml/chess.e704a268781bdad8.webp)

> ഫോട്ടോ എടുത്തത് <a href="https://unsplash.com/@childeye?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Alexis Fauvet</a> ൽ <a href="https://unsplash.com/s/photos/artificial-intelligence?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
## പാഠം

1. [ML-ന്റെ യഥാർത്ഥ ലോക പ്രയോഗങ്ങൾ](1-Applications/README.md)
2. [Responsible AI ഡാഷ്‌ബോർഡ് ഘടകങ്ങൾ ഉപയോഗിച്ച് മെഷീൻ ലേണിങ്ങിലെ മോഡൽ ഡീബഗ്ഗിങ്](2-Debugging-ML-Models/README.md)

## കടപ്പാട്

"യഥാർത്ഥ ലോക പ്രയോഗങ്ങൾ" എഴുതിയത് ഉൾപ്പെടെയുള്ള ഒരു സംഘമാണ്: [Jen Looper](https://twitter.com/jenlooper) കൂടാതെ [Ornella Altunyan](https://twitter.com/ornelladotcom).

"Responsible AI ഡാഷ്‌ബോർഡ് ഘടകങ്ങൾ ഉപയോഗിച്ച് മെഷീൻ ലേണിങ്ങിലെ മോഡൽ ഡീബഗ്ഗിങ്" എഴുതിയത് [Ruth Yakubu](https://twitter.com/ruthieyakubu)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**അറിയിപ്പ്**:
ഈ രേഖ AI പരിഭാഷാ സേവനം [Co-op Translator](https://github.com/Azure/co-op-translator) ഉപയോഗിച്ച് പരിഭാഷപ്പെടുത്തിയതാണ്. ഞങ്ങൾ കൃത്യതയ്ക്കായി ശ്രമിക്കുന്നുവെങ്കിലും, ഓട്ടോമേറ്റഡ് പരിഭാഷകളിൽ പിഴവുകൾ അല്ലെങ്കിൽ തെറ്റായ വിവരങ്ങൾ ഉണ്ടാകാൻ സാധ്യതയുണ്ട്. അതിന്റെ സ്വാഭാവിക ഭാഷയിലുള്ള അസൽ രേഖയാണ് പ്രാമാണികമായ ഉറവിടമായി പരിഗണിക്കേണ്ടത്. നിർണായകമായ വിവരങ്ങൾക്ക്, പ്രൊഫഷണൽ മനുഷ്യ പരിഭാഷ ശുപാർശ ചെയ്യുന്നു. ഈ പരിഭാഷ ഉപയോഗിച്ച് ഉണ്ടാകുന്ന തെറ്റിദ്ധാരണകൾ അല്ലെങ്കിൽ തെറ്റായ വ്യാഖ്യാനങ്ങൾക്കായി ഞങ്ങൾ ഉത്തരവാദികളല്ല.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->