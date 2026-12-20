# മെഷീൻ ലേണിംഗിലേക്കുള്ള ആമുഖം

ഈ പാഠ്യപദ്ധതിയുടെ ഈ ഭാഗത്ത്, മെഷീൻ ലേണിംഗ് എന്താണ്, അതിന്റെ ചരിത്രം, യഥാർഥ ലോകസാഹചര്യങ്ങളിൽ അത് പ്രയോഗിക്കാൻ ഗവേഷകർ ഉപയോഗിക്കുന്ന സാങ്കേതികവിദ്യകൾ എന്നിവ ഉൾപ്പെടെ, മെഷീൻ ലേണിംഗിന്റെ അടിസ്ഥാന ആശയങ്ങൾ നിങ്ങൾക്ക് പരിചയപ്പെടുത്തും. ML-ന്റെ ഈ ആവേശകരമായ ലോകം നമുക്ക് ഒരുമിച്ച് പര്യവേക്ഷണം ചെയ്യാം!

![ഭൂഗോളം](../../../translated_images/ml/globe.59f26379ceb40428.webp)
> ഫോട്ടോ: <a href="https://unsplash.com/@bill_oxford?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Bill Oxford</a> ൽ <a href="https://unsplash.com/s/photos/globe?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
### പാഠങ്ങൾ

1. [മെഷീൻ ലേണിംഗിലേക്കുള്ള ആമുഖം](1-intro-to-ML/README.md)
1. [മെഷീൻ ലേണിംഗിന്റെയും AI-യുടെയും ചരിത്രം](2-history-of-ML/README.md)
1. [നീതിയും മെഷീൻ ലേണിംഗും](3-fairness/README.md)
1. [മെഷീൻ ലേണിംഗിന്റെ സാങ്കേതികവിദ്യകൾ](4-techniques-of-ML/README.md)
### കടപ്പാടുകൾ

"മെഷീൻ ലേണിംഗിലേക്കുള്ള ആമുഖം" ♥️ സഹിതം എഴുതിയത്, ഈ സംഘത്തിലെ അംഗങ്ങൾ ഉൾപ്പെടെ: [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan), [Ornella Altunyan](https://twitter.com/ornelladotcom) എന്നിവരും [Jen Looper](https://twitter.com/jenlooper)

"മെഷീൻ ലേണിംഗിന്റെ ചരിത്രം" ♥️ സഹിതം എഴുതിയത് [Jen Looper](https://twitter.com/jenlooper) എന്നിവരും [Amy Boyd](https://twitter.com/AmyKateNicho)

"നീതിയും മെഷീൻ ലേണിംഗും" ♥️ സഹിതം എഴുതിയത് [Tomomi Imura](https://twitter.com/girliemac) 

"മെഷീൻ ലേണിംഗിന്റെ സാങ്കേതികവിദ്യകൾ" ♥️ സഹിതം എഴുതിയത് [Jen Looper](https://twitter.com/jenlooper) എന്നിവരും [Chris Noring](https://twitter.com/softchris)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**അറിയിപ്പ്**:
ഈ രേഖ AI പരിഭാഷാ സേവനം [Co-op Translator](https://github.com/Azure/co-op-translator) ഉപയോഗിച്ച് പരിഭാഷപ്പെടുത്തിയതാണ്. ഞങ്ങൾ കൃത്യതയ്ക്കായി ശ്രമിക്കുന്നുവെങ്കിലും, ഓട്ടോമേറ്റഡ് പരിഭാഷകളിൽ പിഴവുകൾ അല്ലെങ്കിൽ തെറ്റായ വിവരങ്ങൾ ഉണ്ടാകാൻ സാധ്യതയുണ്ട്. അതിന്റെ സ്വാഭാവിക ഭാഷയിലുള്ള അസൽ രേഖയാണ് പ്രാമാണികമായ ഉറവിടമായി പരിഗണിക്കേണ്ടത്. നിർണായകമായ വിവരങ്ങൾക്ക്, പ്രൊഫഷണൽ മനുഷ്യ പരിഭാഷ ശുപാർശ ചെയ്യുന്നു. ഈ പരിഭാഷ ഉപയോഗിച്ച് ഉണ്ടാകുന്ന തെറ്റിദ്ധാരണകൾ അല്ലെങ്കിൽ തെറ്റായ വ്യാഖ്യാനങ്ങൾക്കായി ഞങ്ങൾ ഉത്തരവാദികളല്ല.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->