# Uvod v strojno učenje

## [Kviz pred predavanjem](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Strojno učenje za začetnike – uvod v strojno učenje za začetnike](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Kliknite zgornjo sliko za kratek videoposnetek, ki prikazuje obravnavo te lekcije.

Dobrodošli v tem tečaju klasičnega strojnega učenja za začetnike! Ne glede na to, ali ste popolnoma novi na tem področju ali izkušen strokovnjak za strojno učenje, ki želi osvežiti znanje, veseli nas, da ste se nam pridružili! Želimo ustvariti prijazno izhodišče za vaše učenje strojnega učenja in z veseljem bomo ocenili, odgovorili na vaše [povratne informacije](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Uvod v strojno učenje](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Kliknite zgornjo sliko za videoposnetek: John Guttag z MIT-a predstavi strojno učenje

---
## Začetek s strojnim učenjem

Preden začnete s tem učnim načrtom, morate pripraviti računalnik, da boste lahko zvezke izvajali lokalno.

- **Nastavite računalnik s temi videoposnetki**. Uporabite naslednje povezave za učenje [kako namestiti Python](https://youtu.be/CXZYvNRIAKM) v svoj sistem in [kako nastaviti urejevalnik besedila](https://youtu.be/EU8eayHWoZg) za razvoj.
- **Naučite se Pythona**. Priporočljivo je tudi osnovno poznavanje [Pythona](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), programskega jezika, ki je uporaben za podatkovne znanstvenike in ga uporabljamo v tem tečaju.
- **Naučite se Node.js in JavaScripta**. V tem tečaju pri izdelavi spletnih aplikacij nekajkrat uporabljamo tudi JavaScript, zato morate imeti nameščena [node](https://nodejs.org) in [npm](https://www.npmjs.com/) ter na voljo [Visual Studio Code](https://code.visualstudio.com/) za razvoj v Pythonu in JavaScriptu.
- **Ustvarite račun GitHub**. Ker ste nas našli tukaj na [GitHubu](https://github.com), morda že imate račun. Če ga še nimate, ga ustvarite in nato razvejite ta učni načrt, da ga boste lahko uporabljali sami. (Lahko nam tudi podarite zvezdico 😊)
- **Raziščite Scikit-learn**. Seznanite se s knjižnico [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), zbirko knjižnic za strojno učenje, na katero se sklicujemo v teh lekcijah.

---
## Kaj je strojno učenje?

Izraz »strojno učenje« je danes eden najbolj priljubljenih in pogosto uporabljenih izrazov. Če ste vsaj malo seznanjeni s tehnologijo, ne glede na področje svojega dela, ste zanj verjetno že slišali. Toda večini ljudi je delovanje strojnega učenja skrivnost. Za začetnika se lahko ta tema včasih zdi preobsežna. Zato je pomembno razumeti, kaj strojno učenje pravzaprav je, in se ga učiti postopoma, s praktičnimi primeri.

---
## Krivulja navdušenja

![krivulja navdušenja nad strojnim učenjem](../../../../translated_images/sl/hype.07183d711a17aafe.webp)

> Google Trends prikazuje nedavno »krivuljo navdušenja« nad izrazom »strojno učenje«

---
## Skrivnostno vesolje

Živimo v vesolju, polnem očarljivih skrivnosti. Veliki znanstveniki, kot so Stephen Hawking, Albert Einstein in številni drugi, so svoje življenje posvetili iskanju pomembnih spoznanj, ki razkrivajo skrivnosti sveta okoli nas. Učenje je del človeške narave: človeški otrok se med odraščanjem iz leta v leto uči novih stvari in odkriva zgradbo svojega sveta.

---
## Otrokovi možgani

Otrokovi možgani in čutila zaznavajo dejstva iz okolice ter postopoma spoznavajo skrite vzorce življenja, ki otroku pomagajo oblikovati logična pravila za prepoznavanje naučenih vzorcev. Učni proces človeških možganov nas dela za najbolj zapletena živa bitja na svetu. Z nenehnim učenjem, odkrivanjem skritih vzorcev in ustvarjanjem novosti na njihovi podlagi se vse življenje izboljšujemo. Ta sposobnost učenja in razvoja je povezana s konceptom, imenovanim [plastičnost možganov](https://www.simplypsychology.org/brain-plasticity.html). Na prvi pogled lahko potegnemo nekaj spodbudnih vzporednic med učnim procesom človeških možganov in koncepti strojnega učenja.

---
## Človeški možgani

Človeški [možgani](https://www.livescience.com/29365-human-brain.html) zaznavajo stvari iz resničnega sveta, obdelujejo zaznane informacije, sprejemajo razumne odločitve in na podlagi okoliščin izvajajo določena dejanja. Temu pravimo inteligentno vedenje. Ko inteligentni vedenjski proces posnemamo v stroju s programiranjem, temu pravimo umetna inteligenca (AI).

---
## Nekaj izrazov

Čeprav lahko pride do zamenjave izrazov, je strojno učenje (ML) pomembna podmnožica umetne inteligence. **ML se ukvarja z uporabo specializiranih algoritmov za odkrivanje pomembnih informacij in skritih vzorcev v zaznanih podatkih, ki podpirajo racionalno sprejemanje odločitev**.

---
## UI, ML, globoko učenje

![UI, ML, globoko učenje, podatkovna znanost](../../../../translated_images/sl/ai-ml-ds.537ea441b124ebf6.webp)

> Diagram prikazuje povezave med umetno inteligenco, strojnim učenjem, globokim učenjem in podatkovno znanostjo. Infografiko je pripravila [Jen Looper](https://twitter.com/jenlooper) po navdihu [te grafike](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Pojmi, ki jih bomo obravnavali

V tem učnem načrtu bomo obravnavali le temeljne koncepte strojnega učenja, ki jih mora poznati začetnik. Spoznali bomo tako imenovano »klasično strojno učenje«, pri čemer bomo uporabljali predvsem Scikit-learn, odlično knjižnico, ki jo številni študenti uporabljajo za učenje osnov. Za razumevanje širših konceptov umetne inteligence ali globokega učenja je nujno dobro poznavanje temeljnih načel strojnega učenja, zato vam jih želimo predstaviti tukaj.

---
## V tem tečaju se boste naučili:

- temeljnih konceptov strojnega učenja
- zgodovine strojnega učenja
- strojnega učenja in pravičnosti
- tehnik strojnega učenja za regresijo
- tehnik strojnega učenja za klasifikacijo
- tehnik strojnega učenja za gručenje
- tehnik strojnega učenja za obdelavo naravnega jezika
- tehnik strojnega učenja za napovedovanje časovnih vrst
- učenja z okrepitvijo
- uporabe strojnega učenja v resničnem svetu

---
## Česa ne bomo obravnavali

- globokega učenja
- nevronskih mrež
- umetne inteligence

Za boljšo učno izkušnjo se bomo izognili zapletenosti nevronskih mrež, »globokega učenja« – gradnje večplastnih modelov z uporabo nevronskih mrež – in umetne inteligence, ki jo bomo obravnavali v drugem učnem načrtu. V prihodnje bomo ponudili tudi učni načrt o podatkovni znanosti, ki se bo osredotočil na ta vidik širšega področja.

---
## Zakaj se učiti strojnega učenja?

Z vidika sistemov je strojno učenje opredeljeno kot ustvarjanje avtomatiziranih sistemov, ki se lahko iz podatkov učijo skritih vzorcev in tako pomagajo pri sprejemanju inteligentnih odločitev.

Ta zamisel se delno zgleduje po tem, kako se človeški možgani na podlagi podatkov, ki jih zaznavajo iz zunanjega sveta, učijo določenih stvari.

✅ Za trenutek razmislite, zakaj bi podjetje želelo uporabiti strategije strojnega učenja namesto ustvariti mehanizem s trdo kodiranimi pravili.

---
## Zakaj je kakovost podatkov pomembna

Kakovostni podatki izboljšajo delovanje modela. Slabi ali šumni podatki lahko privedejo do netočnih napovedi, tudi če uporabimo napredne algoritme strojnega učenja.

---
## Uporabe strojnega učenja

Strojno učenje se danes uporablja skoraj povsod in je tako vseprisotno kot podatki, ki krožijo v naših družbah ter jih ustvarjajo pametni telefoni, povezane naprave in drugi sistemi. Glede na izjemen potencial najsodobnejših algoritmov strojnega učenja raziskovalci raziskujejo njihovo zmožnost reševanja večdimenzionalnih in interdisciplinarnih problemov iz resničnega sveta, pri čemer dosegajo odlične rezultate.

---
## Primeri uporabe strojnega učenja

**Strojno učenje lahko uporabite na več načinov**:

- Za napovedovanje verjetnosti bolezni na podlagi bolnikove zdravstvene zgodovine ali izvidov.
- Za napovedovanje vremenskih pojavov na podlagi vremenskih podatkov.
- Za razumevanje čustvene naravnanosti besedila.
- Za odkrivanje lažnih novic in zaustavitev širjenja propagande.

Finance, ekonomija, znanosti o Zemlji, raziskovanje vesolja, biomedicinski inženiring, kognitivna znanost in celo humanistika so prilagodili strojno učenje za reševanje zahtevnih problemov svojih področij, ki zahtevajo veliko obdelave podatkov.

---
## Sklep

Strojno učenje avtomatizira odkrivanje vzorcev tako, da iz podatkov iz resničnega sveta ali ustvarjenih podatkov pridobiva pomembna spoznanja. Izkazalo se je za zelo dragoceno na področju poslovanja, zdravstva in financ ter na številnih drugih področjih.

V bližnji prihodnosti bo razumevanje osnov strojnega učenja nujno za ljudi z vseh področij, saj se njegova uporaba hitro širi.

---
# 🚀 Izziv

Na papir ali v spletni aplikaciji, kot je [Excalidraw](https://excalidraw.com/), skicirajte svoje razumevanje razlik med umetno inteligenco, strojnim učenjem, globokim učenjem in podatkovno znanostjo. Dodajte nekaj primerov problemov, ki jih je mogoče dobro rešiti s posameznimi tehnikami.

# [Kviz po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Ponovitev in samostojno učenje

Če želite izvedeti več o delu z algoritmi strojnega učenja v oblaku, sledite tej [učni poti](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Opravite [učno pot](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) o osnovah strojnega učenja.

---
# Naloga

[Začnite](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->