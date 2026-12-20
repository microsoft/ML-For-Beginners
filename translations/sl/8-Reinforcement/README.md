# Uvod v učenje z okrepitvijo

Učenje z okrepitvijo (RL) velja za eno od temeljnih paradigem strojnega učenja, poleg nadzorovanega in nenadzorovanega učenja. RL je namenjeno odločanju: sprejemanju pravih odločitev ali vsaj učenju iz njih.

Predstavljajte si simulirano okolje, na primer borzo. Kaj se zgodi, če uvedete določeno uredbo? Ima pozitiven ali negativen učinek? Če gre kaj narobe, morate to _negativno okrepitev_, vzemite kot lekcijo in spremenite smer. Če je izid pozitiven, morate graditi na tej _pozitivni okrepitvi_.

![Peter in volk](../../../translated_images/sl/peter.779730f9ba3a8a8d.webp)

> Peter in njegovi prijatelji morajo pobegniti pred lačnim volkom! Slika: [Jen Looper](https://twitter.com/jenlooper)

## Regionalna tema: Peter in volk (Rusija)

[Peter in volk](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) je glasbena pravljica ruskega skladatelja [Sergeja Prokofjeva](https://en.wikipedia.org/wiki/Sergei_Prokofiev). To je zgodba o mladem pionirju Petru, ki pogumno odide od doma na gozdno jaso, da bi lovil volka. V tem razdelku bomo učili algoritme strojnega učenja, ki bodo Petru pomagali:

- **Raziskati** okolico in sestaviti optimalen zemljevid za navigacijo
- **Naučiti se** uporabljati rolko in na njej loviti ravnotežje, da se bo lahko hitreje premikal.

[![Peter in volk](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Kliknite zgornjo sliko in prisluhnite Prokofjevemu Petru in volku

## Učenje z okrepitvijo

V prejšnjih razdelkih ste spoznali dva primera problemov strojnega učenja:

- **Nadzorovano učenje**, pri katerem imamo nabore podatkov, ki ponujajo vzorčne rešitve problema, ki ga želimo rešiti. [Klasifikacija](../4-Classification/README.md) in [regresija](../2-Regression/README.md) sta nalogi nadzorovanega učenja.
- **Nenadzorovano učenje**, pri katerem nimamo označenih učnih podatkov. Glavni primer nenadzorovanega učenja je [grozdenje](../5-Clustering/README.md).

V tem razdelku vam bomo predstavili novo vrsto učnega problema, ki ne zahteva označenih učnih podatkov. Obstaja več vrst takih problemov:

- **[Polnadzorovano učenje](https://wikipedia.org/wiki/Semi-supervised_learning)**, pri katerem imamo veliko neoznačenih podatkov, ki jih lahko uporabimo za predhodno učenje modela.
- **[Učenje z okrepitvijo](https://wikipedia.org/wiki/Reinforcement_learning)**, pri katerem se agent nauči, kako se obnašati, tako da izvaja poskuse v simuliranem okolju.

### Primer – računalniška igra

Predstavljajte si, da želite računalnik naučiti igrati igro, na primer šah ali [Super Mario](https://wikipedia.org/wiki/Super_Mario). Da bi računalnik lahko igral igro, mora predvideti, katero potezo naj izvede v posameznem stanju igre. Morda se zdi, da gre za problem klasifikacije, vendar ni tako, saj nimamo nabora podatkov s stanji in pripadajočimi dejanji. Čeprav imamo morda nekaj podatkov, kot so obstoječe šahovske partije ali posnetki igralcev pri igranju igre Super Mario, ti podatki verjetno ne zajemajo dovolj velikega števila možnih stanj.

Namesto da bi iskali obstoječe podatke o igri, **učenje z okrepitvijo** ((RL)) temelji na zamisli o *tem, da računalnik igra* večkrat in opazujemo rezultat. Za uporabo učenja z okrepitvijo torej potrebujemo dve stvari:

- **Okolje** in **simulator** ki nam omogočata večkratno igranje igre. Simulator določa vsa pravila igre ter možna stanja in dejanja.

- **Funkcijo nagrajevanja**, ki nam pove, kako uspešni smo bili pri posamezni potezi ali igri.

Glavna razlika med drugimi vrstami strojnega učenja in učenjem z okrepitvijo je v tem, da pri učenju z okrepitvijo običajno ne vemo, ali smo zmagali ali izgubili, dokler igre ne končamo. Zato ne moremo reči, ali je posamezna poteza dobra ali ne – nagrado prejmemo šele na koncu igre. Naš cilj je oblikovati algoritme, s katerimi bomo lahko učili model v negotovih razmerah. Spoznali bomo en algoritem učenja z okrepitvijo, imenovan **Q-learning**.

## Lekcije

1. [Uvod v učenje z okrepitvijo in algoritem Q-Learning](1-QLearning/README.md)
2. [Uporaba simulacijskega okolja Gymnasium](2-Gym/README.md)

## Zasluge

»Uvod v učenje z okrepitvijo« je z ♥️ napisal [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->