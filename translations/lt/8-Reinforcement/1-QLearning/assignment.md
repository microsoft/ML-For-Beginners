# Realistiškesnis pasaulis

Mūsų žaidime Peteris galėjo judėti beveik nepavargdamas ir nejausdamas alkio. Realistiškesniame pasaulyje kartkartėmis turime sustoti ir pailsėti, taip pat pasirūpinti maistu. Padarykime savo pasaulį realistiškesnį ir įgyvendinkime šias taisykles:

1. Judėdamas iš vienos vietos į kitą, Peteris netenka **energijos** ir sukaupia šiek tiek **nuovargio**.
2. Peteris gali atgauti energijos valgydamas obuolius.
3. Peteris gali atsikratyti nuovargio ilsėdamasis po medžiu arba ant žolės (t. y. eidamas į lentos langelį, kuriame yra medis arba žolė – žalią lauką)
4. Peteris turi surasti ir nužudyti vilką
5. Kad nužudytų vilką, Peterio energijos ir nuovargio lygiai turi būti pakankami, antraip jis pralaimės kovą.
## Instrukcijos

Sprendimą pradėkite nuo pradinės [notebook.ipynb](notebook.ipynb) užrašinės.

Pakeiskite pirmiau pateiktą atlygio funkciją pagal žaidimo taisykles, paleiskite mokymosi pastiprinant algoritmą, kad jis išmoktų geriausią žaidimo laimėjimo strategiją, ir palyginkite atsitiktinio ėjimo bei savo algoritmo rezultatus pagal laimėtų ir pralaimėtų žaidimų skaičių.

> **Pastaba**: Naujajame pasaulyje būsena yra sudėtingesnė ir apima ne tik žmogaus padėtį, bet ir nuovargio bei energijos lygius. Būseną galite vaizduoti kaip kortežą (Board,energy,fatigue), arba apibrėžti būsenos klasę (taip pat galite ją išvesti iš `Board`)arba net pakeisti pradinę `Board` klasę faile [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Sprendime palikite kodą, atsakingą už atsitiktinio ėjimo strategiją, ir pabaigoje palyginkite savo algoritmo rezultatus su atsitiktinio ėjimo rezultatais.

> **Pastaba**: Kad viskas veiktų, gali tekti pakoreguoti hiperparametrus, ypač epochų skaičių. Kadangi laimėti žaidimą (nugalint vilką) pavyksta retai, galite tikėtis gerokai ilgesnio mokymo laiko.
## Vertinimo kriterijai

| Kriterijai | Puikiai                                                                                                                                                                                             | Pakankamai                                                                                                                                                                                | Reikia tobulinti                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Pateikta užrašinė, kurioje apibrėžtos naujo pasaulio taisyklės, įgyvendintas Q-Learning algoritmas ir pateikta tekstinių paaiškinimų. Q-Learning algoritmas gerokai pagerina rezultatus, palyginti su atsitiktiniu ėjimu. | Pateikta užrašinė, įgyvendintas Q-Learning algoritmas, pagerinantis rezultatus, palyginti su atsitiktiniu ėjimu, tačiau pagerėjimas nėra didelis; arba užrašinė prastai dokumentuota, o kodas netvarkingai struktūruotas. | Bandyta iš naujo apibrėžti pasaulio taisykles, tačiau Q-Learning algoritmas neveikia arba atlygio funkcija apibrėžta ne iki galo. |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->