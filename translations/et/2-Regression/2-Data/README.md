# Regressioonimudeli loomine Scikit-learniga: andmete ettevalmistamine ja visualiseerimine

![Andmete visualiseerimise infograafik](../../../../translated_images/et/data-visualization.54e56dded7c1a804.webp)

Infograafiku autor [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [See õppetund on saadaval R-is!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Sissejuhatus

Nüüd, kui vajalikud tööriistad on seadistatud, et alustada masinõppemudelite loomist Scikit-learniga, võid hakata oma andmetele küsimusi esitama. Andmetega töötades ja masinõppe lahendusi rakendades on väga oluline osata esitada õigeid küsimusi, et oma andmestiku võimalused täielikult ära kasutada.

Selles õppetunnis õpid:

- Kuidas andmeid mudeli loomiseks ette valmistada.
- Kuidas kasutada andmete visualiseerimiseks Matplotlibi.
- Kuidas kasutada väljendusrikkamaks andmete visualiseerimiseks Seabornit.

## Oma andmetele õige küsimuse esitamine

Vajalik vastus määrab, milliseid masinõppe algoritme kasutad. Saadava vastuse kvaliteet sõltub suuresti sinu andmete olemusest.

Heitke pilk [andmestikule](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) , mis on selle õppetunni jaoks ette valmistatud. Selle .csv-faili saad avada VS Code'is. Kiire pilguheit näitab kohe, et andmetes on tühje lahtreid ning segamini nii stringe kui ka arvandmeid. Samuti on seal kummaline veerg nimega 'Package', mille väärtused on segu sõnadest 'sacks', 'bins' ja muudest väärtustest. Tegelikult on andmed üsna segased.

[![Masinõpe algajatele – andmestiku analüüsimine ja puhastamine](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Klõpsa ülaloleval pildil, et vaadata lühikest videot selle õppetunni andmete ettevalmistamisest.

Tegelikult ei juhtu kuigi sageli, et saadakse andmestik, mis on kohe täielikult valmis masinõppemudeli loomiseks. Selles õppetunnis õpid, kuidas standardsete Pythoni teekide abil töötlemata andmestikku ette valmistada. Samuti õpid andmete visualiseerimiseks mitmesuguseid võtteid.

## Juhtumiuuring: „kõrvitsaturg“

Sellest kaustast leiad juurkaustast .csv-faili `data` nimega [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) , mis sisaldab 1757 rida andmeid kõrvitsaturu kohta, rühmitatuna linnade kaupa. Need on töötlemata andmed, mis on saadud väljaandest [Specialty Crops Terminal Markets Standard Reports](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) , mida annab välja Ameerika Ühendriikide põllumajandusministeerium.

### Andmete ettevalmistamine

Need andmed on avalikus omandis. USDA veebisaidilt saab need alla laadida paljude eraldi failidena, iga linn eraldi. Et vältida liigset hulka eraldi faile, ühendasime kõigi linnade andmed üheks tabeliks, seega oleme andmed juba mõnevõrra _ette valmistanud_ . Järgmisena vaatame andmeid lähemalt.

### Kõrvitsaandmed – esimesed järeldused

Mida sa nende andmete juures märkad? Juba nägid, et seal on segu stringidest, arvudest, tühjadest lahtritest ja kummalistest väärtustest, mille tähendus tuleb välja selgitada.

Millise küsimuse saaksid nende andmete põhjal regressioonitehnikat kasutades esitada? Näiteks: „Ennusta kindlal kuul müügil oleva kõrvitsa hind.“ Andmeid uuesti vaadates näed, et ülesande jaoks vajaliku andmestruktuuri loomiseks tuleb teha mõned muudatused.
## Harjutus – kõrvitsaandmete analüüsimine

Kasutame [Pandast](https://pandas.pydata.org/), (see nimi tähistab `Python Data Analysis`) , mis on väga kasulik tööriist kõrvitsaandmete töötlemiseks, analüüsimiseks ja ettevalmistamiseks.

### Esmalt kontrolli, kas kuupäevi on puudu

Kõigepealt tuleb kontrollida, kas kuupäevi on puudu:

1. Teisenda kuupäevad kuu vormingusse (need on USA kuupäevad, seega on vorming `MM/DD/YYYY`).
2. Eralda kuu uude veergu.

Ava _notebook.ipynb_ fail Visual Studio Code'is ja impordi tabel uude Pandase andmeraami.

1. Kasuta `head()` funktsiooni, et kuvada viis esimest rida.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Millist funktsiooni kasutaksid viie viimase rea kuvamiseks?

1. Kontrolli, kas praeguses andmeraamis on puuduvaid andmeid:

    ```python
    pumpkins.isnull().sum()
    ```

    Andmeid on puudu, aga võib-olla pole see käsil oleva ülesande jaoks oluline.

1. Et andmeraamiga oleks lihtsam töötada, vali ainult vajalikud veerud, kasutades `loc` funktsiooni, mis valib algsest andmeraamist rühma ridu (esimese parameetrina) ja veerge (teise parameetrina). Avaldis `:` tähendab allolevas näites „kõik read“.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Teiseks määra kõrvitsa keskmine hind

Mõtle, kuidas määrata kõrvitsa keskmine hind konkreetsel kuul. Millised veerud selle ülesande jaoks valiksid? Vihje: vajad kolme veergu.

Lahendus: arvuta veergude `Low Price` ja `High Price` keskmine, et täita uus Price-veerg, ning teisenda Date-veerg nii, et seal kuvataks ainult kuu. Õnneks ei ole ülaltoodud kontrolli järgi kuupäevade ega hindade kohta puuduvaid andmeid.

1. Keskmise arvutamiseks lisa järgmine kood:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Soovi korral kuva kontrollimiseks mis tahes andmeid funktsiooni `print(month)`.

2. Nüüd kopeeri teisendatud andmed uude Pandase andmeraami:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Andmeraami kuvamisel näed puhast ja korrastatud andmestikku, mille põhjal saad luua uue regressioonimudeli.

### Aga oota! Siin on midagi kummalist

Kui vaatad `Package` veergu, näed, et kõrvitsaid müüakse väga erinevates kogustes. Mõned on müügil mõõdus „1 1/9 buššelit“, mõned mõõdus „1/2 buššelit“, mõned üksikute kõrvitsatena, mõned naela kaupa ja mõned eri suurusega suurtes kastides.

> Kõrvitsaid tundub olevat väga keeruline järjepidevalt kaaluda

Algandmeid uurides on huvitav, et kõigel, mille `Unit of Sale` väärtus on „EACH“ või „PER BIN“, on samuti `Package` tüübiks tolli, kast või „each“. Kõrvitsaid tundub olevat väga keeruline järjepidevalt kaaluda, seega filtreerime andmed, valides ainult need kõrvitsad, mille `Package` veerus sisaldub string „bushel“.

1. Lisa faili algusesse, kohe esialgse .csv impordi järele, filter:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Kui nüüd andmeid kuvad, näed, et alles jääb umbes 415 rida andmeid, mis sisaldavad buššeli kaupa müüdavaid kõrvitsaid.

### Aga oota! Veel tuleb üks asi ära teha

Kas märkasid, et buššeli kogus on ridade kaupa erinev? Hinnad tuleb normaliseerida nii, et need näitaksid hinda buššeli kohta. Selleks tee mõned arvutused ja vii hinnad ühtsele alusele.

1. Lisa need read pärast plokki, kus luuakse new_pumpkins andmeraam:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Vastavalt allikale [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), sõltub buššeli kaal toodangust, sest buššel on mahuühik. „Näiteks peaks buššel tomateid kaaluma 56 naela... Lehtköögiviljad võtavad rohkem ruumi ja kaaluvad vähem, seega kaalub buššel spinatit vaid 20 naela.“ See kõik on üsna keeruline! Ärgem vaevakem end buššelite naelteks teisendamisega, vaid arvutagem hinnad buššeli kohta. Kogu see kõrvitsabuššelite uurimine näitab aga, kui oluline on mõista oma andmete olemust!

Nüüd saad analüüsida ühikuhindu buššeli mõõdu alusel. Kui andmed veel kord kuvad, näed, kuidas need on ühtlustatud.

✅ Kas märkasid, et poole buššeli kaupa müüdavad kõrvitsad on väga kallid? Kas oskad arvata, miks? Vihje: väikesed kõrvitsad on palju kallimad kui suured, tõenäoliselt seetõttu, et neid mahub buššelisse palju rohkem, kuna üks suur õõnes pirukakõrvits võtab palju ruumi.

## Visualiseerimisstrateegiad

Andmeteadlase töö üks osa on näidata, millised on tema kasutatavad andmed ja kui kvaliteetsed need on. Selleks loob ta sageli huvitavaid visualiseeringuid ehk jooniseid, graafikuid ja diagramme, mis toovad esile andmete eri tahke. Nii saab visuaalselt näidata seoseid ja lünki, mida muidu oleks raske märgata.

[![Masinõpe algajatele – andmete visualiseerimine Matplotlibiga](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Klõpsa ülaloleval pildil, et vaadata lühikest videot selle õppetunni andmete visualiseerimisest.

Visualiseeringud võivad aidata valida ka andmete jaoks sobivaima masinõppetehnika. Näiteks joont järgida näiv hajuvusdiagramm viitab sellele, et andmed sobivad hästi lineaarse regressiooni jaoks.

Üks andmete visualiseerimise teek, mis töötab Jupyteri märkmikes hästi, on [Matplotlib](https://matplotlib.org/) (, mida nägid ka eelmises õppetunnis).

> Andmete visualiseerimise kohta saad rohkem teada [nendest õpetustest](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Harjutus – katseta Matplotlibiga

Proovi luua mõned lihtsad graafikud, et kuvada äsja loodud andmeraami. Mida näitaks lihtne joondiagramm?

1. Impordi faili alguses, kohe Pandase impordi järel, Matplotlib:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Käivita kogu märkmik uuesti, et andmeid värskendada.
1. Lisa märkmiku lõppu lahter, et kuvada andmed kastdiagrammina:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Hajuvusdiagramm, mis näitab hinna ja kuu seost](../../../../translated_images/et/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Muuda see kasulikuks

Et diagrammidel kuvataks kasulikku teavet, tuleb andmeid tavaliselt mingil moel rühmitada. Proovime luua graafiku, mille y-teljel kuvatakse kuud ja mille andmed näitavad andmete jaotust.

1. Lisa lahter rühmitatud tulpdiagrammi loomiseks:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Tulpdiagramm, mis näitab hinna ja kuu seost](../../../../translated_images/et/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Harjutus – katseta Seaborniga

Matplotlib on võimas, kuid viimistletud graafiku loomiseks võib vaja minna palju koodi. [Seaborn](https://seaborn.pydata.org/) on teek, mis on ehitatud _Matplotlibi peale_ ja mõeldud statistiliste andmete visualiseerimiseks. See töötab otse Pandase andmeraamidega, rakendab stiilseid vaikeseadeid ning võimaldab luua informatiivseid graafikuid palju vähema koodiga. Kuna Seaborn tagastab Matplotlibi objektid, saad tulemuse viimistlemiseks endiselt kasutada kõike, mida Matplotlibi kohta juba tead.

> Kui Seaborn pole veel installitud, installi see käsuga `pip install seaborn`.

1. Impordi Seaborn märkmiku alguses, teiste importide järel. Tavaks on see importida nime all `sns`:

    ```python
    import seaborn as sns
    ```

### Hajuvusdiagrammid seoste näitamiseks

Suur osa andmete uurimisest enne mudeli loomist on nende otsimine _seosed_ muutujate vahel. Üks parimaid tööriistu selleks on [hajuvusdiagramm](https://en.wikipedia.org/wiki/Scatter_plot) : kui punktid näivad järgivat joont, võivad need kaks muutujat olla korrelatsioonis, mis on hea märk sellest, et lineaarne regressioonimudel võib toimida.

1. Loo varasem hinna ja kuu hajuvusdiagramm uuesti, kasutades seekord Seaborni [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relatsioonigraafiku)funktsiooni, mis töötab otse sinu andmeraami veergudega:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Seaborni hajuvusdiagramm, mis näitab hinna ja kuu seost](../../../../translated_images/et/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Joondiagrammi saad vahetada, kasutades `kind="line"`. Seaborn kuvab isegi varjutatud ala, mis näitab joone usaldusvahemikku:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Seaborni joondiagramm, mis näitab hinna ja kuu seost](../../../../translated_images/et/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Tulpdiagrammid jaotuste kuvamiseks

Varem rühmitasid andmed käsitsi, et luua Matplotlibiga tulpdiagramm. Seaborni [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategooriagraafik) saab grupeerimise ja koondamise sinu eest ära teha. Vaikimisi `kind="bar"` kuvab see iga kategooria keskmist koos musta joonega, mis näitab usaldusvahemikku.

1. Loo tulpdiagramm kuu keskmise hinna kohta:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Seaborni tulpdiagramm, mis näitab hindade jaotust kuude kaupa](../../../../translated_images/et/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Soojuskaardid korrelatsioonide kuvamiseks

Hajuvusdiagrammid võrdlevad korraga kaht muutujat. Kui sul on mitu arvulist veergu, siis [soojuskaart](https://en.wikipedia.org/wiki/Heat_map) võimaldab vaadata _iga_ veerupaari vahelise seose tugevust korraga. See on levinud viis märgata, millised tunnused on kõige tugevamalt korreleeritud, enne kui valid, mida mudelisse sisestada (ja sama tüüpi diagrammi kasutatakse hiljem klassifitseerimisel segadusmaatriksite kuvamiseks).

1. Koosta Pandase abil korrelatsioonimaatriks ja kuva see Seaborni [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Valik `annot=True` kuvab korrelatsiooniväärtused igas lahtris:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Seaborni soojuskaart, mis näitab arvuliste veergude vahelisi korrelatsioone](../../../../translated_images/et/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib või Seaborn?

Mõlemat teeki tasub tunda:

- **Matplotlib** annab sulle diagrammi iga elemendi üle täpse kontrolli ja on aluseks peaaegu kõigile teistele Pythoni visualiseerimisteekidele.
- **Seaborn** pakub statistiliste diagrammide jaoks kõrgema taseme funktsioone ja ahvatlevaid vaikeseadeid, töötab otse andmeraamidega ning sobib sageli paremini kiireks uurivaks andmeanalüüsiks.

Levinud töövoog on kasutada andmete kiireks uurimiseks Seaborni ja seejärel minna üle Matplotlibile, kui soovid üksikasju kohandada.

---

## 🚀Väljakutse

Uuri Matplotlibi ja Seaborni pakutavaid erinevaid visualiseerimistüüpe. Millised tüübid sobivad kõige paremini regressiooniülesannete jaoks?

## [Loengu järeltest](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Ülevaade ja iseseisev õppimine

Tutvu andmete visualiseerimise paljude võimalustega. Koosta nimekiri saadaolevatest teekidest ja pane kirja, millised sobivad kõige paremini eri tüüpi ülesanneteks, näiteks 2D- ja 3D-visualiseerimiseks. Mida avastad?

## Ülesanne

[Visualiseerimise uurimine](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->