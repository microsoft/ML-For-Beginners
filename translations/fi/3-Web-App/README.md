# Rakenna verkkosovellus, joka käyttää ML-malliasi

Tässä opetussuunnitelman osiossa tutustut soveltavaan koneoppimisen aiheeseen: siihen, miten Scikit-learn-malli tallennetaan tiedostoksi, jota voidaan käyttää ennusteiden tekemiseen verkkosovelluksessa. Kun malli on tallennettu, opit käyttämään sitä Flaskilla rakennetussa verkkosovelluksessa. Ensin luot mallin käyttäen dataa, joka käsittelee UFO-havaintoja! Sitten rakennat verkkosovelluksen, jonka avulla voit syöttää sekuntimäärän sekä leveys- ja pituusasteen ja ennustaa, minkä maan ilmoituksen mukaan UFO havaittiin.

![UFO-pysäköinti](../../../translated_images/fi/ufo.9e787f5161da9d4d.webp)

Kuva: <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> palvelussa <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Oppitunnit

1. [Rakenna verkkosovellus](1-Web-App/README.md)

## Kiitokset

”Rakenna verkkosovellus” -osion on kirjoittanut ♥️ [Jen Looper](https://twitter.com/jenlooper).

♥️ Tietovisat kirjoitti Rohan Raj.

Aineisto sisältää National UFO Reporting Centerille ilmoitettuja UFO-havaintoja (NUFORC). Se julkaistiin alun perin palvelussa [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) ((arkistoitu kopio)), ja tämä tietovarasto sisältää sen tiedostona [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Verkkosovelluksen arkkitehtuurin esikuvana on osittain ollut [Abhinav Sagarin työ](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->