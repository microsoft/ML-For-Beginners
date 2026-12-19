# Koneoppimisen klusterointimallit

Klusterointi on koneoppimisen tehtävä, jossa pyritään löytämään toisiaan muistuttavia kohteita ja ryhmittelemään ne klustereiksi. Klusterointi eroaa muista koneoppimisen lähestymistavoista siinä, että se tapahtuu automaattisesti; itse asiassa voidaan sanoa, että se on ohjatun oppimisen vastakohta.

## Alueellinen aihe: klusterointimallit nigerialaisen yleisön musiikkimaun tarkastelussa 🎧

Nigerian monimuotoisella yleisöllä on monipuolinen musiikkimaku. Spotify-palvelusta kerättyjen tietojen pohjalta (artikkelin innoittamana [tätä artikkelia](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), tarkastellaan Nigeriassa suosittua musiikkia. Tämä tietoaineisto sisältää tietoja eri kappaleiden ”tanssittavuus”-pisteistä, akustisuudesta, äänekkyydestä, ”puheellisuudesta”, suosiosta ja energisyydestä. Tästä aineistosta on kiinnostavaa löytää kaavoja!

![Levysoitin](../../../translated_images/fi/turntable.f2b86b13c53302dc.webp)

> Kuvaaja: <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> sivustolla <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
Tässä oppituntisarjassa tutustut uusiin tapoihin analysoida dataa klusterointitekniikoiden avulla. Klusterointi on erityisen hyödyllistä silloin, kun tietoaineistostasi puuttuvat luokat. Jos aineistossa on luokat, aiemmilla oppitunneilla oppimasi luokittelumenetelmät voivat olla hyödyllisempiä. Kun haluat ryhmitellä luokittelematonta dataa, klusterointi on kuitenkin mainio tapa löytää kaavoja.

> Saatavilla on hyödyllisiä vähäkoodisia työkaluja, joiden avulla voit oppia työskentelemään klusterointimallien kanssa. Kokeile [Azure ML:ää tähän tehtävään](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Oppitunnit

1. [Johdanto klusterointiin](1-Visualize/README.md)
2. [K-Means-klusterointi](2-K-Means/README.md)

## Kiitokset

Nämä oppitunnit kirjoitti 🎶 [Jen Looper](https://www.twitter.com/jenlooper) hyödyllisiä arvioita antoivat [Rishit Dagli](https://twitter.com/rishit_dagli) ja [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

Aineisto [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) on peräisin Kagglesta, ja se on koottu Spotify-palvelusta kerätyistä tiedoista.

Hyödyllisiä K-Means-esimerkkejä, jotka auttoivat tämän oppitunnin laatimisessa, ovat tämä [iiriksen tarkastelu](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), tämä [johdantonotebook](https://www.kaggle.com/prashant111/k-means-clustering-with-python)sekä Kaggle-käyttäjä ankandashin hypoteettinen kansalaisjärjestöesimerkki, joka ei ole enää saatavilla.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->