# Runollinen vapaus

## Ohjeet

Käytä [Emily Dickinsonin runoja PoetryDB:stä](https://poetrydb.org/author/Emily%20Dickinson) tutkiaksesi, kuinka hyvin sentimenttipistemäärä kuvaa runon sävyä. Vastaus sisältää kunkin runon otsikon ja säkeet. Tallenna linkitetty JSON-tiedosto nimellä `dickinson.json` muistikirjasi viereen ja lataa se Pythonin vakiokirjaston avulla:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Tämän kertaluonteisen latauksen jälkeen voit suorittaa alla olevat numeroidut vaiheet offline-tilassa. TextBlob, joka asennetaan [kurssin vaatimusten](../../../../requirements.txt), pisteyttää runot paikallisesti ilman ylimääräisiä tiedostolatauksia.

1. Valitse kolme runoa. Ennen niiden pisteyttämistä lue jokainen ja kirjaa, koetko sen sävyn myönteiseksi, kielteiseksi, ristiriitaiseksi vai neutraaliksi. Lainaa säettä, joka tukee tulkintaasi.
2. Yhdistä kunkin runon säkeet yhdeksi merkkijonoksi ja käytä oppitunnin `TextBlob(text).sentiment` saadaksesi sen polariteetin ja subjektiivisuuden. Kirjaa nämä kaksi pistemäärää otsikon ja tulkintasi viereen.
3. Vertaa tulkintojasi pisteisiin. Mitkä sanat voisivat selittää pistemäärän? Missä runon merkitys riippuu asiayhteydestä, jota pistemäärä ei tavoita?

Jos sinulla on käytettävissäsi Azuren sentimenttianalyysi, voit myös lähettää samat runot analysoitaviksi ja verrata sen ennustamia luokkia omiin tulkintoihisi ja TextBlobin polariteettiin. Tämä valinnainen vaihe lähettää runot ulkoiseen palveluun, joten lähetä vain näitä julkaistuja runoja, älä koskaan henkilökohtaista, yksityistä tai arkaluonteista tekstiä.

## Arviointikriteerit

| Kriteerit | Erinomainen                                                                  | Riittävä                                                | Parannettavaa        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Muistikirja on esitetty, ja siinä on perusteellinen analyysi tekijän esimerkkitulosteesta | Muistikirja on keskeneräinen tai siinä ei tehdä analyysiä | Muistikirjaa ei ole esitetty |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->