# Jälkikirjoitus: koneoppiminen todellisessa maailmassa


![Yhteenveto koneoppimisesta todellisessa maailmassa sketchnote-kuvituksena](../../../../translated_images/fi/ml-realworld.26ee274671615577.webp)
> Sketchnote-kuvituksen tekijä: [Tomomi Imura](https://www.twitter.com/girlie_mac)

Tällä kurssilla olet oppinut monia tapoja valmistella dataa koulutusta varten ja luoda koneoppimismalleja. Rakensit useita perinteisiä regressio-, klusterointi-, luokittelu-, luonnollisen kielen käsittely- ja aikasarjamalleja. Onnittelut! Nyt saatat miettiä, mihin kaikkeen tämä liittyy... Mihin näitä malleja käytetään todellisessa maailmassa?

Vaikka tekoäly on herättänyt paljon kiinnostusta teollisuudessa ja siinä hyödynnetään yleensä syväoppimista, perinteisilläkin koneoppimismalleilla on edelleen arvokkaita käyttökohteita. Saatat käyttää joitakin näistä sovelluksista jo tänään! Tällä oppitunnilla tutustut siihen, miten kahdeksan eri toimialaa ja aihealuetta hyödyntää tällaisia malleja tehdäkseen sovelluksistaan suorituskykyisempiä, luotettavampia, älykkäämpiä ja käyttäjille arvokkaampia.

## [Ennakkotietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Rahoitus

Rahoitusalalla on monia mahdollisuuksia koneoppimiselle. Monet alan ongelmat soveltuvat mallinnettaviksi ja ratkaistaviksi koneoppimisen avulla.

### Luottokorttipetosten havaitseminen

Opimme [k-means-klusteroinnista](../../5-Clustering/2-K-Means/README.md) aiemmin kurssilla, mutta miten sitä voidaan käyttää luottokorttipetoksiin liittyvien ongelmien ratkaisemiseen?

K-means-klusterointi on kätevä luottokorttipetosten havaitsemismenetelmässä, jota kutsutaan **poikkeamien tunnistamiseksi**. Poikkeamat eli havaintojen poikkeaminen datajoukon muista arvoista voivat kertoa, käytetäänkö luottokorttia tavanomaisesti vai tapahtuuko jotain epätavallista. Alla linkitetyssä artikkelissa kerrotaan, miten luottokorttidataa voidaan lajitella k-means-klusterointialgoritmilla ja jokainen tapahtuma sijoittaa klusteriin sen perusteella, kuinka paljon se vaikuttaa poikkeamalta. Sen jälkeen voidaan arvioida riskialttiimpia klustereita ja tunnistaa niihin liittyvät petolliset ja lailliset tapahtumat.
[Lähde](https://ijariie.com/manuscript/4783)

### Varallisuudenhoito

Varallisuudenhoidossa henkilö tai yritys hoitaa asiakkaidensa sijoituksia. Tavoitteena on säilyttää ja kasvattaa varallisuutta pitkällä aikavälillä, joten on tärkeää valita hyvin tuottavia sijoituksia.

Yksi tapa arvioida tietyn sijoituksen tuottoa on tilastollinen regressio. [Lineaarinen regressio](../../2-Regression/1-Tools/README.md) on arvokas työkalu, jolla voidaan ymmärtää rahaston tuottoa suhteessa johonkin vertailuarvoon. Voimme myös päätellä, ovatko regressiotulokset tilastollisesti merkitseviä ja kuinka paljon ne vaikuttaisivat asiakkaan sijoituksiin. Analyysiä voi laajentaa myös monimuuttujaregressiolla, jossa voidaan ottaa huomioon muitakin riskitekijöitä. Alla olevasta artikkelista voit lukea esimerkin siitä, miten tätä menetelmää käytetään tietyn rahaston tuoton arviointiin.
[Lähde](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Koulutus

Koulutusala on myös erittäin kiinnostava alue koneoppimisen soveltamiseen. Ratkaistavia kiinnostavia ongelmia ovat esimerkiksi kokeissa tai esseissä lunttaamisen havaitseminen sekä arviointiprosessin tahallisen tai tahattoman vinouman hallinta.

### Opiskelijoiden käyttäytymisen ennustaminen

[Coursera](https://www.coursera.org/), verkossa avoimia kursseja tarjoavalla palvelulla, on erinomainen tekninen blogi, jossa käsitellään monia teknisiä valintoja. Tässä tapaustutkimuksessa he piirsivät regressiosuoran selvittääkseen, onko matalan NPS-arvosanan (Net Promoter Score -arvosanan) ja kurssin keskeyttämisen tai suorittamisen välillä yhteyttä.
[Lähde](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Vinouman vähentäminen

[Grammarly](https://grammarly.com), oikeinkirjoitus- ja kielioppivirheitä tarkistava kirjoitusavustaja, käyttää tuotteissaan kehittyneitä [luonnollisen kielen käsittelyjärjestelmiä](../../6-NLP/README.md) . Yritys julkaisi teknisessä blogissaan kiinnostavan tapaustutkimuksen siitä, miten se käsitteli koneoppimisen sukupuolivinoumaa, johon tutustuit [oikeudenmukaisuuden perusteita käsittelevällä oppitunnillamme](../../1-Introduction/3-fairness/README.md).
[Lähde](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Vähittäiskauppa

Vähittäiskauppa voi ehdottomasti hyötyä koneoppimisesta: sen avulla voidaan parantaa asiakaspolkua ja optimoida varastonhallintaa.

### Asiakaspolun personointi

Wayfair myy kodintarvikkeita, kuten huonekaluja. Sen toiminnassa on ensiarvoisen tärkeää auttaa asiakkaita löytämään heidän makuunsa ja tarpeisiinsa sopivat tuotteet. Tässä artikkelissa yrityksen insinöörit kuvaavat, miten he käyttävät koneoppimista ja luonnollisen kielen käsittelyä ”löytääkseen asiakkaille sopivat tulokset”. Erityisesti heidän Query Intent Engine -järjestelmänsä hyödyntää entiteettien poimintaa, luokittelijan koulutusta, aineistojen ja mielipiteiden poimintaa sekä asiakasarvostelujen tunneanalyysiä. Tämä on tyypillinen esimerkki luonnollisen kielen käsittelyn hyödyntämisestä verkkokaupassa.
[Lähde](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Varastonhallinta

Innovatiiviset ja ketterät yritykset, kuten [StitchFix](https://stitchfix.com), kuluttajille vaatteita lähettävä tilauspalvelu, luottavat vahvasti koneoppimiseen suosituksissa ja varastonhallinnassa. Yrityksen stailaus- ja valikoimatiimit tekevätkin yhteistyötä: ”Yksi datatieteilijöistämme kokeili geneettistä algoritmia ja sovelsi sitä vaatteisiin ennustaakseen, millainen vaate olisi menestys, vaikka sellaista ei vielä ole olemassa. Veimme sen valikoimatiimille, ja nyt he voivat käyttää sitä työkaluna.”
[Lähde](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Terveydenhuolto

Terveydenhuoltoala voi hyödyntää koneoppimista tutkimustyön optimoinnissa sekä logististen ongelmien ratkaisemisessa, kuten potilaiden uudelleen sairaalaan joutumisen ennakoinnissa tai tautien leviämisen estämisessä.

### Kliinisten tutkimusten hallinta

Kliinisten tutkimusten myrkyllisyys on merkittävä huolenaihe lääkevalmistajille. Kuinka suuri myrkyllisyys on siedettävää? Tässä tutkimuksessa erilaisten kliinisten tutkimusmenetelmien analysointi johti uudenlaisen lähestymistavan kehittämiseen kliinisten tutkimusten tulosten todennäköisyyden ennustamiseksi. Erityisesti satunnaismetsän avulla voitiin tuottaa [luokittelija](../../4-Classification/README.md) joka pystyy erottamaan lääkeaineryhmät toisistaan.
[Lähde](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Sairaalaan palaavien potilaiden hallinta

Sairaalahoito on kallista, varsinkin jos potilas joutuu palaamaan sairaalaan. Tässä artikkelissa käsitellään yritystä, joka ennustaa potilaan sairaalaan palaamisen todennäköisyyttä käyttämällä [klusterointialgoritmeja](../../5-Clustering/README.md) . Klusterit auttavat analyytikkoja ”löytämään uudelleen sairaalaan joutuneiden potilaiden ryhmiä, joilla voi olla yhteinen syy”.
[Lähde](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Tautien hallinta

COVID-19-pandemian aikana tutkijat vertailivat SIR-, lineaarisen regression, logistisen funktion ja ARIMA-malleja tapausmäärien ennustamiseksi.
[Lähde](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ekologia ja vihreä teknologia

Luonto ja ekologia muodostuvat monista herkistä järjestelmistä, joissa eläinten ja luonnon vuorovaikutus korostuu. Näitä järjestelmiä on tärkeää pystyä mittaamaan tarkasti ja toimimaan asianmukaisesti, jos jotakin tapahtuu, kuten metsäpalo tai eläinkannan väheneminen.

### Metsien hallinta

Opit [vahvistusoppimisesta](../../8-Reinforcement/README.md) aiemmilla oppitunneilla. Siitä voi olla paljon hyötyä, kun pyritään ennustamaan luonnon ilmiöitä. Sitä voidaan käyttää erityisesti ekologisten ongelmien, kuten metsäpalojen ja haitallisten vieraslajien leviämisen, seuraamiseen. Kanadassa tutkijaryhmä käytti vahvistusoppimista satelliittikuvista muodostettujen metsäpalojen dynamiikkamallien rakentamiseen. Innovatiivisen ”alueellisesti leviävän prosessin (SSP)” avulla he mallinsivat metsäpaloa ”agenttina, joka voi sijaita missä tahansa maiseman solussa”. ”Tuli voi missä tahansa sijainnissa ja milloin tahansa levitä pohjoiseen, etelään, itään tai länteen tai olla leviämättä lainkaan.”

Tämä lähestymistapa kääntää tavanomaisen vahvistusoppimisen asetelman päinvastaiseksi, sillä vastaavan Markovin päätösprosessin dynamiikka (MDP) on välittömän metsäpalon leviämisen tunnettu funktio.” Lue lisää tämän ryhmän käyttämistä klassisista algoritmeista alla olevasta linkistä.
[Lähde](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Eläinten liikkeiden tunnistaminen

Vaikka syväoppiminen on mullistanut eläinten liikkeiden visuaalisen seurannan (voit rakentaa oman [jääkarhuseurannan](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) täällä), perinteisellä koneoppimisella on yhä paikkansa tässä tehtävässä.

Tuotantoeläinten liikkeiden seurantaan käytettävät sensorit ja esineiden internet hyödyntävät tällaista visuaalista käsittelyä, mutta myös yksinkertaisemmat koneoppimistekniikat ovat hyödyllisiä datan esikäsittelyssä. Esimerkiksi tässä artikkelissa seurattiin ja analysoitiin lampaiden asentoja erilaisilla luokittelualgoritmeilla. Saatat tunnistaa sivulla 335 olevan ROC-käyrän.
[Lähde](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Energiankulutuksen hallinta
  
Aikasarjojennustamista käsittelevillä [oppitunneillamme](../../7-TimeSeries/README.md)mainitsimme älykkäät pysäköintimittarit esimerkkinä siitä, miten kaupunki voi kasvattaa tulojaan kysyntää ja tarjontaa ymmärtämällä. Tässä artikkelissa kerrotaan yksityiskohtaisesti, kuinka klusteroinnin, regression ja aikasarjojennustamisen yhdistäminen auttoi ennustamaan tulevaa energiankulutusta Irlannissa älymittareiden datan perusteella.
[Lähde](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Vakuutus

Vakuutusala hyödyntää myös koneoppimista käyttökelpoisten rahoitus- ja vakuutusmatemaattisten mallien rakentamiseen ja optimointiin. 

### Volatiliteetin hallinta

Henkivakuutusyhtiö MetLife kertoo avoimesti, miten se analysoi ja vähentää rahoitusmalliensa volatiliteettia. Tässä artikkelissa näet binäärisen ja järjestysasteikollisen luokittelun visualisointeja. Löydät myös ennusteiden visualisointeja.
[Lähde](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (arkistoitu kopio)

## 🎨 Taide, kulttuuri ja kirjallisuus

Taiteen alalla, esimerkiksi journalismissa, on monia kiinnostavia ongelmia. Valeuutisten tunnistaminen on suuri haaste, sillä niiden on osoitettu vaikuttavan ihmisten mielipiteisiin ja jopa horjuttavan demokratioita. Myös museot voivat hyötyä koneoppimisesta monin tavoin, esineiden välisten yhteyksien löytämisestä resurssien suunnitteluun.

### Valeuutisten tunnistaminen

Valeuutisten tunnistamisesta on tullut kissa ja hiiri -leikkiä nykyisessä mediassa. Tässä artikkelissa tutkijat ehdottavat, että useita opiskelemistamme koneoppimistekniikoista yhdistävää järjestelmää voitaisiin testata ja paras malli ottaa käyttöön: ”Järjestelmä perustuu luonnollisen kielen käsittelyyn, jolla datasta poimitaan piirteitä. Näitä piirteitä käytetään sitten koneoppimisen luokittelijoiden, kuten Naive Bayesin ja tukivektorikoneen (SVM), satunnaismetsän (RF), stokastisen gradienttilaskun (SGD)ja logistisen regression(LR)."
[Lähde](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Artikkeli osoittaa, miten eri koneoppimisen osa-alueiden yhdistäminen voi tuottaa kiinnostavia tuloksia, jotka auttavat estämään valeuutisten leviämistä ja niiden aiheuttamaa todellista vahinkoa. Tässä tapauksessa syynä olivat COVID-hoitoja koskevat huhut, jotka yllyttivät väkivaltaan.

### Koneoppiminen museoissa

Museot ovat tekoälyn vallankumouksen kynnyksellä: kokoelmien luettelointi ja digitointi sekä esineiden välisten yhteyksien löytäminen helpottuvat teknologian kehittyessä. Hankkeet, kuten [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) , auttavat avaamaan vaikeasti saatavilla olevien kokoelmien, kuten Vatikaanin arkiston, salaisuuksia. Koneoppimismallit hyödyttävät myös museoiden liiketoimintaa.

Esimerkiksi Chicagon taideinstituutti rakensi malleja ennustamaan, mistä kävijät ovat kiinnostuneita ja milloin he tulevat näyttelyihin. Tavoitteena on luoda jokaisella museokäynnillä yksilöllinen ja optimoitu kävijäkokemus. ”Tilivuonna 2017 malli ennusti kävijämäärän ja pääsylipputulot prosentin tarkkuudella”, kertoo taideinstituutin varatoimitusjohtaja Andrew Simnick.
[Lähde](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Markkinointi

### Asiakkaiden segmentointi

Tehokkaimmat markkinointistrategiat kohdistavat viestinsä eri tavoin erilaisiin asiakasryhmiin. Klusterianalyysi voi auttaa tunnistamaan asiakasryhmiä, jotta markkinointia voidaan kohdentaa tarkemmin. Lue lisää tästä [markkinoinnin klusterianalyysin yleiskatsauksesta](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Haaste

Etsi jokin muu toimiala, joka hyötyy joistakin tällä kurssilla oppimistasi tekniikoista, ja selvitä, miten se käyttää koneoppimista.

## [Lopputietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Kertaus ja itsenäinen opiskelu

Wayfairin datatieteen tiimillä on useita kiinnostavia videoita siitä, miten he käyttävät koneoppimista yrityksessään. Kannattaa [käydä katsomassa](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Tehtävä

[Koneoppimisen aarteenetsintä](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->