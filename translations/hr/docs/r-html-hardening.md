# Ojačavanje HTML-a generiranog za R lekcije

U repozitoriju spremljeni `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
i `lesson_12.html` ugrađuju Bootstrap 3.3.5 i jQuery UI 1.11.4 (lekcije 1–2) ili
1.13.2 (lekcije 4, 11–12). To su lokalne, ciljane zakrpe dobavljačkog koda, a ne
nadogradnja uzvodne biblioteke. Postojeće obavijesti o licencama zadržavaju se.

Nakon renderiranja bilo koje od njima susjednih `.Rmd` datoteka pomoću `rmarkdown::render`, pokrenite
ove naredbe iz korijena repozitorija (Node.js 18 ili noviji):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Naredba obrađuje pet eksplicitnih putanja navedenih u skripti. Čuva
završetke redaka, sadržaj lekcija, stilove, navigaciju i ugrađeni izvorni sadržaj za preuzimanje.
Ponovljena primjena ne unosi promjene. Provjerava svaki ulaz prije
zapisivanja, odbacuje neočekivani Bootstrap kod ili nedostajuće/ili duplicirane obrasce zakrpa UI-ja,
te završava neuspješno umjesto da tiho preskoči promijenjeni dobavljački paket.
Kad alati za renderiranje promijene te pakete, pregledajte njihov novi kod prije ažuriranja
očekivanog sažetka ili obrazaca zakrpa. SHA-256 otisak Bootstrap paketa provjerava se
nakon normalizacije CRLF-a u LF, pa funkcioniraju i završeci redaka pri renderiranju i pri preuzimanju iz repozitorija.

## Pravila lokalnih zakrpa

- Kartice UI-ja zaštićuju obrnute kose crte **prije** interpunkcijskih znakova. Grupiranje naslijeđenih radio-gumba UI-ja
  uspoređuje nazive DOM-a doslovno, umjesto da ih interpolira u selektore,
  uz očuvanje postojećeg opsega obrazaca s obrascem i bez njega.
- Ciljevi alert, carousel, collapse, dropdown, modal i tab komponente Bootstrapa koriste
  dohvaćanja samo putem selektora umjesto stvaranja jQuery nizova koji mogu sadržavati HTML.
  Kartice i dalje prihvaćaju postojeće DOM/i jQuery ciljeve.
- Okviri prikaza za tooltip/i popover te ciljevi affix tretiraju nizove kao selektore, a
  zadržavaju DOM, jQuery i zadane ciljeve window. Povratni pozivi okvira prikaza i dalje se izvršavaju
  jednom s izvornim kontekstom i argumentom; rezultati niza koriste samo
  dohvaćanje putem selektora.
- Naslijeđeno pozicioniranje UI-ja tretira niz `of` ciljeve kao selektore, u skladu s
  novijom ugrađenom verzijom UI-ja. Obje verzije UI-ja također koriste samo dohvaćanje putem selektora za
  nizove `within` spremnika, uz očuvanje spremnika element, window i document.
  Naslijeđeno pozicioniranje koristi nulte pomake za spremnike window i/document
  , čime se izbjegava jQuery `offset()` poziv koji vrijedi samo za elemente na tim objektima.
- Naslovi tooltipa i naslovi popovera/kao i njihov sadržaj, samo su **tekst**, uključujući vrijednosti
  iz DOM atributa ili povratnih poziva, čak i kada je naveden `html: true` ili `data-html="true"`
  . Oznake se prikazuju doslovno. Zadržava se zadana konstrukcija predloška tooltipa/i popovera
  Bootstrapa; prilagođeni predlošci i dalje se smatraju pouzdanim kodom.

Riječ je o promjenama u sklopu obrane u dubinu za sedam nalaza visokog stupnja ozbiljnosti zbog nepotpunog escapiranja i trideset
nalaza visokog stupnja ozbiljnosti u obradi DOM-a u Bootstrapu, uz dvanaest nalaza srednjeg stupnja ozbiljnosti u
obradi okvira prikaza, affix-a i naslijeđenog pozicioniranja. Ojačana je i `within`
obrada spremnika. Nije potvrđen nijedan put unosa kojim bi napadač mogao upravljati u ovim statičkim stranicama.
Već zaštićena obrada u modernom UI-ju `of` i
navigacija lokacijom koja sadrži samo fragment nisu promijenjene; osam upozorenja čine se
lažno pozitivnima, a ne razlogom za uklanjanje zaštitnog koda. Prolazak ovih provjera
ne dokazuje da su CodeQL upozorenja riješena; pokrenite CodeQL ponovno kako biste to
zasebno potvrdili. Ovom se naredbom ne odbacuje nijedno upozorenje.

## Provjera valjanosti

Testovi bez ovisnosti na Nodeu provjeravaju sintaksu stvarnog umetnutog JavaScripta, uspoređuju sadržaj koji nije od dobavljača s Gitom
i `HEAD`provjeravaju ponovljenu primjenu i odbacivanje
neočekivanog ulaza. Ako je instaliran Chrome ili Edge, testovi također pokreću **stvarne
ugrađene skripte dobavljača** u Chromiumu bez grafičkog sučelja: opasne nizove, doslovne
selektorske/nazive radio-gumba, uobičajenu navigaciju ciljevima, plutajući sadržaj, pravila teksta za
tooltip i/popover, povratne pozive okvira prikaza, opcije affix, ciljeve
pozicioniranja,/spremnike i/naziv datoteke za preuzimanje izvornog sadržaja.

Testovi pronalaze standardne instalacije Chromea u sustavu Windows/i Edgea ili koriste putanju do izvršne datoteke
u `R_HTML_BROWSER`. Testovi preglednika izričito se preskaču ako nijedan nije pronađen;
preskakanje ne znači provjeru u pregledniku. Testni okviri preglednika i izolirani profili
stvaraju se u `.github\tests` i potom uklanjaju. Pokretač zahtijeva
dovršeno izvješće preglednika unutar 40 sekundi i prekida samo procese koji koriste
njegov izolirani profil, tako da pozadinski procesi preglednika za obradu/rušenja ne mogu beskonačno zadržavati test.
R, renderiranje R Markdowna i CodeQL ne pokreću se
ovim skupom testova.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->