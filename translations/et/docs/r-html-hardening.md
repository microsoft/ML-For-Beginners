# Genereeritud R-tundide HTML-i turvalisemaks muutmine

Repositooriumis olevad `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
ja `lesson_12.html` sisaldavad manustatud teeke Bootstrap 3.3.5 ja jQuery UI 1.11.4 (tundides 1–2) või
1.13.2 (tundides 4, 11–12). Need on kohalikud, sihitud tarnijateekide paigaparandused, mitte
ülesvoolu teegi uuendus. Olemasolevad litsentsiteated on säilitatud.

Pärast nendega seotud `.Rmd` failide renderdamist käsuga `rmarkdown::render`, käivitage
need käsud repositooriumi juurkataloogist (Node.js 18 või uuem):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Käsk töötleb skriptis loetletud viit selgesõnalist rada. See säilitab
reavahetused, tunni sisu, stiilid, navigeerimise ja manustatud lähtekoodi allalaadimise
andmestiku. Korduv rakendamine ei tee muudatusi. Enne
kirjutamist valideeritakse kõik sisendid; ootamatu Bootstrapi kood või puuduvad/või dubleeruvad UI paigaparanduse mustrid lükatakse tagasi,
ning muudetud tarnijakomplekti korral lõpetatakse töö ebaõnnestunult, mitte ei jäeta seda vaikselt vahele.
Kui renderdustööriistad neid komplekte muudavad, vaadake nende uus kood enne oodatud
räsi või paigamustrite uuendamist üle. Bootstrapi SHA-256 sõrmejälge kontrollitakse
pärast CRLF-i normaliseerimist LF-iks, nii et renderduse ja väljavõtte reavahetused sobivad mõlemad.

## Kohalike paigaparanduste põhimõtted

- UI vahekaardid paotavad kurakaldkriipsud **enne** kirjavahemärke. Pärand-UI raadionuppude rühmitamine
  võrdleb DOM-i nimesid sõna-sõnalt, selle asemel et need selektoritesse interpoleerida,
  säilitades olemasoleva vormi- ja vormivälise ulatuse.
- Bootstrapi alert-, carousel-, collapse-, dropdown-, modal- ja tab-sihtmärgid kasutavad
  HTML-i käsitleva jQuery stringide koostamise asemel ainult selektoripõhiseid otsinguid.
  Vahekaardid aktsepteerivad endiselt olemasolevaid DOM-i/jQuery sihtmärke.
- Tooltipi/ja popoveri vaatealad ning affix-sihtmärgid käsitlevad stringe selektoritena, säilitades
  DOM-i, jQuery ja vaikeväärtusena akna sihtmärgid. Vaateala tagasihelistused käivitatakse endiselt
  üks kord algse konteksti ja argumendiga; stringitulemuste korral kasutatakse samuti ainult selektoripõhist
  otsingut.
- Pärand-UI positsioneerimine käsitleb stringist `of` sihtmärke selektoritena, nagu uuem
  komplekteeritud UI versioon. Mõlemad UI versioonid kasutavad stringist
  stringi `within` konteinerite puhul samuti ainult selektoripõhist otsingut, säilitades elemendi-, akna- ja dokumendikonteinerid.
  Pärandpositsioneerimine kasutab akna-/ja dokumendikonteinerite korral
  nullnihkeid, vältides nende objektide puhul ainult elementidele sobivat jQuery `offset()` väljakutset.
- Tooltipi tiitlid ja popoveri sisu/on **ainult tekst**, kaasa arvatud väärtused
  DOM-i atribuutidest või tagasihelistustest, isegi kui `html: true` või `data-html="true"`
  on määratud. Märgendus kuvatakse sõna-sõnalt. Säilitatakse Bootstrapi vaikimisi tooltipi/ja popoveri
  malli koostamine; kohandatud mallid jäävad usaldatud koodiks.

Need on täiendavad kaitsemeetmed seitsme puuduliku paotamise ja kolmekümne
Bootstrapi DOM-i käsitlemise kõrge raskusastmega leiu ning kaheteistkümne keskmise raskusastmega
vaateala, affix-i ja pärandpositsioneerimise leiuga. Ka nendega tihedalt seotud `within`
konteinerite käsitlemist on tugevdatud. Nendel staatilistel lehtedel ei ole kinnitatud ühtegi ründaja juhitavat sisenditeed.
Juba kaitstud uuema UI `of` käsitlemine ja
ainult fragmendil põhinev asukohas navigeerimine on muutmata; nende kaheksa hoiatust näivad
olevat valepositiivsed, mitte põhjus kaitsekoodi eemaldamiseks. Nende kontrollide läbimine
ei tõenda CodeQL-i hoiatuste lahendamist; käivitage selle kinnitamiseks
CodeQL eraldi uuesti. See käsk ei jäta ühtegi hoiatust kõrvale.

## Valideerimine

Sõltuvusteta Node'i testid kontrollivad tegeliku tekstisisese JavaScripti süntaksit, võrdlevad
mitte-tarnijasisu Gitiga `HEAD`ning kontrollivad korduvrakendamist ja ootamatu sisendi tagasilükkamist.
Kui Chrome või Edge on installitud, käivitavad need ka **tegelikke
manustatud tarnijaskripte** peata Chromiumis: ohtlikke stringe, sõnasõnalisi
selektorite/raadionuppude nimesid, tavalist sihtmärgi navigeerimist, hõljuvat sisukorda,
tooltipi ja/popoveri tekstipoliitikat, vaateala tagasihelistusi, affix-suvandeid, positsioneerimise
sihtmärke,/konteinereid ning lähtekoodi allalaadimise failinime/andmestikku.

Testid leiavad tavalised Windowsi Chrome'i/ja Edge'i paigaldused või kasutavad käivitatava faili
teed `R_HTML_BROWSER`. Brauseritestid jäetakse selgesõnaliselt vahele, kui ühtegi ei leita;
vahelejätmine ei tähenda brauseris valideerimist. Brauseri testimisraamistikud ja eraldatud profiilid
luuakse asukohta `.github\tests` ja eemaldatakse pärast. Käivitaja nõuab
40 sekundi jooksul valminud brauseriaruannet ning lõpetab ainult eraldatud profiili kasutavad protsessid,
nii et taustal töötavad brauseri/krahhitöötlejad ei saa
testi lõputult ootama jätta. R-i, R Markdowni renderdamist ega CodeQL-i ei
käivitata selles testikomplektis.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->