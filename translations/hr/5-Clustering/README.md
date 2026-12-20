# Modeli klasteriranja za strojno učenje

Klasteriranje je zadatak strojnog učenja u kojem se traže objekti koji nalikuju jedni drugima i grupiraju u skupine koje se nazivaju klasterima. Klasteriranje se od drugih pristupa u strojnom učenju razlikuje po tome što se sve odvija automatski; zapravo, može se reći da je suprotnost nadziranom učenju.

## Regionalna tema: modeli klasteriranja za glazbeni ukus nigerijske publike 🎧

Raznolika publika Nigerije ima raznolike glazbene ukuse. Koristeći podatke prikupljene sa Spotifyja (nadahnuti [ovim člankom](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), pogledajmo neku popularnu glazbu u Nigeriji. Ovaj skup podataka sadrži informacije o raznim pjesmama: ocjenu „plesnosti”, „akustičnosti”, glasnoću, „govorni sadržaj”, popularnost i energičnost. Bit će zanimljivo otkriti obrasce u tim podacima!

![Gramofon](../../../translated_images/hr/turntable.f2b86b13c53302dc.webp)

> Fotografija autora <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> na <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplashu</a>
  
U ovom ćete nizu lekcija otkriti nove načine analize podataka tehnikama klasteriranja. Klasteriranje je posebno korisno kada vaš skup podataka nema oznake. Ako ih ima, korisnije bi mogle biti tehnike klasifikacije, poput onih koje ste naučili u prethodnim lekcijama. No kada želite grupirati neoznačene podatke, klasteriranje je izvrstan način za otkrivanje obrazaca.

> Postoje korisni alati s malo programiranja koji vam mogu pomoći da naučite raditi s modelima klasteriranja. Isprobajte [Azure ML za ovaj zadatak](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Lekcije

1. [Uvod u klasteriranje](1-Visualize/README.md)
2. [Klasteriranje metodom K-Means](2-K-Means/README.md)

## Zahvale

Ove je lekcije uz 🎶 napisala [Jen Looper](https://www.twitter.com/jenlooper) uz korisne recenzije [Rishita Daglija](https://twitter.com/rishit_dagli) i [Muhammada Sakiba Khana Inana](https://twitter.com/Sakibinan).

Skup podataka [Nigerijske pjesme](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) preuzet je s Kagglea, a podaci su prikupljeni sa Spotifyja.

Korisni primjeri metode K-Means koji su pomogli u izradi ove lekcije uključuju ovo [istraživanje skupa podataka Iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering)ovu [uvodnu bilježnicu](https://www.kaggle.com/prashant111/k-means-clustering-with-python), kao i hipotetski primjer nevladine organizacije korisnika Kagglea ankandash, koji više nije dostupan.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->