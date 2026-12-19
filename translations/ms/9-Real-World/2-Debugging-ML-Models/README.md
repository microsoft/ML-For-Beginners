# Pasca-kata: Penyahpepijatan Model dalam Pembelajaran Mesin menggunakan Komponen Papan Pemuka AI Bertanggungjawab
 

## [Kuiz prakuliah](https://ff-quizzes.netlify.app/en/ml/)
 
## Pengenalan

Pembelajaran mesin memberi kesan kepada kehidupan seharian kita. AI semakin digunakan dalam beberapa sistem terpenting yang mempengaruhi kita sebagai individu dan juga masyarakat, daripada penjagaan kesihatan, kewangan, pendidikan hingga pekerjaan. Contohnya, sistem dan model terlibat dalam tugas membuat keputusan harian, seperti diagnosis penjagaan kesihatan atau pengesanan penipuan. Sehubungan itu, kemajuan AI berserta penerapannya yang semakin pesat disertai jangkaan masyarakat yang berubah-ubah dan peraturan yang semakin berkembang sebagai tindak balas. Kita sentiasa melihat bidang yang sistem AI masih gagal memenuhi jangkaan; sistem tersebut mendedahkan cabaran baharu; dan kerajaan mula mengawal selia penyelesaian AI. Oleh itu, penting untuk menganalisis model ini supaya hasil yang adil, boleh dipercayai, inklusif, telus dan bertanggungjawab dapat diberikan kepada semua orang.

Dalam kurikulum ini, kita akan melihat alat praktikal yang boleh digunakan untuk menilai sama ada model mempunyai isu AI bertanggungjawab. Teknik penyahpepijatan pembelajaran mesin tradisional cenderung berdasarkan pengiraan kuantitatif seperti ketepatan agregat atau purata kehilangan ralat. Bayangkan perkara yang boleh berlaku apabila data yang anda gunakan untuk membina model ini tidak merangkumi demografi tertentu, seperti kaum, jantina, pandangan politik, agama, atau mewakili demografi tersebut secara tidak seimbang. Bagaimana pula jika output model ditafsirkan sebagai memihak kepada demografi tertentu? Hal ini boleh menyebabkan kumpulan ciri sensitif ini diwakili secara berlebihan atau kurang, lalu menimbulkan isu keadilan, keterangkuman atau kebolehpercayaan model. Faktor lain ialah model pembelajaran mesin dianggap sebagai kotak hitam, yang menyukarkan pemahaman dan penerangan tentang perkara yang mempengaruhi ramalan model. Semua ini ialah cabaran yang dihadapi oleh saintis data dan pembangun AI apabila mereka tidak mempunyai alat yang mencukupi untuk menyahpepijat dan menilai keadilan atau kebolehpercayaan model.

Dalam pelajaran ini, anda akan mempelajari cara menyahpepijat model anda menggunakan:

-	**Analisis Ralat**: mengenal pasti bahagian dalam taburan data anda yang mempunyai kadar ralat model yang tinggi.
-	**Gambaran Keseluruhan Model**: melakukan analisis perbandingan merentas kohort data yang berbeza untuk menemukan ketaksamaan dalam metrik prestasi model anda.
-	**Analisis Data**: menyiasat kemungkinan berlakunya perwakilan data anda secara berlebihan atau kurang, yang boleh menyebabkan model memihak kepada satu demografi data berbanding yang lain.
-	**Kepentingan Ciri**: memahami ciri yang mempengaruhi ramalan model anda pada peringkat global atau setempat.

## Prasyarat

Sebagai prasyarat, sila ikuti ulasan [Alat AI Bertanggungjawab untuk pembangun](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF tentang Alat AI Bertanggungjawab](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analisis Ralat

Metrik prestasi model tradisional yang digunakan untuk mengukur ketepatan kebanyakannya ialah pengiraan berdasarkan ramalan yang betul berbanding yang salah. Contohnya, model yang tepat sebanyak 89% dengan kehilangan ralat 0.001 boleh dianggap berprestasi baik. Ralat selalunya tidak tersebar secara seragam dalam set data asas anda. Anda mungkin mendapat skor ketepatan model sebanyak 89%, tetapi mendapati terdapat kawasan data yang modelnya gagal sebanyak 42% daripada masa. Kesan corak kegagalan ini dalam kumpulan data tertentu boleh menyebabkan isu keadilan atau kebolehpercayaan. Penting untuk memahami bahagian yang model berprestasi baik atau sebaliknya. Rantau data yang mempunyai banyak ketidaktepatan dalam model anda mungkin merupakan demografi data yang penting.  

![Analisis dan nyahpepijat ralat model](../../../../translated_images/ms/ea-error-distribution.117452e1177c1dd8.webp)

Komponen Analisis Ralat pada papan pemuka RAI menggambarkan cara kegagalan model tersebar merentas pelbagai kohort menggunakan visualisasi pepohon. Ini berguna untuk mengenal pasti ciri atau bahagian dalam set data anda yang mempunyai kadar ralat tinggi. Dengan melihat punca kebanyakan ketidaktepatan model, anda boleh mula menyiasat punca asasnya. Anda juga boleh mencipta kohort data untuk dianalisis. Kohort data ini membantu proses penyahpepijatan untuk menentukan sebab prestasi model baik dalam satu kohort tetapi banyak ralat dalam kohort yang lain.   

![Analisis Ralat](../../../../translated_images/ms/ea-error-cohort.6886209ea5d438c4.webp)

Petunjuk visual pada peta pepohon membantu anda menemukan kawasan bermasalah dengan lebih cepat. Contohnya, semakin gelap warna merah pada nod pepohon, semakin tinggi kadar ralatnya.  

Peta haba ialah satu lagi fungsi visualisasi yang boleh digunakan pengguna untuk menyiasat kadar ralat menggunakan satu atau dua ciri, bagi menemukan penyumbang kepada ralat model merentas seluruh set data atau kohort.

![Peta Haba Analisis Ralat](../../../../translated_images/ms/ea-heatmap.8d27185e28cee383.webp)

Gunakan analisis ralat apabila anda perlu:

* Memahami secara mendalam taburan kegagalan model merentas set data serta beberapa dimensi input dan ciri.
* Memecahkan metrik prestasi agregat untuk menemukan kohort yang mempunyai ralat secara automatik, bagi memaklumkan langkah mitigasi yang disasarkan.

## Gambaran Keseluruhan Model

Menilai prestasi model pembelajaran mesin memerlukan pemahaman menyeluruh tentang tingkah lakunya. Hal ini boleh dicapai dengan menyemak lebih daripada satu metrik seperti kadar ralat, ketepatan, dapatan semula, kejituan atau MAE (Ralat Mutlak Purata) untuk menemukan ketaksamaan antara metrik prestasi. Satu metrik prestasi mungkin kelihatan baik, tetapi ketidaktepatan boleh ditunjukkan oleh metrik yang lain. Selain itu, perbandingan metrik bagi mengesan ketaksamaan merentas seluruh set data atau kohort membantu menjelaskan bahagian yang model berprestasi baik atau sebaliknya. Hal ini amat penting untuk melihat prestasi model merentas ciri sensitif berbanding ciri tidak sensitif (contohnya, kaum, jantina atau umur pesakit) bagi mendedahkan kemungkinan ketidakadilan pada model. Contohnya, mendapati model menghasilkan lebih banyak ralat dalam kohort yang mempunyai ciri sensitif boleh mendedahkan kemungkinan ketidakadilan pada model.

Komponen Gambaran Keseluruhan Model pada papan pemuka RAI bukan sahaja membantu menganalisis metrik prestasi perwakilan data dalam kohort, malah membolehkan pengguna membandingkan tingkah laku model merentas kohort yang berbeza.

![Kohort set data - gambaran keseluruhan model dalam papan pemuka RAI](../../../../translated_images/ms/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Fungsi analisis berasaskan ciri komponen ini membolehkan pengguna mengecilkan skop kepada subkumpulan data dalam ciri tertentu untuk mengenal pasti anomali secara terperinci. Contohnya, papan pemuka ini mempunyai keupayaan terbina dalam untuk menjana kohort secara automatik bagi ciri yang dipilih pengguna (contohnya, *"time_in_hospital < 3"* atau *"time_in_hospital >= 7"*). Hal ini membolehkan pengguna mengasingkan ciri tertentu daripada kumpulan data yang lebih besar untuk melihat sama ada ciri itu merupakan faktor utama yang menyebabkan hasil model yang salah.

![Kohort ciri - gambaran keseluruhan model dalam papan pemuka RAI](../../../../translated_images/ms/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Komponen Gambaran Keseluruhan Model menyokong dua kelas metrik ketaksamaan:

**Ketaksamaan dalam prestasi model**: Set metrik ini mengira ketaksamaan (perbezaan) dalam nilai metrik prestasi yang dipilih merentas subkumpulan data. Berikut ialah beberapa contoh:

* Ketaksamaan dalam kadar ketepatan
* Ketaksamaan dalam kadar ralat
* Ketaksamaan dalam kejituan
* Ketaksamaan dalam dapatan semula
* Ketaksamaan dalam ralat mutlak purata (MAE)

**Ketaksamaan dalam kadar pemilihan**: Metrik ini mengandungi perbezaan dalam kadar pemilihan (ramalan yang memihak) dalam kalangan subkumpulan. Contohnya ialah ketaksamaan kadar kelulusan pinjaman. Kadar pemilihan bermaksud pecahan titik data dalam setiap kelas yang dikelaskan sebagai 1 (dalam pengelasan binari) atau taburan nilai ramalan (dalam regresi).

## Analisis Data

> "Jika anda menyeksa data cukup lama, data itu akan mengaku apa-apa sahaja" - Ronald Coase

Kenyataan ini kedengaran melampau, tetapi memang benar bahawa data boleh dimanipulasi untuk menyokong sebarang kesimpulan. Manipulasi sedemikian kadangkala berlaku tanpa disengajakan. Sebagai manusia, kita semua mempunyai kecenderungan berat sebelah, dan selalunya sukar untuk menyedari apabila kita memasukkan kecenderungan tersebut ke dalam data. Memastikan keadilan dalam AI dan pembelajaran mesin kekal sebagai cabaran yang rumit. 

Data merupakan titik buta yang besar bagi metrik prestasi model tradisional. Anda mungkin memperoleh skor ketepatan yang tinggi, tetapi hal ini tidak semestinya mencerminkan kecenderungan berat sebelah asas dalam data yang mungkin terdapat dalam set data anda. Contohnya, jika 27% jawatan eksekutif dalam set data pekerja di sesebuah syarikat dipegang oleh wanita dan 73% oleh lelaki pada tahap yang sama, model AI pengiklanan pekerjaan yang dilatih menggunakan data ini mungkin menyasarkan kebanyakannya khalayak lelaki untuk jawatan kanan. Ketidakseimbangan dalam data ini memesongkan ramalan model sehingga memihak kepada satu jantina. Hal ini mendedahkan isu keadilan, iaitu kecenderungan berat sebelah jantina dalam model AI.  

Komponen Analisis Data pada papan pemuka RAI membantu mengenal pasti bahagian yang mengalami perwakilan berlebihan atau kurang dalam set data. Komponen ini membantu pengguna mendiagnosis punca asas ralat dan isu keadilan yang timbul daripada ketidakseimbangan data atau kekurangan perwakilan kumpulan data tertentu. Hal ini membolehkan pengguna menggambarkan set data berdasarkan hasil yang diramal dan sebenar, kumpulan ralat dan ciri tertentu. Kadangkala, penemuan kumpulan data yang kurang diwakili juga boleh mendedahkan bahawa model tidak belajar dengan baik, lalu menyebabkan ketidaktepatan yang tinggi. Model yang mempunyai kecenderungan berat sebelah data bukan sahaja menimbulkan isu keadilan, malah menunjukkan bahawa model itu tidak inklusif atau boleh dipercayai.

![Komponen Analisis Data pada Papan Pemuka RAI](../../../../translated_images/ms/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Gunakan analisis data apabila anda perlu:

* Meneroka statistik set data anda dengan memilih penapis yang berbeza untuk membahagikan data anda kepada dimensi yang berbeza (juga dikenali sebagai kohort).
* Memahami taburan set data anda merentas kohort dan kumpulan ciri yang berbeza.
* Menentukan sama ada dapatan anda yang berkaitan dengan keadilan, analisis ralat dan sebab-akibat (yang diperoleh daripada komponen papan pemuka yang lain) adalah hasil daripada taburan set data anda.
* Memutuskan bahagian yang memerlukan lebih banyak data dikumpulkan untuk mengurangkan ralat yang berpunca daripada isu perwakilan, hingar label, hingar ciri, kecenderungan berat sebelah label dan faktor seumpamanya.

## Kebolehinterpretasian Model

Model pembelajaran mesin cenderung menjadi kotak hitam. Memahami ciri data utama yang mempengaruhi ramalan model boleh menjadi sukar. Penting untuk menjelaskan sebab model membuat ramalan tertentu. Contohnya, jika sistem AI meramalkan bahawa pesakit diabetes berisiko dimasukkan semula ke hospital dalam masa kurang daripada 30 hari, sistem itu seharusnya dapat memberikan data sokongan yang membawa kepada ramalannya. Petunjuk data sokongan memberikan ketelusan untuk membantu doktor atau hospital membuat keputusan yang berasaskan maklumat. Selain itu, keupayaan untuk menerangkan sebab model membuat ramalan bagi seseorang pesakit membolehkan akauntabiliti terhadap peraturan kesihatan. Apabila anda menggunakan model pembelajaran mesin dengan cara yang mempengaruhi kehidupan orang ramai, amat penting untuk memahami dan menerangkan perkara yang mempengaruhi tingkah laku model. Kebolehjelasan dan kebolehinterpretasian model membantu menjawab soalan dalam senario seperti:

* Penyahpepijatan model: Mengapakah model saya membuat kesilapan ini? Bagaimanakah saya boleh menambah baik model saya?
* Kerjasama manusia-AI: Bagaimanakah saya boleh memahami dan mempercayai keputusan model?
* Pematuhan peraturan: Adakah model saya memenuhi keperluan undang-undang?

Komponen Kepentingan Ciri pada papan pemuka RAI membantu anda menyahpepijat dan memahami secara menyeluruh cara model membuat ramalan. Komponen ini juga merupakan alat yang berguna untuk profesional pembelajaran mesin dan pembuat keputusan menerangkan serta menunjukkan bukti ciri yang mempengaruhi tingkah laku model bagi tujuan pematuhan peraturan. Seterusnya, pengguna boleh meneroka penerangan global dan setempat untuk mengesahkan ciri yang mempengaruhi ramalan model. Penerangan global menyenaraikan ciri utama yang mempengaruhi ramalan keseluruhan model. Penerangan setempat memaparkan ciri yang membawa kepada ramalan model bagi kes individu. Keupayaan untuk menilai penerangan setempat juga berguna untuk menyahpepijat atau mengaudit kes tertentu agar sebab model membuat ramalan yang tepat atau tidak tepat dapat difahami dan ditafsirkan dengan lebih baik. 

![Komponen Kepentingan Ciri pada papan pemuka RAI](../../../../translated_images/ms/9-feature-importance.cd3193b4bba3fd4b.webp)

* Penerangan global: Contohnya, ciri apakah yang mempengaruhi tingkah laku keseluruhan model kemasukan semula pesakit diabetes ke hospital?
* Penerangan setempat: Contohnya, mengapakah seorang pesakit diabetes berusia lebih 60 tahun dengan sejarah kemasukan ke hospital diramal akan atau tidak akan dimasukkan semula ke hospital dalam tempoh 30 hari?

Dalam proses penyahpepijatan yang meneliti prestasi model merentas kohort yang berbeza, Kepentingan Ciri menunjukkan tahap kesan sesuatu ciri merentas kohort. Komponen ini membantu mendedahkan anomali apabila membandingkan tahap pengaruh ciri dalam mendorong ramalan model yang salah. Komponen Kepentingan Ciri boleh menunjukkan nilai ciri yang mempengaruhi hasil model secara positif atau negatif. Contohnya, jika model membuat ramalan yang tidak tepat, komponen ini membolehkan anda menyelidik dengan lebih terperinci dan menentukan ciri atau nilai ciri yang mendorong ramalan tersebut. Tahap perincian ini bukan sahaja membantu penyahpepijatan, malah memberikan ketelusan dan akauntabiliti dalam situasi pengauditan. Akhir sekali, komponen ini boleh membantu anda mengenal pasti isu keadilan. Sebagai gambaran, jika ciri sensitif seperti etnik atau jantina sangat mempengaruhi ramalan model, hal ini mungkin menandakan kecenderungan berat sebelah kaum atau jantina dalam model.

![Kepentingan ciri](../../../../translated_images/ms/9-features-influence.3ead3d3f68a84029.webp)

Gunakan kebolehinterpretasian apabila anda perlu:

* Menentukan tahap kebolehpercayaan ramalan sistem AI anda dengan memahami ciri yang paling penting untuk ramalan tersebut.
* Mendekati penyahpepijatan model dengan memahaminya terlebih dahulu dan mengenal pasti sama ada model menggunakan ciri yang wajar atau sekadar korelasi palsu.
* Mendedahkan kemungkinan punca ketidakadilan dengan memahami sama ada model membuat ramalan berdasarkan ciri sensitif atau ciri yang berkorelasi tinggi dengannya.
* Membina kepercayaan pengguna terhadap keputusan model anda dengan menjana penerangan setempat untuk menggambarkan hasilnya.
* Melengkapkan audit peraturan sistem AI untuk mengesahkan model dan memantau kesan keputusan model terhadap manusia.

## Kesimpulan

Semua komponen papan pemuka RAI ialah alat praktikal untuk membantu anda membina model pembelajaran mesin yang kurang memudaratkan dan lebih dipercayai oleh masyarakat. Komponen ini meningkatkan usaha mencegah ancaman terhadap hak asasi manusia; diskriminasi atau pengecualian kumpulan tertentu daripada peluang hidup; serta risiko kecederaan fizikal atau psikologi. Komponen ini juga membantu membina kepercayaan terhadap keputusan model anda dengan menjana penerangan setempat untuk menggambarkan hasilnya. Beberapa kemungkinan kemudaratan boleh dikelaskan seperti berikut:

- **Peruntukan**, jika, contohnya, satu jantina atau etnik diutamakan berbanding yang lain.
- **Kualiti perkhidmatan**. Jika anda melatih data untuk satu senario tertentu sahaja sedangkan realitinya jauh lebih rumit, perkhidmatan yang dihasilkan akan berprestasi rendah.
- **Stereotaip**. Mengaitkan sesuatu kumpulan dengan sifat yang telah ditetapkan terlebih dahulu.
- **Penghinaan**. Mengkritik dan melabel sesuatu atau seseorang secara tidak adil.
- **Perwakilan berlebihan atau kurang**. Maksudnya, sesuatu kumpulan tertentu tidak kelihatan dalam profesion tertentu, dan mana-mana perkhidmatan atau fungsi yang terus mempromosikan keadaan itu menyumbang kepada kemudaratan.

### Papan pemuka RAI Azure
 
[Papan pemuka RAI Azure](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) dibina berdasarkan alat sumber terbuka yang dibangunkan oleh institusi akademik dan organisasi terkemuka, termasuk Microsoft, yang membantu saintis data dan pembangun AI memahami tingkah laku model dengan lebih baik serta menemukan dan mengurangkan isu yang tidak diingini daripada model AI.

- Ketahui cara menggunakan komponen yang berbeza dengan menyemak [dokumentasi](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Lihat beberapa [buku nota contoh papan pemuka RAI](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) untuk menyahpepijat lebih banyak senario AI yang bertanggungjawab dalam Azure Machine Learning. 
  
---
## 🚀 Cabaran 
 
Untuk mengelakkan bias statistik atau data daripada diperkenalkan sejak awal, kita harus: 

- mempunyai kepelbagaian latar belakang dan perspektif dalam kalangan mereka yang mengusahakan sistem 
- melabur dalam set data yang mencerminkan kepelbagaian masyarakat kita 
- membangunkan kaedah yang lebih baik untuk mengesan dan membetulkan bias apabila ia berlaku 

Fikirkan senario kehidupan sebenar yang menunjukkan ketidakadilan dalam pembinaan dan penggunaan model. Apakah lagi yang perlu kita pertimbangkan? 

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/)
## Ulasan & Kajian Kendiri 
 
Dalam pelajaran ini, anda telah mempelajari beberapa alat praktikal untuk menerapkan AI yang bertanggungjawab dalam pembelajaran mesin.  

Tonton bengkel ini untuk mendalami topik-topik tersebut: 

- Papan Pemuka AI Bertanggungjawab: Satu pusat sehenti untuk melaksanakan RAI dalam amalan oleh Besmira Nushi dan Mehrnoosh Sameki

[![Papan Pemuka AI Bertanggungjawab: Satu pusat sehenti untuk melaksanakan RAI dalam amalan](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Klik imej di atas untuk menonton video: Papan Pemuka AI Bertanggungjawab: Satu pusat sehenti untuk melaksanakan RAI dalam amalan oleh Besmira Nushi dan Mehrnoosh Sameki
 
Rujuk bahan berikut untuk mengetahui lebih lanjut tentang AI yang bertanggungjawab dan cara membina model yang lebih boleh dipercayai: 

- Alat papan pemuka RAI Microsoft untuk menyahpepijat model ML: [Sumber alat AI Bertanggungjawab](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Terokai kit alat AI Bertanggungjawab: [Github](https://github.com/microsoft/responsible-ai-toolbox)

- Pusat sumber RAI Microsoft: [Sumber AI Bertanggungjawab – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Kumpulan penyelidikan FATE Microsoft: [FATE: Keadilan, Kebertanggungjawaban, Ketelusan dan Etika dalam AI - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Tugasan

[Terokai papan pemuka RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->