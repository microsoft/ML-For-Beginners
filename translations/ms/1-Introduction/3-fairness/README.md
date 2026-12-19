# Membina penyelesaian Pembelajaran Mesin dengan AI yang bertanggungjawab
 
![Ringkasan AI bertanggungjawab dalam Pembelajaran Mesin dalam bentuk nota lakaran](../../../../translated_images/ms/ml-fairness.ef296ebec6afc98a.webp)
> Nota lakaran oleh [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kuiz prakuliah](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Pengenalan

Dalam kurikulum ini, anda akan mula meneroka cara pembelajaran mesin memberi dan boleh memberi kesan kepada kehidupan seharian kita. Pada masa ini pun, sistem dan model terlibat dalam tugasan membuat keputusan harian seperti diagnosis penjagaan kesihatan, kelulusan pinjaman atau pengesanan penipuan. Oleh itu, penting untuk model ini berfungsi dengan baik bagi menghasilkan keputusan yang boleh dipercayai. Seperti mana-mana aplikasi perisian, sistem AI mungkin tidak memenuhi jangkaan atau menghasilkan keputusan yang tidak diingini. Itulah sebabnya kita perlu memahami dan menerangkan tingkah laku model AI. 

Bayangkan perkara yang mungkin berlaku apabila data yang anda gunakan untuk membina model ini tidak merangkumi demografi tertentu, seperti kaum, jantina, pandangan politik atau agama, atau mewakili demografi tersebut secara tidak seimbang. Bagaimana pula jika output model ditafsirkan sehingga memihak kepada demografi tertentu? Apakah akibatnya terhadap aplikasi itu? Selain itu, apakah yang berlaku apabila model menghasilkan keputusan buruk yang memudaratkan orang ramai? Siapakah yang bertanggungjawab terhadap tingkah laku sistem AI? Inilah antara soalan yang akan kita terokai dalam kurikulum ini. 

Dalam pelajaran ini, anda akan: 

- Meningkatkan kesedaran tentang kepentingan keadilan dalam pembelajaran mesin dan kemudaratan berkaitan keadilan.
- Membiasakan diri dengan amalan meneroka pencilan dan senario luar biasa bagi memastikan kebolehpercayaan dan keselamatan
- Memahami keperluan untuk memperkasakan semua orang dengan mereka bentuk sistem inklusif
- Meneroka betapa pentingnya melindungi privasi dan keselamatan data serta orang ramai
- Melihat kepentingan pendekatan kotak kaca untuk menerangkan tingkah laku model AI
- Menyedari bahawa akauntabiliti penting untuk membina kepercayaan terhadap sistem AI

## Prasyarat

Sebagai prasyarat, sila ikuti Laluan Pembelajaran "Prinsip AI Bertanggungjawab" dan tonton video di bawah tentang topik ini:

Ketahui lebih lanjut tentang AI Bertanggungjawab dengan mengikuti [Laluan Pembelajaran](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Pendekatan Microsoft terhadap AI Bertanggungjawab](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Klik imej di atas untuk menonton video: Pendekatan Microsoft terhadap AI Bertanggungjawab

## Keadilan

Sistem AI harus melayan semua orang dengan adil dan mengelakkan kesan yang berbeza terhadap kumpulan orang yang serupa. Contohnya, apabila sistem AI memberikan panduan tentang rawatan perubatan, permohonan pinjaman atau pekerjaan, sistem tersebut harus memberikan saranan yang sama kepada semua orang yang mempunyai simptom, keadaan kewangan atau kelayakan profesional yang serupa. Setiap daripada kita membawa bias yang diwarisi dan mempengaruhi keputusan serta tindakan kita. Bias ini boleh terserlah dalam data yang kita gunakan untuk melatih sistem AI. Manipulasi sebegini kadangkala berlaku tanpa disengajakan. Selalunya sukar untuk menyedari bahawa kita sedang memperkenalkan bias ke dalam data. 

**“Ketidakadilan”** merangkumi kesan negatif atau “kemudaratan” terhadap sekumpulan orang, seperti kumpulan yang ditakrifkan berdasarkan kaum, jantina, umur atau status ketidakupayaan. Kemudaratan utama yang berkaitan dengan keadilan boleh dikelaskan sebagai: 

- **Peruntukan**, contohnya, jika satu jantina atau etnik diberi keutamaan berbanding yang lain.
- **Kualiti perkhidmatan**. Jika anda melatih data untuk satu senario tertentu sahaja sedangkan realitinya jauh lebih kompleks, perkhidmatan yang dihasilkan akan berprestasi rendah. Contohnya, dispenser sabun tangan yang nampaknya tidak dapat mengesan orang berkulit gelap. [Rujukan](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Pencelaan**. Mengkritik dan melabel sesuatu atau seseorang secara tidak adil. Contohnya, teknologi pelabelan imej pernah terkenal kerana tersalah melabel imej orang berkulit gelap sebagai gorila.
- **Perwakilan berlebihan atau kurang**. Maksudnya, kumpulan tertentu tidak dilihat dalam profesion tertentu, dan mana-mana perkhidmatan atau fungsi yang terus menggalakkan keadaan itu menyumbang kepada kemudaratan.
- **Stereotaip**. Mengaitkan sesuatu kumpulan dengan sifat yang telah ditetapkan. Contohnya, sistem terjemahan bahasa antara bahasa Inggeris dengan bahasa Turki mungkin tidak tepat disebabkan perkataan yang dikaitkan dengan stereotaip jantina.

![terjemahan ke bahasa Turki](../../../../translated_images/ms/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> terjemahan ke bahasa Turki

![terjemahan semula ke bahasa Inggeris](../../../../translated_images/ms/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> terjemahan semula ke bahasa Inggeris

Semasa mereka bentuk dan menguji sistem AI, kita perlu memastikan AI itu adil dan tidak diprogramkan untuk membuat keputusan berat sebelah atau diskriminasi, yang juga dilarang bagi manusia. Memastikan keadilan dalam AI dan pembelajaran mesin kekal sebagai cabaran sosioteknikal yang kompleks. 

### Kebolehpercayaan dan keselamatan

Untuk membina kepercayaan, sistem AI perlu boleh dipercayai, selamat dan konsisten dalam keadaan biasa mahupun tidak dijangka. Penting untuk mengetahui tingkah laku sistem AI dalam pelbagai situasi, terutamanya apabila berdepan pencilan. Semasa membina penyelesaian AI, kita perlu memberikan tumpuan yang besar kepada cara mengendalikan pelbagai keadaan yang mungkin dihadapi oleh penyelesaian AI tersebut. Contohnya, kereta pandu sendiri perlu mengutamakan keselamatan orang ramai. Oleh itu, AI yang menggerakkan kereta itu perlu mengambil kira semua senario yang mungkin dihadapi, seperti waktu malam, ribut petir atau ribut salji, kanak-kanak yang berlari melintas jalan, haiwan peliharaan, kerja pembinaan jalan dan sebagainya. Keupayaan sistem AI mengendalikan pelbagai keadaan dengan boleh dipercayai dan selamat mencerminkan sejauh mana saintis data atau pembangun AI menjangkakan keadaan tersebut semasa mereka bentuk atau menguji sistem.  

> [🎥 Klik di sini untuk menonton video: Kebolehpercayaan dan keselamatan dalam AI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Keterangkuman

Sistem AI harus direka bentuk untuk melibatkan dan memperkasakan semua orang. Semasa mereka bentuk dan melaksanakan sistem AI, saintis data dan pembangun AI mengenal pasti serta menangani halangan berpotensi dalam sistem yang mungkin secara tidak sengaja mengecualikan orang. Contohnya, terdapat 1 bilion orang kurang upaya di seluruh dunia. Dengan kemajuan AI, mereka boleh mengakses pelbagai maklumat dan peluang dengan lebih mudah dalam kehidupan seharian. Dengan menangani halangan ini, kita mewujudkan peluang untuk berinovasi dan membangunkan produk AI dengan pengalaman lebih baik yang memberi manfaat kepada semua orang. 

> [🎥 Klik di sini untuk menonton video: Keterangkuman dalam AI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Keselamatan dan privasi 

Sistem AI harus selamat dan menghormati privasi orang ramai. Orang ramai kurang mempercayai sistem yang membahayakan privasi, maklumat atau nyawa mereka. Semasa melatih model pembelajaran mesin, kita bergantung pada data untuk menghasilkan keputusan terbaik. Dalam proses ini, asal usul dan integriti data perlu dipertimbangkan. Contohnya, adakah data itu diserahkan oleh pengguna atau tersedia secara umum? Seterusnya, semasa mengendalikan data, penting untuk membangunkan sistem AI yang dapat melindungi maklumat sulit dan menahan serangan. Apabila AI semakin meluas digunakan, perlindungan privasi serta keselamatan maklumat peribadi dan perniagaan yang penting menjadi semakin kritikal dan kompleks. Isu privasi dan keselamatan data memerlukan perhatian yang khusus dalam AI kerana akses kepada data penting agar sistem AI dapat membuat ramalan dan keputusan yang tepat serta bermaklumat tentang orang ramai. 

> [🎥 Klik di sini untuk menonton video: Keselamatan dalam AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Sebagai sebuah industri, kita telah mencapai kemajuan yang ketara dalam privasi dan keselamatan, yang banyak didorong oleh peraturan seperti GDPR (Peraturan Perlindungan Data Umum). 
- Namun begitu, dengan sistem AI kita perlu mengakui wujudnya ketegangan antara keperluan untuk mendapatkan lebih banyak data peribadi demi menjadikan sistem lebih peribadi dan berkesan dengan privasi. 
- Seperti yang berlaku ketika komputer bersambung dengan internet mula diperkenalkan, kita juga menyaksikan peningkatan besar dalam bilangan isu keselamatan yang berkaitan dengan AI. 
- Pada masa yang sama, kita melihat AI digunakan untuk meningkatkan keselamatan. Contohnya, kebanyakan pengimbas antivirus moden kini menggunakan heuristik AI. 
- Kita perlu memastikan proses Sains Data kita diselaraskan secara harmoni dengan amalan privasi dan keselamatan terkini. 


### Ketelusan
Sistem AI harus mudah difahami. Bahagian penting dalam ketelusan ialah menerangkan tingkah laku sistem AI dan komponennya. Untuk meningkatkan pemahaman tentang sistem AI, pihak berkepentingan perlu memahami cara dan sebab sistem itu berfungsi supaya mereka dapat mengenal pasti kemungkinan isu prestasi, kebimbangan keselamatan dan privasi, bias, amalan pengecualian atau hasil yang tidak diingini. Kami juga percaya bahawa pengguna sistem AI harus berterus terang dan memberikan maklumat yang jelas tentang masa, sebab dan cara mereka memilih untuk menggunakannya, serta batasan sistem yang digunakan. Contohnya, jika bank menggunakan sistem AI untuk membantu membuat keputusan pemberian pinjaman kepada pengguna, penting untuk meneliti hasilnya dan memahami data yang mempengaruhi saranan sistem tersebut. Kerajaan mula mengawal selia AI merentas industri, jadi saintis data dan organisasi mesti menjelaskan sama ada sistem AI memenuhi keperluan kawal selia, terutamanya apabila hasilnya tidak diingini. 

> [🎥 Klik di sini untuk menonton video: Ketelusan dalam AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Oleh sebab sistem AI begitu kompleks, sukar untuk memahami cara sistem itu berfungsi dan mentafsir hasilnya. 
- Kekurangan pemahaman ini mempengaruhi cara sistem tersebut diurus, dioperasikan dan didokumenkan. 
- Lebih penting lagi, kekurangan pemahaman ini mempengaruhi keputusan yang dibuat berdasarkan hasil yang dihasilkan oleh sistem tersebut. 

### Akauntabiliti 
 
Pihak yang mereka bentuk dan menggunakan sistem AI mesti bertanggungjawab terhadap cara sistem mereka beroperasi. Keperluan akauntabiliti amat penting bagi teknologi yang digunakan dalam situasi sensitif seperti pengecaman wajah. Baru-baru ini, permintaan terhadap teknologi pengecaman wajah semakin meningkat, terutamanya daripada organisasi penguatkuasaan undang-undang yang melihat potensi teknologi ini untuk kegunaan seperti mencari kanak-kanak yang hilang. Namun, teknologi ini berpotensi digunakan oleh kerajaan untuk membahayakan kebebasan asasi rakyatnya, contohnya dengan membolehkan pengawasan berterusan terhadap individu tertentu. Oleh itu, saintis data dan organisasi perlu bertanggungjawab terhadap kesan sistem AI mereka terhadap individu atau masyarakat.

[![Penyelidik AI Terkemuka Memberi Amaran tentang Pengawasan Besar-besaran melalui Pengecaman Wajah](../../../../translated_images/ms/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Klik imej di atas untuk menonton video: Amaran tentang Pengawasan Besar-besaran melalui Pengecaman Wajah 

Akhir sekali, antara persoalan terbesar bagi generasi kita—generasi pertama yang membawa AI ke dalam masyarakat—ialah cara memastikan komputer terus bertanggungjawab kepada manusia dan cara memastikan mereka yang mereka bentuk komputer bertanggungjawab kepada orang lain.

## Penilaian impak 

Sebelum melatih model pembelajaran mesin, penting untuk menjalankan penilaian impak bagi memahami tujuan sistem AI; kegunaan yang dimaksudkan; tempat sistem itu akan digunakan; dan pihak yang akan berinteraksi dengannya. Perkara ini berguna untuk membantu penilai(atau) penguji yang menilai sistem memahami faktor yang perlu dipertimbangkan semasa mengenal pasti potensi risiko dan kesan yang dijangkakan.

Berikut ialah bidang yang perlu ditumpukan semasa menjalankan penilaian impak:

* **Kesan buruk terhadap individu**.  Kesedaran tentang sebarang sekatan atau keperluan, penggunaan yang tidak disokong atau batasan diketahui yang menjejaskan prestasi sistem amat penting bagi memastikan sistem itu tidak digunakan dengan cara yang boleh memudaratkan individu.
* **Keperluan data**.  Memahami cara dan tempat sistem akan menggunakan data membolehkan penilai meneliti sebarang keperluan data yang perlu anda ambil kira (cth., peraturan data GDPR atau HIPAA). Selain itu, teliti sama ada sumber atau jumlah data mencukupi untuk latihan.
* **Ringkasan impak**.  Kumpulkan senarai potensi kemudaratan yang mungkin timbul daripada penggunaan sistem. Sepanjang kitar hayat ML, semak sama ada isu yang dikenal pasti telah dikurangkan atau ditangani.
* **Matlamat yang berkenaan** bagi setiap satu daripada enam prinsip teras. Nilai sama ada matlamat setiap prinsip telah dicapai dan sama ada terdapat jurang.


## Penyahpepijatan dengan AI bertanggungjawab  

Seperti penyahpepijatan aplikasi perisian, penyahpepijatan sistem AI ialah proses yang perlu dilakukan untuk mengenal pasti dan menyelesaikan isu dalam sistem. Terdapat banyak faktor yang boleh menyebabkan model tidak berprestasi seperti yang dijangkakan atau tidak beroperasi secara bertanggungjawab. Kebanyakan metrik prestasi model tradisional ialah agregat kuantitatif prestasi model, yang tidak mencukupi untuk menganalisis cara model melanggar prinsip AI bertanggungjawab. Selain itu, model pembelajaran mesin ialah kotak hitam yang menyukarkan kita memahami perkara yang mendorong hasilnya atau memberikan penjelasan apabila model melakukan kesilapan. Kemudian dalam kursus ini, kita akan mempelajari cara menggunakan papan pemuka AI Bertanggungjawab untuk membantu menyahpepijat sistem AI. Papan pemuka ini menyediakan alat menyeluruh untuk saintis data dan pembangun AI melaksanakan:

* **Analisis ralat**.  Mengenal pasti taburan ralat model yang boleh menjejaskan keadilan atau kebolehpercayaan sistem.
* **Gambaran keseluruhan model**. Menemui jurang prestasi model merentas kelompok data.
* **Analisis data**.  Memahami taburan data dan mengenal pasti sebarang potensi bias dalam data yang boleh menyebabkan isu keadilan, keterangkuman dan kebolehpercayaan.
* **Kebolehjelasan model**. Memahami perkara yang mempengaruhi ramalan model. Ini membantu menerangkan tingkah laku model, yang penting untuk ketelusan dan akauntabiliti.


## 🚀 Cabaran 
 
Untuk mengelakkan kemudaratan daripada berlaku sejak awal, kita harus: 

- memastikan orang yang mengusahakan sistem mempunyai latar belakang dan perspektif yang pelbagai 
- melabur dalam set data yang mencerminkan kepelbagaian masyarakat kita 
- membangunkan kaedah yang lebih baik sepanjang kitar hayat pembelajaran mesin untuk mengesan dan membetulkan AI yang tidak bertanggungjawab apabila perkara itu berlaku 

Fikirkan senario kehidupan sebenar yang menunjukkan ketidakbolehpercayaan model semasa pembinaan dan penggunaan model. Apakah lagi yang patut kita pertimbangkan? 

## [Kuiz pascakuliahan](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Ulasan dan Pembelajaran Kendiri 
 
Dalam pelajaran ini, anda telah mempelajari beberapa asas konsep keadilan dan ketidakadilan dalam pembelajaran mesin.  
 
Tonton bengkel ini untuk mendalami topik tersebut: 

- Usaha mencapai AI bertanggungjawab: Menerapkan prinsip dalam amalan oleh Besmira Nushi, Mehrnoosh Sameki dan Amit Sharma

[![Responsible AI Toolbox: Rangka kerja sumber terbuka untuk membina AI yang bertanggungjawab](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Klik imej di atas untuk menonton video: RAI Toolbox: Rangka kerja sumber terbuka untuk membina AI yang bertanggungjawab oleh Besmira Nushi, Mehrnoosh Sameki dan Amit Sharma

Baca juga: 

- Pusat sumber RAI Microsoft: [Sumber AI yang Bertanggungjawab – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Kumpulan penyelidikan FATE Microsoft: [FATE: Keadilan, Akauntabiliti, Ketelusan dan Etika dalam AI - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Repositori GitHub Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Baca tentang alatan Azure Machine Learning untuk memastikan keadilan:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Tugasan

[Terokai RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->