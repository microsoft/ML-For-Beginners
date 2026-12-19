# โมเดลการจัดกลุ่มสำหรับแมชชีนเลิร์นนิง

การจัดกลุ่มเป็นงานด้านแมชชีนเลิร์นนิงที่มุ่งค้นหาวัตถุที่มีลักษณะคล้ายกัน แล้วจัดวัตถุเหล่านั้นเป็นกลุ่มที่เรียกว่าคลัสเตอร์ สิ่งที่ทำให้การจัดกลุ่มแตกต่างจากแนวทางอื่นในแมชชีนเลิร์นนิงคือกระบวนการเกิดขึ้นโดยอัตโนมัติ กล่าวได้ว่าเป็นสิ่งที่ตรงกันข้ามกับการเรียนรู้แบบมีผู้สอน

## หัวข้อระดับภูมิภาค: โมเดลการจัดกลุ่มสำหรับรสนิยมทางดนตรีของผู้ฟังชาวไนจีเรีย 🎧

ผู้ฟังชาวไนจีเรียมีความหลากหลายและมีรสนิยมทางดนตรีหลากหลาย โดยใช้ข้อมูลที่ดึงมาจาก Spotify (ซึ่งได้รับแรงบันดาลใจจาก [บทความนี้](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), มาดูกันว่าเพลงใดได้รับความนิยมในไนจีเรีย ชุดข้อมูลนี้ประกอบด้วยข้อมูลเกี่ยวกับคะแนน 'danceability' ระดับ 'acousticness' ความดัง 'speechiness' ความนิยม และพลังงานของเพลงต่าง ๆ การค้นหารูปแบบจากข้อมูลนี้น่าจะน่าสนใจ!

![เครื่องเล่นแผ่นเสียง](../../../translated_images/th/turntable.f2b86b13c53302dc.webp)

> ภาพถ่ายโดย <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> บน <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
ในบทเรียนชุดนี้ คุณจะได้เรียนรู้วิธีใหม่ ๆ ในการวิเคราะห์ข้อมูลโดยใช้เทคนิคการจัดกลุ่ม การจัดกลุ่มมีประโยชน์อย่างยิ่งเมื่อชุดข้อมูลของคุณไม่มีป้ายกำกับ หากมีป้ายกำกับ เทคนิคการจำแนกประเภท เช่นที่คุณได้เรียนรู้ในบทเรียนก่อนหน้า อาจมีประโยชน์มากกว่า แต่เมื่อคุณต้องการจัดกลุ่มข้อมูลที่ไม่มีป้ายกำกับ การจัดกลุ่มก็เป็นวิธีที่ยอดเยี่ยมในการค้นหารูปแบบ

> มีเครื่องมือแบบเขียนโค้ดน้อยที่มีประโยชน์ ซึ่งช่วยให้คุณเรียนรู้การทำงานกับโมเดลการจัดกลุ่มได้ ลองใช้ [Azure ML สำหรับงานนี้](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## บทเรียน

1. [บทนำสู่การจัดกลุ่ม](1-Visualize/README.md)
2. [การจัดกลุ่ม K-Means](2-K-Means/README.md)

## เครดิต

บทเรียนเหล่านี้เขียนขึ้นพร้อมเสียงเพลง 🎶 โดย [Jen Looper](https://www.twitter.com/jenlooper) และได้รับการตรวจทานอย่างเป็นประโยชน์โดย [Rishit Dagli](https://twitter.com/rishit_dagli) และ [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

ชุดข้อมูล [เพลงไนจีเรีย](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) ได้มาจาก Kaggle โดยรวบรวมข้อมูลจาก Spotify

ตัวอย่าง K-Means ที่มีประโยชน์ซึ่งช่วยในการสร้างบทเรียนนี้ ได้แก่ [การสำรวจ iris นี้](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), รวมถึง [สมุดบันทึกเบื้องต้นนี้](https://www.kaggle.com/prashant111/k-means-clustering-with-python), และตัวอย่าง NGO สมมติจากผู้ใช้ Kaggle ชื่อ ankandash ซึ่งไม่มีให้ใช้งานแล้ว

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ปฏิเสธความรับผิดชอบ**:
เอกสารนี้ได้รับการแปลโดยใช้บริการแปลภาษา AI [Co-op Translator](https://github.com/Azure/co-op-translator) ขณะที่เราพยายามให้ความถูกต้อง โปรดทราบว่าการแปลโดยอัตโนมัติอาจมีข้อผิดพลาดหรือความไม่ถูกต้อง เอกสารต้นฉบับในภาษาต้นทางควรถูกพิจารณาเป็นแหล่งข้อมูลที่เชื่อถือได้ สำหรับข้อมูลที่สำคัญ แนะนำให้ใช้การแปลโดยมนุษย์มืออาชีพ เราไม่รับผิดชอบต่อความเข้าใจผิดหรือการตีความที่ผิดพลาดที่เกิดขึ้นจากการใช้การแปลนี้
<!-- CO-OP TRANSLATOR DISCLAIMER END -->