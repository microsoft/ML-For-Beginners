# โมเดลการถดถอยสำหรับแมชชีนเลิร์นนิง
## หัวข้อประจำภูมิภาค: โมเดลการถดถอยสำหรับราคาฟักทองในอเมริกาเหนือ 🎃

ในอเมริกาเหนือ ผู้คนนิยมแกะสลักฟักทองเป็นใบหน้าชวนขนลุกในวันฮาโลวีน มาค้นพบเรื่องราวเพิ่มเติมเกี่ยวกับผักที่น่าทึ่งชนิดนี้กัน!

![โคมไฟฟักทองแกะสลัก](../../../translated_images/th/jack-o-lanterns.181c661a9212457d.webp)
> ภาพถ่ายโดย <a href="https://unsplash.com/@teutschmann?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Beth Teutschmann</a> บน <a href="https://unsplash.com/s/photos/jack-o-lanterns?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
## สิ่งที่คุณจะได้เรียนรู้

[![บทนำสู่การถดถอย](https://img.youtube.com/vi/5QnJtDad4iQ/0.jpg)](https://youtu.be/5QnJtDad4iQ "Regression Introduction video - Click to Watch!")
> 🎥 คลิกภาพด้านบนเพื่อชมวิดีโอแนะนำบทเรียนนี้แบบสั้น ๆ

บทเรียนในส่วนนี้ครอบคลุมประเภทต่าง ๆ ของการถดถอยในบริบทของแมชชีนเลิร์นนิง โมเดลการถดถอยช่วยระบุ _ความสัมพันธ์_ ระหว่างตัวแปร โมเดลประเภทนี้สามารถทำนายค่า เช่น ความยาว อุณหภูมิ หรืออายุ และค้นพบความสัมพันธ์ระหว่างตัวแปรขณะวิเคราะห์จุดข้อมูล

ในชุดบทเรียนนี้ คุณจะได้เรียนรู้ความแตกต่างระหว่างการถดถอยเชิงเส้นกับการถดถอยโลจิสติก และเวลาที่ควรเลือกใช้แบบใดแบบหนึ่งมากกว่าอีกแบบ

[![แมชชีนเลิร์นนิงสำหรับผู้เริ่มต้น - บทนำสู่โมเดลการถดถอยสำหรับแมชชีนเลิร์นนิง](https://img.youtube.com/vi/XA3OaoW86R8/0.jpg)](https://youtu.be/XA3OaoW86R8 "ML for beginners - Introduction to Regression models for Machine Learning")

> 🎥 คลิกภาพด้านบนเพื่อชมวิดีโอสั้น ๆ แนะนำโมเดลการถดถอย

ในชุดบทเรียนนี้ คุณจะได้เตรียมพร้อมสำหรับเริ่มทำงานด้านแมชชีนเลิร์นนิง ซึ่งรวมถึงการกำหนดค่า Visual Studio Code เพื่อจัดการโน้ตบุ๊ก ซึ่งเป็นสภาพแวดล้อมที่นักวิทยาศาสตร์ข้อมูลใช้กันทั่วไป คุณจะได้รู้จัก Scikit-learn ซึ่งเป็นไลบรารีสำหรับแมชชีนเลิร์นนิง และสร้างโมเดลแรกของคุณ โดยเน้นที่โมเดลการถดถอยในบทนี้

> มีเครื่องมือแบบ low-code ที่เป็นประโยชน์ ซึ่งช่วยให้คุณเรียนรู้การทำงานกับโมเดลการถดถอยได้ ลองใช้ [Azure ML สำหรับงานนี้](https://docs.microsoft.com/learn/modules/create-regression-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

### บทเรียน

1. [เครื่องมือที่ใช้](1-Tools/README.md)
2. [การจัดการข้อมูล](2-Data/README.md)
3. [การถดถอยเชิงเส้นและพหุนาม](3-Linear/README.md)
4. [การถดถอยโลจิสติก](4-Logistic/README.md)

---
### กิตติกรรมประกาศ

"แมชชีนเลิร์นนิงด้วยการถดถอย" เขียนขึ้นด้วย ♥️ โดย [Jen Looper](https://twitter.com/jenlooper)

♥️ ผู้ร่วมจัดทำแบบทดสอบ ได้แก่: [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan) และ [Ornella Altunyan](https://twitter.com/ornelladotcom)

ชุดข้อมูลฟักทองนำเสนอโดย [โปรเจกต์นี้บน Kaggle](https://www.kaggle.com/usda/a-year-of-pumpkin-prices) และข้อมูลมาจาก [รายงานมาตรฐานตลาดสินค้าเกษตรเฉพาะทาง](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) เผยแพร่โดยกระทรวงเกษตรแห่งสหรัฐอเมริกา เราเพิ่มจุดข้อมูลบางส่วนตามสีของแต่ละสายพันธุ์เพื่อปรับการกระจายให้เป็นปกติ ข้อมูลนี้เป็นสาธารณสมบัติ

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ปฏิเสธความรับผิดชอบ**:
เอกสารนี้ได้รับการแปลโดยใช้บริการแปลภาษา AI [Co-op Translator](https://github.com/Azure/co-op-translator) ขณะที่เราพยายามให้ความถูกต้อง โปรดทราบว่าการแปลโดยอัตโนมัติอาจมีข้อผิดพลาดหรือความไม่ถูกต้อง เอกสารต้นฉบับในภาษาต้นทางควรถูกพิจารณาเป็นแหล่งข้อมูลที่เชื่อถือได้ สำหรับข้อมูลที่สำคัญ แนะนำให้ใช้การแปลโดยมนุษย์มืออาชีพ เราไม่รับผิดชอบต่อความเข้าใจผิดหรือการตีความที่ผิดพลาดที่เกิดขึ้นจากการใช้การแปลนี้
<!-- CO-OP TRANSLATOR DISCLAIMER END -->