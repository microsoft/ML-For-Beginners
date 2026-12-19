# สร้างเว็บแอปเพื่อใช้งานโมเดล ML ของคุณ

ในส่วนนี้ของหลักสูตร คุณจะได้รู้จักหัวข้อ ML เชิงประยุกต์ ได้แก่ วิธีบันทึกโมเดล Scikit-learn เป็นไฟล์ที่นำไปใช้ทำนายผลในเว็บแอปได้ เมื่อบันทึกโมเดลแล้ว คุณจะได้เรียนรู้วิธีนำไปใช้ในเว็บแอปที่สร้างด้วย Flask ก่อนอื่น คุณจะสร้างโมเดลโดยใช้ข้อมูลเกี่ยวกับการพบเห็น UFO! จากนั้น คุณจะสร้างเว็บแอปที่ให้คุณป้อนจำนวนวินาที พร้อมค่าละติจูดและลองจิจูด เพื่อทำนายว่าประเทศใดรายงานการพบเห็น UFO

![ที่จอด UFO](../../../translated_images/th/ufo.9e787f5161da9d4d.webp)

ภาพถ่ายโดย <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> บน <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## บทเรียน

1. [สร้างเว็บแอป](1-Web-App/README.md)

## เครดิต

“สร้างเว็บแอป” เขียนขึ้นด้วย ♥️ โดย [Jen Looper](https://twitter.com/jenlooper).

♥️ แบบทดสอบเขียนขึ้นโดย Rohan Raj

ชุดข้อมูลนี้ประกอบด้วยรายงานการพบเห็น UFO ที่ส่งไปยังศูนย์รายงาน UFO แห่งชาติ (NUFORC). เดิมเผยแพร่บน [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (สำเนาที่เก็บถาวร)และคลังเก็บนี้มีไฟล์ดังกล่าวในชื่อ [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

สถาปัตยกรรมของเว็บแอปได้รับข้อเสนอแนะบางส่วนจาก [ผลงานของ Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ปฏิเสธความรับผิดชอบ**:
เอกสารนี้ได้รับการแปลโดยใช้บริการแปลภาษา AI [Co-op Translator](https://github.com/Azure/co-op-translator) ขณะที่เราพยายามให้ความถูกต้อง โปรดทราบว่าการแปลโดยอัตโนมัติอาจมีข้อผิดพลาดหรือความไม่ถูกต้อง เอกสารต้นฉบับในภาษาต้นทางควรถูกพิจารณาเป็นแหล่งข้อมูลที่เชื่อถือได้ สำหรับข้อมูลที่สำคัญ แนะนำให้ใช้การแปลโดยมนุษย์มืออาชีพ เราไม่รับผิดชอบต่อความเข้าใจผิดหรือการตีความที่ผิดพลาดที่เกิดขึ้นจากการใช้การแปลนี้
<!-- CO-OP TRANSLATOR DISCLAIMER END -->