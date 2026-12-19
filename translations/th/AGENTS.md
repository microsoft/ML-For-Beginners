# AGENTS.md

คำแนะนำสำหรับเอเจนต์เขียนโค้ดที่ทำงานใน **Machine Learning for Beginners**. สำหรับบทนำสำหรับผู้อ่าน โปรดอ่าน [README.md](README.md)กฎสำหรับผู้ร่วมโครงการอยู่ใน [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) และ [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## ห้ามแก้ไขไฟล์แปล

`translations/`, `translated_images/` และโฟลเดอร์ย่อยใด ๆ ที่ชื่อ `translations` หรือ `translated_images` จะถูกสร้างโดย Co-op Translator โดยอัตโนมัติ

- ห้ามแก้ไข ตรวจรูปแบบ เรียกใช้ ตรวจสอบความถูกต้อง ตรวจลิงก์ เปลี่ยนชื่อ ย้าย หรือลบไฟล์ในเส้นทางเหล่านี้
- ห้ามแปลเนื้อหาด้วยตนเอง แก้ไขเฉพาะต้นฉบับภาษาอังกฤษเท่านั้น แล้วไปป์ไลน์การแปลจะนำไปประมวลผล
- อย่าใส่เส้นทางเหล่านี้ในสคริปต์ การค้นหา ตัวกรองเส้นทางเวิร์กโฟลว์ หรือรายงานที่คุณเพิ่ม
- หาก pull request แก้ไขไฟล์แปลด้วยตนเอง ให้ขอให้ผู้ส่งนำการแก้ไขดังกล่าวออก
- กฎนี้ยังใช้กับโฟลเดอร์ย่อยที่แอปพลิเคชันใช้ด้วย รวมถึง `quiz-app/src/assets/translations/`ห้ามตรวจสอบหรือเรียกใช้คำสั่งที่อ่านไฟล์ในโฟลเดอร์เหล่านี้ ให้ถือว่าไม่สามารถเข้าถึงได้ และแจ้งเมื่อข้อจำกัดนี้ทำให้ไม่สามารถดำเนินการตรวจสอบที่ร้องขอได้

## ภาพรวมโครงการ

หลักสูตรแมชชีนเลิร์นนิงคลาสสิกฟรีสำหรับผู้เริ่มต้น ระยะเวลา 12 สัปดาห์ มี 26 บทเรียน แต่ละบทเรียนใช้ข้อมูลจริงจากวัฒนธรรมทั่วโลก ดังนั้นโปรดคงธีม “เดินทางรอบโลก” ลำดับบทเรียน และน้ำเสียงที่เป็นมิตรไว้

| โฟลเดอร์ | หัวข้อ |
| --- | --- |
| `1-Introduction/` | พื้นฐาน ML ประวัติศาสตร์ ความเป็นธรรม เทคนิค |
| `2-Regression/` | การถดถอยด้วย Python และ R |
| `3-Web-App/` | แอป Flask ที่ให้บริการโมเดลที่บันทึกเป็น pickle |
| `4-Classification/` | ตัวจำแนก รวมถึงแอป ONNX ใน `4-Applied/` |
| `5-Clustering/` | การจัดกลุ่ม |
| `6-NLP/` | การประมวลผลภาษาธรรมชาติ |
| `7-TimeSeries/` | การพยากรณ์ด้วย ARIMA และ SVR |
| `8-Reinforcement/` | Q-learning และ Gymnasium |
| `9-Real-World/` | แอปพลิเคชันและ AI ที่มีความรับผิดชอบ |
| `quiz-app/` | แอปแบบทดสอบ Vue 3 และ Vite (แบบทดสอบ 52 รายการ) |
| `index.html` | เว็บไซต์ Docsify (ไม่ต้องมีขั้นตอน build) |

โดยปกติ โฟลเดอร์บทเรียนจะมี `README.md`, `notebook.ipynb`, `solution/` (โน้ตบุ๊ก Python และ `solution/R/*.rmd`), `assignment.md` และ `images/`ให้ใช้ scikit-learn เป็นไลบรารีหลัก ส่วนการเรียนรู้เชิงลึกอยู่ใน AI-for-Beginners ไม่ใช่ที่นี่

## คำสั่งตั้งค่า

เช็กเอาต์เฉพาะต้นฉบับภาษาอังกฤษ (การเช็กเอาต์แบบ sparse ให้เรียกใช้ครั้งเดียวหลังโคลน):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

สภาพแวดล้อม Python (Python 3.11 ขึ้นไป):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

สภาพแวดล้อม R (เปิดไฟล์ `.rmd` ใน RStudio หรือ VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

แอปแบบทดสอบ (Node.js 22.12 ขึ้นไป)ภายใต้ข้อยกเว้นสำหรับไฟล์แปล ห้ามเปิดแอปหรือเรียกใช้การทดสอบแบบทดสอบ/และ build เนื่องจากคำสั่งเหล่านี้โหลด `quiz-app/src/assets/translations/` โฟลเดอร์ย่อย CI จะติดตั้ง dependencies และตรวจรูปแบบเฉพาะไฟล์ต้นฉบับที่ไม่ใช่ไฟล์แปล

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

เว็บไซต์ Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

การส่งออก PDF (Node.js 22 ขึ้นไป พร้อม Google Chrome หรือ Microsoft Edge). `export-pdf.mjs` แปลงบทเรียนที่ระบุไว้ใน `docs/_sidebar.md` เป็น `pdf/readme.pdf`โดยจะไม่อ่าน เชื่อมโยง หรือร้องขอโฟลเดอร์ไฟล์แปล และเบราว์เซอร์อาจโหลดได้เฉพาะรูปภาพภาษาอังกฤษในเครื่องเท่านั้น ระบบจะแยกวิเคราะห์ HTML ของบทเรียนและลบสคริปต์กับเนื้อหาที่ทำงานได้อื่น ๆ ออก จากนั้นแสดงหน้าเว็บโดยปิด JavaScript ตั้งค่า `PDF_BROWSER_PATH` เพื่อใช้เบราว์เซอร์อื่นที่ใช้ Chromium `pdf/readme.pdf` เป็นสำเนาที่เผยแพร่แล้ว ดังนั้นอย่าคอมมิต PDF ที่สร้างใหม่พร้อมการเปลี่ยนแปลงอื่นที่ไม่เกี่ยวข้อง

```bash
npm ci
npm run convert
```

Codespaces และ dev containers: เปิดรีโพซิทอรีใน Codespace `.devcontainer/` มี Python และ Node ให้ใช้ เมื่อเริ่มทำงานแล้ว ให้เรียกใช้คำสั่ง Python ด้านบน

## คำสั่ง build และทดสอบ

ก่อนเสร็จงาน ให้เรียกใช้คำสั่งที่ตรงกับการเปลี่ยนแปลงของคุณ CI ใช้คำสั่งเดียวกัน

```bash
# Run every English notebook and check stored outputs
python .github/scripts/run_notebooks.py --timeout 300
# Fast check of stored outputs only (no execution)
python .github/scripts/run_notebooks.py --check-only

# Flask app: trains the model, then tests the home page and a prediction
python -m unittest discover -s 3-Web-App/1-Web-App/solution/web-app -p test_app.py -v

# ONNX app: model loads and makes one prediction
python -m pip install -r requirements-onnx.txt
python .github/scripts/smoke_onnx.py

# Quiz-app source lint only; do not run tests/build because they load excluded locale data
cd quiz-app && npm ci && npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'

# PDF export: sidebar order, link and image rewriting, and translation exclusions (run from the root)
npm ci && node --test .github/tests/pdf-export.test.mjs
```

- **บทเรียน R:** ติดตั้งแพ็กเกจจาก `r-packages.txt` ด้วย `pak`จากนั้นเรนเดอร์หนึ่งรายการด้วย `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **ลิงก์:** `lychee` ตรวจ Markdown ภาษาอังกฤษ เวิร์กโฟลว์ใน `.github/workflows/validate-content.yml` แสดงอาร์กิวเมนต์และข้อยกเว้นที่แน่นอน แก้ไขหรือเปลี่ยนลิงก์ที่ใช้งานไม่ได้ เพิ่ม URL แบบเจาะจงลงใน `.lycheeignore` หลังจากยืนยันแล้วว่าหน้าเว็บยังใช้งานได้แต่ขัดขวางเครื่องมือตรวจสอบอัตโนมัติเท่านั้น ระบุข้อยกเว้นให้ตรงกับแองเคอร์ เพื่อให้ยังตรวจหน้าอื่น ๆ บนโฮสต์เดียวกันได้
- **การข้ามโน้ตบุ๊ก:** `.github/scripts/run_notebooks.py` แสดงตัวอย่างที่ไม่สามารถเรียกใช้โดยไม่มีผู้ดูแลได้ เนื่องจากเป็นตัวเริ่มต้นหรือจำเป็นต้องใช้ชุดข้อมูลหรือแพ็กเกจภายนอก ความล้มเหลวในบล็อกโน้ตบุ๊กที่มีการเรียกใช้ทั้งหมดถือว่าการตรวจสอบไม่ผ่าน ให้ลบรายการข้ามเมื่อแก้ไขข้อกำหนดเบื้องต้นแล้ว ตาราง `LONG_RUNNING` ระบุวิธีแก้ปัญหาสำหรับ Gymnasium ซึ่งใช้เวลาฝึกประมาณ 5 ถึง 7 นาที โดยตั้งเวลาหมดอายุต่อเซลล์ให้นานขึ้น

## รูปแบบโค้ดและแนวทางเนื้อหา

- เขียน Python ตาม PEP 8 ใช้ชื่อที่ชัดเจนและคอมเมนต์สั้น ๆ สำหรับขั้นตอนที่ซับซ้อน
- ใช้ API รุ่นปัจจุบัน: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` แทน `append`และใช้การกำหนดค่าแทน `inplace=True`, `gymnasium` แทน `gym`และอย่าใช้ alias ของ NumPy ที่ถูกนำออกแล้ว เช่น `np.float` หรือ `np.int`.
- สำหรับโน้ตบุ๊ก ให้ล้างหรือเรียกใช้เอาต์พุตใหม่ เพื่อไม่ให้มี traceback หรือคำเตือนการเลิกใช้ ตั้งค่า `random_state` สำหรับสิ่งใดก็ตามที่สุ่ม เพื่อให้ได้ผลลัพธ์ที่ทำซ้ำได้ ห้ามเก็บข้อมูลลับ โทเค็น หรือเส้นทางส่วนตัวไว้
- การเขียน: เป็นมิตรกับผู้เริ่มต้น เปิดกว้าง และให้กำลังใจ อธิบายคำศัพท์แต่ละคำเมื่อปรากฏครั้งแรก และพัฒนาโค้ดจากแบบง่ายไปสู่แบบซับซ้อน
- คงโครงสร้างบทเรียนไว้ ได้แก่ README โน้ตบุ๊ก โซลูชัน งานที่มอบหมาย และแบบทดสอบ รักษาหมายเลขบทเรียน ID แบบทดสอบ ชื่อชุดข้อมูล และลิงก์ให้คงเดิม หากจำเป็นต้องเปลี่ยนชื่อ ให้แก้ไขการอ้างอิงภาษาอังกฤษทั้งหมด
- การช่วยการเข้าถึง: ใช้ข้อความ alt ที่สื่อความหมายและข้อความลิงก์ที่บอกจุดหมายชัดเจน (ห้ามใช้คำว่า “ที่นี่”)และเรียงระดับหัวข้อตามลำดับ
- คงตัวอย่างโค้ดใน README ให้เหมือนกับโค้ดในโน้ตบุ๊กหรือโซลูชันที่อธิบายไว้ทุกประการ

## Dependencies และความปลอดภัย

- แพ็กเกจ Python อยู่ใน `requirements.txt` (ผู้เรียน), `requirements-dev.txt` (ผู้ดูแล)และ `requirements-onnx.txt` (dependency สำหรับทดสอบการทำงานของ ONNX Runtime ที่เลือกใช้ได้)นอกจากนี้ บทเรียน Flask ยังมี `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- แพ็กเกจ Node อยู่ใน `package.json` (ที่รูท สำหรับการส่งออก PDF: `marked`, `parse5`ซึ่งแยกวิเคราะห์ HTML ของบทเรียนเพื่อให้ลบเนื้อหาที่ทำงานได้ออกได้ และ `playwright-core`ซึ่งควบคุมเบราว์เซอร์ที่ติดตั้งไว้และไม่ดาวน์โหลดสิ่งใด) และ `quiz-app/package.json`โดยแต่ละรายการมี `package-lock.json`ไฟล์ล็อกต้องใช้ URL ของรีจิสทรีสาธารณะ
- ตรวจสอบเวอร์ชันปัจจุบันบน PyPI, npm และบันทึกประจำรุ่นของโครงการขณะทำงาน อย่าอาศัยเวอร์ชันที่จำได้ และบันทึกแหล่งที่มาเมื่อเปลี่ยนเวอร์ชันขั้นต่ำหรือเวอร์ชันที่ตรึงไว้
- อัปเดตทีละธีม เรียกใช้คำสั่งที่เกี่ยวข้องด้านบน และรักษา `npm audit` ให้ไม่มีช่องโหว่ระดับสูงและระดับวิกฤต
- ห้ามคอมมิตข้อมูลลับ คีย์ API โทเค็น หรือ URL ส่วนตัว
- เวิร์กโฟลว์ใช้ `permissions: contents: read` เว้นแต่งานจะต้องใช้มากกว่านั้น และให้ตรึง action ด้วย commit SHA แบบเต็ม พร้อมระบุเวอร์ชันไว้ในคอมเมนต์
- Dependabot เปิด pull request อัปเดตแบบกลุ่มรายสัปดาห์สำหรับ pip, npm, devcontainers, Docker และ GitHub Actions (`.github/dependabot.yml`)ให้รวม pull request จาก Dependabot เฉพาะเมื่อการตรวจสอบผ่านและการเปลี่ยนแปลงเป็นการอัปเดตระดับ minor หรือ patch ส่วนการอัปเดตระดับ major ให้แจ้งผู้ดูแล
- ไฟล์ Pickle ไม่ปลอดภัยหากมาจากแหล่งที่ไม่น่าเชื่อถือ โหลดเฉพาะโมเดลที่คุณฝึกเอง และให้เว็บแอปเป็นเพียงตัวอย่างการเรียนรู้ที่ทำงานในเครื่อง

## คำแนะนำสำหรับ pull request

- แตก branch จาก `main` โดยใช้ชื่อสั้น ๆ เช่น `fix/regression-lesson-3-typo`ห้าม force-push ไปยัง `main` หรือหลีกเลี่ยงการป้องกัน branch
- รูปแบบชื่อเรื่อง: `[Section] Brief description`ตัวอย่างเช่น `[Regression] Fix typo in lesson 5`.
- ทำให้แต่ละ pull request มีขนาดเล็กและมุ่งเน้นเพียงธีมเดียว
- ในคำอธิบาย ให้ระบุสิ่งที่เปลี่ยนแปลงและเหตุผล เชื่อมโยง issue ด้วย `Fixes #123`ให้เครดิตผู้ร่วมโครงการที่มีผลงานซึ่งคุณนำมาต่อยอด
- ก่อนเปิด pull request: เรียกใช้คำสั่งที่เกี่ยวข้องด้านบน ตรวจสอบว่าลิงก์และรูปภาพใช้งานได้ และยืนยันว่าไม่มีการเปลี่ยนแปลงเส้นทางไฟล์แปล
- ลงนามในข้อตกลงใบอนุญาตสำหรับผู้ร่วมโครงการของ Microsoft และปฏิบัติตาม [หลักจรรยาบรรณ](CODE_OF_CONDUCT.md).
- การเปลี่ยนแปลงใน `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` และ `CONTRIBUTING.md` ต้องได้รับการตรวจสอบจากผู้ดูแลที่เป็นบุคคล

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ปฏิเสธความรับผิดชอบ**:
เอกสารนี้ได้รับการแปลโดยใช้บริการแปลภาษา AI [Co-op Translator](https://github.com/Azure/co-op-translator) ขณะที่เราพยายามให้ความถูกต้อง โปรดทราบว่าการแปลโดยอัตโนมัติอาจมีข้อผิดพลาดหรือความไม่ถูกต้อง เอกสารต้นฉบับในภาษาต้นทางควรถูกพิจารณาเป็นแหล่งข้อมูลที่เชื่อถือได้ สำหรับข้อมูลที่สำคัญ แนะนำให้ใช้การแปลโดยมนุษย์มืออาชีพ เราไม่รับผิดชอบต่อความเข้าใจผิดหรือการตีความที่ผิดพลาดที่เกิดขึ้นจากการใช้การแปลนี้
<!-- CO-OP TRANSLATOR DISCLAIMER END -->