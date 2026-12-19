# แบบทดสอบ

แบบทดสอบเหล่านี้เป็นแบบทดสอบก่อนและหลังการบรรยายสำหรับหลักสูตร ML ที่ https://aka.ms/ml-beginners

## การตั้งค่าโปรเจ็กต์

```
npm ci
```

ใช้ Node.js 22.12 หรือใหม่กว่า แอปนี้ใช้ Vue 3, Vue Router 4, Vue I18n 11,
และ Vite ไฟล์เอาต์พุตสำหรับโปรดักชันจะอยู่ใน `dist`.

### คอมไพล์และรีโหลดอัตโนมัติสำหรับการพัฒนา

```
npm run serve
```

### คอมไพล์และย่อขนาดสำหรับโปรดักชัน

```
npm run build
```

### ตรวจสอบไฟล์ด้วย linter

```
npm run lint
```

ใช้ `npm run lint -- --fix` เพื่อใช้การแก้ไขอัตโนมัติ

### ตรวจสอบข้อมูลแบบทดสอบและการสำรองภาษา locale

```
npm test
```

เวิร์กโฟลว์ GitHub Actions ใช้ Node 26

### ปรับแต่งการกำหนดค่า

ดู [เอกสารอ้างอิงการกำหนดค่า Vite](https://vite.dev/config/). สำหรับการปรับใช้
ในไดเรกทอรีย่อย ให้ build ด้วย `npm run build -- --base=/your-path/` และกำหนดค่า
ให้โฮสต์ของคุณให้บริการ `index.html` สำหรับเส้นทางฝั่งไคลเอนต์ เช่น `/quiz/1`.

เครดิต: ขอขอบคุณเวอร์ชันต้นฉบับของแอปแบบทดสอบนี้: https://github.com/arpan45/simple-quiz-vue

## การปรับใช้บน Azure

ต่อไปนี้คือคำแนะนำทีละขั้นตอนเพื่อช่วยให้คุณเริ่มต้นได้:

1. Fork ที่เก็บ GitHub
ตรวจสอบให้แน่ใจว่าโค้ดเว็บแอปแบบสแตติกของคุณอยู่ในที่เก็บ GitHub ของคุณ ให้ fork ที่เก็บนี้

2. สร้าง Azure Static Web App
- สร้าง [บัญชี Azure](https://azure.microsoft.com/)
- ไปที่ [พอร์ทัล Azure](https://portal.azure.com) 
- คลิก “Create a resource” แล้วค้นหา “Static Web App”
- คลิก “Create”

3. กำหนดค่า Static Web App
- ข้อมูลพื้นฐาน: การสมัครใช้งาน: เลือกการสมัครใช้งาน Azure ของคุณ
- กลุ่มทรัพยากร: สร้างกลุ่มทรัพยากรใหม่หรือใช้กลุ่มที่มีอยู่แล้ว
- ชื่อ: ระบุชื่อสำหรับเว็บแอปแบบสแตติกของคุณ
- ภูมิภาค: เลือกภูมิภาคที่อยู่ใกล้ผู้ใช้ของคุณมากที่สุด

- #### รายละเอียดการปรับใช้:
- แหล่งที่มา: เลือก “GitHub”
- บัญชี GitHub: อนุญาตให้ Azure เข้าถึงบัญชี GitHub ของคุณ
- องค์กร: เลือกองค์กร GitHub ของคุณ
- ที่เก็บ: เลือกที่เก็บที่มีเว็บแอปแบบสแตติกของคุณ
- สาขา: เลือกสาขาที่ต้องการใช้สำหรับการปรับใช้

- #### รายละเอียดการ build:
- ค่าที่ตั้งไว้ล่วงหน้าสำหรับการ build: เลือกเฟรมเวิร์กที่ใช้สร้างแอปของคุณ (เช่น React, Angular, Vue เป็นต้น).
- ตำแหน่งแอป: ระบุโฟลเดอร์ที่มีโค้ดแอปของคุณ (เช่น / หากอยู่ในรูท).
- ตำแหน่ง API: หากคุณมี API ให้ระบุตำแหน่งของ API (ไม่บังคับ).
- ตำแหน่งเอาต์พุต: ระบุโฟลเดอร์ที่จะสร้างเอาต์พุตจากการ build (เช่น build หรือ dist).

4. ตรวจสอบและสร้าง
ตรวจสอบการตั้งค่าของคุณแล้วคลิก “Create” Azure จะตั้งค่าทรัพยากรที่จำเป็นและสร้างเวิร์กโฟลว์ GitHub Actions ในที่เก็บของคุณ

5. เวิร์กโฟลว์ GitHub Actions
Azure จะสร้างไฟล์เวิร์กโฟลว์ GitHub Actions ในที่เก็บของคุณโดยอัตโนมัติ (.github/workflows/azure-static-web-apps-<name>.yml). เวิร์กโฟลว์นี้จะจัดการกระบวนการ build และการปรับใช้

6. ติดตามการปรับใช้
ไปที่แท็บ “Actions” ในที่เก็บ GitHub ของคุณ
คุณควรเห็นเวิร์กโฟลว์ที่กำลังทำงานอยู่ เวิร์กโฟลว์นี้จะ build และปรับใช้เว็บแอปแบบสแตติกของคุณไปยัง Azure
เมื่อเวิร์กโฟลว์ทำงานเสร็จ แอปของคุณจะพร้อมใช้งานที่ URL ของ Azure ที่ระบุ

### ตัวอย่างไฟล์เวิร์กโฟลว์

ตัวอย่างลักษณะของไฟล์เวิร์กโฟลว์ GitHub Actions มีดังนี้:
name: Azure Static Web Apps CI/CD
```
on:
  push:
    branches:
      - main
  pull_request:
    types: [opened, synchronize, reopened, closed]
    branches:
      - main

jobs:
  build_and_deploy_job:
    runs-on: ubuntu-latest
    name: Build and Deploy Job
    steps:
      - uses: actions/checkout@v2
      - name: Build And Deploy
        id: builddeploy
        uses: Azure/static-web-apps-deploy@v1
        with:
          azure_static_web_apps_api_token: ${{ secrets.AZURE_STATIC_WEB_APPS_API_TOKEN }}
          repo_token: ${{ secrets.GITHUB_TOKEN }}
          action: "upload"
          app_location: "/quiz-app" # App source code path
          api_location: ""API source code path optional
          output_location: "dist" #Built app content directory - optional
```

### แหล่งข้อมูลเพิ่มเติม
- [เอกสารประกอบ Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [เอกสารประกอบ GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ปฏิเสธความรับผิดชอบ**:
เอกสารนี้ได้รับการแปลโดยใช้บริการแปลภาษา AI [Co-op Translator](https://github.com/Azure/co-op-translator) ขณะที่เราพยายามให้ความถูกต้อง โปรดทราบว่าการแปลโดยอัตโนมัติอาจมีข้อผิดพลาดหรือความไม่ถูกต้อง เอกสารต้นฉบับในภาษาต้นทางควรถูกพิจารณาเป็นแหล่งข้อมูลที่เชื่อถือได้ สำหรับข้อมูลที่สำคัญ แนะนำให้ใช้การแปลโดยมนุษย์มืออาชีพ เราไม่รับผิดชอบต่อความเข้าใจผิดหรือการตีความที่ผิดพลาดที่เกิดขึ้นจากการใช้การแปลนี้
<!-- CO-OP TRANSLATOR DISCLAIMER END -->