# Bài kiểm tra

Đây là các bài kiểm tra trước và sau bài giảng trong chương trình giảng dạy ML tại https://aka.ms/ml-beginners

## Thiết lập dự án

```
npm ci
```

Sử dụng Node.js 22.12 trở lên. Ứng dụng sử dụng Vue 3, Vue Router 4, Vue I18n 11,
và Vite. Bản dựng dùng cho môi trường sản xuất nằm trong `dist`.

### Biên dịch và tự động tải lại khi phát triển

```
npm run serve
```

### Biên dịch và thu nhỏ để đưa vào môi trường sản xuất

```
npm run build
```

### Kiểm tra lỗi cú pháp trong các tệp

```
npm run lint
```

Sử dụng `npm run lint -- --fix` để tự động áp dụng các bản sửa lỗi.

### Kiểm tra dữ liệu bài kiểm tra và cơ chế dự phòng ngôn ngữ

```
npm test
```

Quy trình GitHub Actions sử dụng Node 26.

### Tùy chỉnh cấu hình

Xem [tài liệu tham khảo về cấu hình Vite](https://vite.dev/config/). Để triển khai
trong một thư mục con, hãy dựng ứng dụng với `npm run build -- --base=/your-path/` và cấu hình
máy chủ của bạn để phân phát `index.html` cho các tuyến phía máy khách như `/quiz/1`.

Ghi nhận đóng góp: Xin cảm ơn phiên bản gốc của ứng dụng bài kiểm tra này: https://github.com/arpan45/simple-quiz-vue

## Triển khai lên Azure

Dưới đây là hướng dẫn từng bước để giúp bạn bắt đầu:

1. Tạo bản fork của kho lưu trữ GitHub
Đảm bảo mã của ứng dụng web tĩnh nằm trong kho lưu trữ GitHub của bạn. Fork kho lưu trữ này.

2. Tạo Azure Static Web App
- Tạo [tài khoản Azure](https://azure.microsoft.com/)
- Truy cập [cổng Azure](https://portal.azure.com) 
- Nhấp vào “Tạo tài nguyên” rồi tìm “Static Web App”.
- Nhấp vào “Tạo”.

3. Cấu hình Static Web App
- Cơ bản: Gói đăng ký: Chọn gói đăng ký Azure của bạn.
- Nhóm tài nguyên: Tạo một nhóm tài nguyên mới hoặc sử dụng nhóm hiện có.
- Tên: Đặt tên cho ứng dụng web tĩnh của bạn.
- Khu vực: Chọn khu vực gần người dùng nhất.

- #### Chi tiết triển khai:
- Nguồn: Chọn “GitHub”.
- Tài khoản GitHub: Cho phép Azure truy cập tài khoản GitHub của bạn.
- Tổ chức: Chọn tổ chức GitHub của bạn.
- Kho lưu trữ: Chọn kho lưu trữ chứa ứng dụng web tĩnh của bạn.
- Nhánh: Chọn nhánh mà bạn muốn triển khai.

- #### Chi tiết bản dựng:
- Thiết lập sẵn bản dựng: Chọn framework được dùng để xây dựng ứng dụng (ví dụ: React, Angular, Vue, v.v.).
- Vị trí ứng dụng: Chỉ định thư mục chứa mã ứng dụng (ví dụ: / nếu nằm ở thư mục gốc).
- Vị trí API: Nếu có API, hãy chỉ định vị trí của API (không bắt buộc).
- Vị trí đầu ra: Chỉ định thư mục chứa đầu ra của quá trình dựng (ví dụ: build hoặc dist).

4. Xem lại và tạo
Xem lại các thiết lập rồi nhấp vào “Tạo”. Azure sẽ thiết lập các tài nguyên cần thiết và tạo quy trình GitHub Actions trong kho lưu trữ của bạn.

5. Quy trình GitHub Actions
Azure sẽ tự động tạo tệp quy trình GitHub Actions trong kho lưu trữ của bạn (.github/workflows/azure-static-web-apps-<name>.yml). Quy trình này sẽ xử lý quá trình dựng và triển khai.

6. Theo dõi quá trình triển khai
Truy cập thẻ “Actions” trong kho lưu trữ GitHub của bạn.
Bạn sẽ thấy một quy trình đang chạy. Quy trình này sẽ dựng và triển khai ứng dụng web tĩnh của bạn lên Azure.
Sau khi quy trình hoàn tất, ứng dụng của bạn sẽ hoạt động tại URL Azure được cung cấp.

### Ví dụ về tệp quy trình

Dưới đây là ví dụ về nội dung có thể có của tệp quy trình GitHub Actions:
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

### Tài nguyên bổ sung
- [Tài liệu về Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Tài liệu về GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->