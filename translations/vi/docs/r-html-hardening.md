# Gia cố HTML bài học R được tạo

Các ... được lưu trong kho `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
và `lesson_12.html` nhúng Bootstrap 3.3.5 và jQuery UI 1.11.4 (bài học 1–2) hoặc
1.13.2 (bài học 4, 11–12). Đây là các bản vá cục bộ, có mục tiêu cụ thể, không phải
nâng cấp thư viện upstream. Các thông báo giấy phép hiện có được giữ nguyên.

Sau khi kết xuất bất kỳ `.Rmd` tệp liền kề nào của chúng bằng `rmarkdown::render`, hãy chạy
các lệnh này từ thư mục gốc của kho lưu trữ (Node.js 18 trở lên):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Lệnh này xử lý năm đường dẫn tường minh được liệt kê trong tập lệnh. Lệnh giữ nguyên
ký tự xuống dòng, nội dung bài học, kiểu dáng, điều hướng và phần tải xuống mã nguồn được nhúng.
Việc áp dụng lặp lại không làm thay đổi gì. Lệnh xác thực mọi đầu vào trước khi
ghi, từ chối mã Bootstrap không như dự kiến hoặc các mẫu bản vá UI bị thiếu/hoặc trùng lặp,
và thoát với trạng thái không thành công thay vì âm thầm bỏ qua một gói nhà cung cấp đã thay đổi.
Khi các công cụ kết xuất làm thay đổi những gói này, hãy xem xét mã mới trước khi cập nhật
mã băm hoặc các mẫu bản vá dự kiến. Dấu vân tay SHA-256 của Bootstrap được kiểm tra
sau khi chuẩn hóa CRLF thành LF, vì vậy cả ký tự xuống dòng khi kết xuất lẫn khi checkout đều hoạt động.

## Chính sách bản vá cục bộ

- Các tab UI thoát dấu gạch chéo ngược **trước** dấu câu. Việc nhóm radio UI cũ
  so sánh chính xác tên DOM thay vì nội suy chúng vào bộ chọn,
  duy trì phạm vi biểu mẫu và không có biểu mẫu hiện có.
- Các đích của alert, carousel, collapse, dropdown, modal và tab Bootstrap sử dụng
  tra cứu chỉ dành cho bộ chọn thay vì tạo chuỗi jQuery có thể chứa HTML.
  Các tab vẫn chấp nhận các đích DOM/và jQuery hiện có.
- Các viewport của tooltip/và popover cùng các đích affix coi chuỗi là bộ chọn, đồng thời
  vẫn giữ các đích DOM, jQuery và window mặc định. Các callback viewport vẫn chạy
  một lần với context và đối số ban đầu; kết quả dạng chuỗi cũng dùng cách tra cứu
  chỉ dành cho bộ chọn.
- Việc định vị của UI cũ coi các chuỗi `of` đích là bộ chọn, khớp với phiên bản UI mới hơn đã đóng gói. Cả hai phiên bản UI cũng dùng cách tra cứu chỉ dành cho bộ chọn đối với
  các chuỗi
  bộ chứa `within` trong khi vẫn giữ nguyên các bộ chứa element, window và document.
  Việc định vị phiên bản cũ dùng độ lệch bằng 0 cho các bộ chứa window và/document
  , tránh gọi phương thức jQuery chỉ dành cho element `offset()` trên những đối tượng đó.
- Tiêu đề tooltip và tiêu đề popover/cùng nội dung là **chỉ văn bản**, bao gồm cả các giá trị
  lấy từ thuộc tính DOM hoặc callback, ngay cả khi được cung cấp `html: true` hoặc `data-html="true"`
  . Đánh dấu sẽ được hiển thị nguyên văn. Cấu trúc mẫu tooltip mặc định của Bootstrap/và popover
  được giữ nguyên; các mẫu tùy chỉnh vẫn là mã đáng tin cậy.

Đây là các thay đổi phòng thủ nhiều lớp nhằm xử lý bảy phát hiện về thoát ký tự chưa đầy đủ và ba mươi phát hiện mức nghiêm trọng cao về xử lý DOM của
Bootstrap, cùng với mười hai phát hiện mức nghiêm trọng trung bình về viewport, affix và định vị phiên bản cũ. Việc xử lý bộ chứa có liên quan chặt chẽ
cũng được gia cố. Không có đường dẫn đầu vào nào do kẻ tấn công kiểm soát được `within`
xác nhận trong các trang tĩnh này. Cách xử lý UI hiện đại đã được bảo vệ
sẵn có `of` và
việc điều hướng vị trí chỉ dùng fragment không thay đổi; tám cảnh báo của chúng có vẻ là
dương tính giả, không phải lý do để gỡ bỏ mã bảo vệ. Việc vượt qua những kiểm tra này
không chứng minh rằng cảnh báo CodeQL đã được xử lý; hãy chạy lại CodeQL để xác nhận việc đó
riêng biệt. Lệnh này không loại bỏ cảnh báo nào.

## Xác thực

Các bài kiểm thử Node không cần phụ thuộc kiểm tra cú pháp JavaScript nội tuyến thực tế, so sánh nội dung không thuộc nhà cung cấp với Git
và kiểm tra việc áp dụng lặp lại cũng như từ chối đầu vào `HEAD`không như dự kiến. Nếu Chrome hoặc Edge đã được cài đặt, chúng cũng chạy các tập lệnh nhà cung cấp được nhúng
thực tế **trong Chromium ở chế độ headless: các chuỗi nguy hiểm, tên radio dạng
bộ chọn** điều hướng đích thông thường, mục lục nổi, chính sách văn bản của
tooltip/và popover, callback viewport, tùy chọn affix, các đích định vị
và/bộ chứa, cùng phần tải xuống mã nguồn chứa tên tệp
đích/và phần tải trọng tên tệp của mã nguồn./Các bài kiểm thử tìm thấy những bản cài đặt Chrome tiêu chuẩn trên Windows

và Edge, hoặc dùng đường dẫn đến tệp thực thi/được chỉ định
trong `R_HTML_BROWSER`. Các bài kiểm thử trình duyệt được bỏ qua rõ ràng nếu không tìm thấy trình duyệt nào;
bỏ qua không có nghĩa là đã xác thực bằng trình duyệt. Bộ chạy kiểm thử trình duyệt và các hồ sơ riêng biệt được
tạo trong `.github\tests` và xóa sau đó. Trình chạy yêu cầu có báo cáo trình duyệt hoàn tất trong vòng 40 giây và chỉ chấm dứt các tiến trình sử dụng
hồ sơ riêng biệt của nó, do đó các tiến trình xử lý sự cố trình duyệt chạy nền
không thể khiến/bài kiểm thử chờ vô thời hạn. Bộ kiểm thử này không chạy R, kết xuất R Markdown hay CodeQL.
không được gọi
bởi bộ kiểm thử này.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->