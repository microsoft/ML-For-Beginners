# Giấy phép thi ca

## Hướng dẫn

Sử dụng [các bài thơ của Emily Dickinson từ PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) để khám phá mức độ chính xác của điểm cảm xúc trong việc nắm bắt sắc thái của một bài thơ. Phản hồi bao gồm tiêu đề và các dòng của từng bài thơ. Lưu tệp JSON được liên kết dưới tên `dickinson.json` bên cạnh sổ tay của bạn và tải tệp bằng thư viện tiêu chuẩn của Python:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Sau lần tải xuống duy nhất này, bạn có thể hoàn thành các bước được đánh số bên dưới khi không có mạng. TextBlob, được cài đặt cùng với [các yêu cầu của khóa học](../../../../requirements.txt), chấm điểm các bài thơ ngay trên máy tính mà không cần tải thêm dữ liệu.

1. Chọn ba bài thơ. Trước khi chấm điểm, hãy đọc từng bài và ghi lại xem bạn nhận thấy sắc thái của bài thơ là tích cực, tiêu cực, pha trộn hay trung tính. Trích dẫn một dòng làm căn cứ cho nhận định của bạn.
2. Nối các dòng của mỗi bài thơ thành một chuỗi và sử dụng `TextBlob(text).sentiment` của bài học để lấy điểm phân cực và tính chủ quan của bài thơ. Ghi lại hai điểm số cùng với tiêu đề và cách diễn giải của bạn.
3. So sánh nhận định của bạn với các điểm số. Những từ nào có thể giải thích cho một điểm số? Ý nghĩa của bài thơ phụ thuộc vào ngữ cảnh nào mà điểm số không nắm bắt được?

Nếu có quyền truy cập vào Azure sentiment analysis, bạn cũng có thể gửi chính những bài thơ đó và so sánh các nhãn dự đoán với nhận định của mình và điểm phân cực của TextBlob. Đây là bước không bắt buộc và sẽ gửi các bài thơ đến một dịch vụ bên ngoài, vì vậy chỉ gửi những bài thơ đã xuất bản này, tuyệt đối không gửi văn bản cá nhân, riêng tư hoặc nhạy cảm.

## Thang đánh giá

| Tiêu chí | Xuất sắc                                                                  | Đạt yêu cầu                                                | Cần cải thiện        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Có trình bày sổ tay với phần phân tích vững chắc về kết quả mẫu của tác giả | Sổ tay chưa hoàn chỉnh hoặc không thực hiện phân tích | Không có sổ tay nào được trình bày |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->