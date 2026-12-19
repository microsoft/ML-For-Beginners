# Xây dựng ứng dụng web để sử dụng mô hình ML của bạn

Trong phần này của chương trình học, bạn sẽ được giới thiệu về một chủ đề ML ứng dụng: cách lưu mô hình Scikit-learn của bạn dưới dạng tệp có thể dùng để đưa ra dự đoán trong ứng dụng web. Sau khi lưu mô hình, bạn sẽ học cách sử dụng mô hình đó trong ứng dụng web được xây dựng bằng Flask. Trước tiên, bạn sẽ tạo một mô hình bằng dữ liệu về các lần nhìn thấy UFO! Sau đó, bạn sẽ xây dựng một ứng dụng web cho phép bạn nhập số giây, cùng với giá trị vĩ độ và kinh độ, để dự đoán quốc gia nào đã báo cáo nhìn thấy UFO.

![Bãi đỗ UFO](../../../translated_images/vi/ufo.9e787f5161da9d4d.webp)

Ảnh của <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> trên <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Bài học

1. [Xây dựng ứng dụng web](1-Web-App/README.md)

## Ghi nhận

“Xây dựng ứng dụng web” được viết với ♥️ bởi [Jen Looper](https://twitter.com/jenlooper).

♥️ Các câu đố được viết bởi Rohan Raj.

Bộ dữ liệu gồm các lần nhìn thấy UFO được báo cáo cho Trung tâm Báo cáo UFO Quốc gia (NUFORC). Ban đầu, bộ dữ liệu được đăng trên [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (bản lưu trữ), và kho lưu trữ này có chứa bộ dữ liệu đó dưới tên [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Kiến trúc ứng dụng web được đề xuất một phần dựa trên công trình của [Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->