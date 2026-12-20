# Các kỹ thuật học máy

Quy trình xây dựng, sử dụng và duy trì các mô hình học máy cùng dữ liệu mà chúng sử dụng rất khác với nhiều quy trình phát triển khác. Trong bài học này, chúng ta sẽ làm rõ quy trình đó và phác thảo những kỹ thuật chính bạn cần biết. Bạn sẽ:

- Hiểu ở mức tổng quan các quy trình làm nền tảng cho học máy.
- Khám phá các khái niệm cơ bản như “mô hình”, “dự đoán” và “dữ liệu huấn luyện”.

## [Câu đố trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![ML cho người mới bắt đầu - Các kỹ thuật học máy](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Nhấp vào hình ảnh phía trên để xem video ngắn hướng dẫn bài học này.

## Giới thiệu

Ở mức tổng quan, quy trình tạo ra các (ML) mô hình học máy gồm một số bước:

1. **Xác định câu hỏi**. Hầu hết các quy trình ML bắt đầu bằng một câu hỏi không thể trả lời bằng chương trình điều kiện đơn giản hoặc công cụ dựa trên quy tắc. Những câu hỏi này thường xoay quanh việc dự đoán dựa trên một tập hợp dữ liệu.
2. **Thu thập và chuẩn bị dữ liệu**. Để trả lời câu hỏi, bạn cần dữ liệu. Chất lượng và đôi khi cả số lượng dữ liệu sẽ quyết định mức độ chính xác khi trả lời câu hỏi ban đầu. Trực quan hóa dữ liệu là một khía cạnh quan trọng của giai đoạn này. Giai đoạn này cũng bao gồm việc chia dữ liệu thành nhóm huấn luyện và nhóm kiểm thử để xây dựng mô hình.
3. **Chọn phương pháp huấn luyện**. Tùy thuộc vào câu hỏi và đặc điểm dữ liệu, bạn cần chọn cách huấn luyện mô hình sao cho mô hình phản ánh dữ liệu tốt nhất và đưa ra dự đoán chính xác. Đây là phần trong quy trình ML đòi hỏi chuyên môn cụ thể và thường cần thử nghiệm đáng kể.
4. **Huấn luyện mô hình**. Sử dụng dữ liệu huấn luyện, bạn sẽ dùng nhiều thuật toán khác nhau để huấn luyện mô hình nhận diện các mẫu trong dữ liệu. Mô hình có thể tận dụng các trọng số nội bộ có thể điều chỉnh để ưu tiên một số phần dữ liệu hơn những phần khác, từ đó tạo ra mô hình tốt hơn.
5. **Đánh giá mô hình**. Bạn sử dụng dữ liệu chưa từng được xem trước đây (dữ liệu kiểm thử của bạn) từ tập dữ liệu đã thu thập để xem mô hình hoạt động như thế nào.
6. **Điều chỉnh tham số**. Dựa trên hiệu suất của mô hình, bạn có thể thực hiện lại quy trình với các tham số hoặc biến khác nhau để kiểm soát hành vi của những thuật toán dùng để huấn luyện mô hình.
7. **Dự đoán**. Sử dụng dữ liệu đầu vào mới để kiểm tra độ chính xác của mô hình.

## Nên đặt câu hỏi nào

Máy tính đặc biệt giỏi phát hiện các mẫu ẩn trong dữ liệu. Khả năng này rất hữu ích với các nhà nghiên cứu có câu hỏi về một lĩnh vực cụ thể mà không dễ trả lời bằng cách tạo ra công cụ quy tắc có điều kiện. Ví dụ, với một bài toán tính toán bảo hiểm, nhà khoa học dữ liệu có thể xây dựng các quy tắc thủ công về tỷ lệ tử vong của người hút thuốc so với người không hút thuốc.

Tuy nhiên, khi đưa nhiều biến khác vào bài toán, mô hình ML có thể dự đoán tỷ lệ tử vong trong tương lai dựa trên tiền sử sức khỏe trong quá khứ hiệu quả hơn. Một ví dụ vui vẻ hơn là dự đoán thời tiết trong tháng Tư tại một địa điểm cụ thể dựa trên dữ liệu gồm vĩ độ, kinh độ, biến đổi khí hậu, khoảng cách đến đại dương, quy luật của dòng tia và nhiều yếu tố khác.

✅ Tài liệu [trình chiếu](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) này về các mô hình thời tiết cung cấp góc nhìn lịch sử về việc sử dụng ML trong phân tích thời tiết.  

## Các công việc cần làm trước khi xây dựng

Trước khi bắt đầu xây dựng mô hình, bạn cần hoàn thành một số công việc. Để kiểm tra câu hỏi và hình thành giả thuyết dựa trên dự đoán của mô hình, bạn cần xác định và thiết lập một số yếu tố.

### Dữ liệu

Để trả lời câu hỏi với mức độ chắc chắn nhất định, bạn cần có đủ lượng dữ liệu phù hợp. Ở bước này, bạn cần làm hai việc:

- **Thu thập dữ liệu**. Hãy cẩn thận khi thu thập dữ liệu, đồng thời ghi nhớ bài học trước về tính công bằng trong phân tích dữ liệu. Hãy lưu ý đến nguồn dữ liệu, mọi thiên kiến vốn có và ghi lại nguồn gốc của dữ liệu.
- **Chuẩn bị dữ liệu**. Quy trình chuẩn bị dữ liệu gồm một số bước. Bạn có thể cần tổng hợp dữ liệu và chuẩn hóa dữ liệu nếu dữ liệu đến từ nhiều nguồn khác nhau. Bạn có thể cải thiện chất lượng và số lượng dữ liệu bằng nhiều phương pháp, chẳng hạn như chuyển chuỗi thành số (như chúng ta thực hiện trong [Phân cụm](../../5-Clustering/1-Visualize/README.md)). Bạn cũng có thể tạo dữ liệu mới dựa trên dữ liệu ban đầu (như chúng ta thực hiện trong [Phân loại](../../4-Classification/1-Introduction/README.md)). Bạn có thể làm sạch và chỉnh sửa dữ liệu (như chúng ta sẽ làm trước bài học [Ứng dụng web](../../3-Web-App/README.md) này). Cuối cùng, tùy thuộc vào kỹ thuật huấn luyện, bạn cũng có thể cần ngẫu nhiên hóa và xáo trộn dữ liệu.

✅ Sau khi thu thập và xử lý dữ liệu, hãy dành chút thời gian xem cấu trúc của dữ liệu có cho phép bạn giải quyết câu hỏi đã đặt ra hay không. Có thể dữ liệu không phù hợp với nhiệm vụ của bạn, như chúng ta thấy trong các bài học về [Phân cụm](../../5-Clustering/1-Visualize/README.md) của chúng ta!

### Đặc trưng và mục tiêu

Một [đặc trưng](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) là thuộc tính có thể đo lường được của dữ liệu. Trong nhiều tập dữ liệu, thuộc tính này được thể hiện bằng tiêu đề cột như “ngày”, “kích thước” hoặc “màu sắc”. Biến đặc trưng của bạn, thường được biểu diễn bằng `X` trong mã, là biến đầu vào được dùng để huấn luyện mô hình.

Mục tiêu là điều bạn đang cố gắng dự đoán. Mục tiêu, thường được biểu diễn bằng `y` trong mã, là câu trả lời cho câu hỏi bạn muốn đặt ra với dữ liệu: vào tháng Mười Hai, những quả bí ngô màu **nào** sẽ có giá rẻ nhất? Ở San Francisco, những khu phố nào có giá bất động sản **nào**? cao nhất? Đôi khi mục tiêu còn được gọi là thuộc tính nhãn.

### Chọn biến đặc trưng

🎓 **Lựa chọn và trích xuất đặc trưng** Làm thế nào để biết nên chọn biến nào khi xây dựng mô hình? Có lẽ bạn sẽ thực hiện quá trình lựa chọn đặc trưng hoặc trích xuất đặc trưng để chọn các biến phù hợp cho mô hình có hiệu suất tốt nhất. Tuy nhiên, hai việc này không giống nhau: “Trích xuất đặc trưng tạo ra các đặc trưng mới từ những hàm của đặc trưng ban đầu, còn lựa chọn đặc trưng trả về một tập con các đặc trưng.” ([nguồn](https://wikipedia.org/wiki/Feature_selection))

### Trực quan hóa dữ liệu

Một khía cạnh quan trọng trong bộ công cụ của nhà khoa học dữ liệu là khả năng trực quan hóa dữ liệu bằng một số thư viện tuyệt vời như Seaborn hoặc MatPlotLib. Biểu diễn dữ liệu bằng hình ảnh có thể giúp bạn phát hiện các mối tương quan ẩn để tận dụng. Các hình ảnh trực quan cũng có thể giúp bạn phát hiện thiên kiến hoặc dữ liệu mất cân bằng (như chúng ta thấy trong [Phân loại](../../4-Classification/2-Classifiers-1/README.md)).

### Chia tập dữ liệu

Trước khi huấn luyện, bạn cần chia tập dữ liệu thành hai hoặc nhiều phần có kích thước không bằng nhau nhưng vẫn thể hiện tốt dữ liệu.

- **Huấn luyện**. Phần tập dữ liệu này được dùng để huấn luyện mô hình. Tập hợp này chiếm phần lớn tập dữ liệu ban đầu.
- **Kiểm thử**. Tập dữ liệu kiểm thử là một nhóm dữ liệu độc lập, thường được lấy từ dữ liệu ban đầu, dùng để xác nhận hiệu suất của mô hình đã xây dựng.
- **Xác thực**. Tập xác thực là một nhóm ví dụ độc lập nhỏ hơn, được dùng để điều chỉnh siêu tham số hoặc kiến trúc của mô hình nhằm cải thiện mô hình. Tùy thuộc vào kích thước dữ liệu và câu hỏi bạn đang đặt ra, có thể bạn không cần tạo tập dữ liệu thứ ba này (như chúng ta lưu ý trong [Dự báo chuỗi thời gian](../../7-TimeSeries/1-Introduction/README.md)).

## Xây dựng mô hình

Sử dụng dữ liệu huấn luyện, mục tiêu của bạn là xây dựng mô hình, hay biểu diễn thống kê của dữ liệu, bằng nhiều thuật toán khác nhau để **huấn luyện** mô hình. Việc huấn luyện giúp mô hình tiếp xúc với dữ liệu và đưa ra các giả định về những mẫu mà mô hình nhận diện được, xác thực, rồi chấp nhận hoặc bác bỏ.

### Quyết định phương pháp huấn luyện

Tùy thuộc vào câu hỏi và đặc điểm dữ liệu, bạn sẽ chọn phương pháp huấn luyện phù hợp. Khi xem qua [tài liệu của Scikit-learn](https://scikit-learn.org/stable/user_guide.html) — thư viện chúng ta sử dụng trong khóa học này — bạn có thể khám phá nhiều cách huấn luyện mô hình. Tùy vào kinh nghiệm, bạn có thể phải thử một số phương pháp khác nhau để xây dựng mô hình tốt nhất. Có thể bạn sẽ trải qua quá trình các nhà khoa học dữ liệu đánh giá hiệu suất mô hình bằng cách cung cấp dữ liệu chưa từng thấy, kiểm tra độ chính xác, thiên kiến và các vấn đề khác làm giảm chất lượng, rồi chọn phương pháp huấn luyện phù hợp nhất với nhiệm vụ.

### Huấn luyện mô hình

Khi đã có dữ liệu huấn luyện, bạn có thể “fit” dữ liệu để tạo mô hình. Bạn sẽ nhận thấy rằng trong nhiều thư viện ML có đoạn mã “model.fit” — đây là lúc bạn truyền biến đặc trưng dưới dạng một mảng giá trị (thường là “X”) và một biến mục tiêu (thường là “y”).

### Đánh giá mô hình

Sau khi quá trình huấn luyện hoàn tất (có thể cần nhiều vòng lặp, hay “epoch”, để huấn luyện một mô hình lớn), bạn sẽ có thể đánh giá chất lượng mô hình bằng cách sử dụng dữ liệu kiểm thử để đo hiệu suất. Dữ liệu này là một tập con của dữ liệu ban đầu mà mô hình chưa từng phân tích. Bạn có thể in bảng các chỉ số về chất lượng mô hình.

🎓 **Khớp mô hình**

Trong ngữ cảnh học máy, khớp mô hình đề cập đến độ chính xác của hàm cơ sở của mô hình khi mô hình cố gắng phân tích dữ liệu mà nó chưa quen thuộc.

🎓 **Khớp thiếu** và **khớp quá mức** là những vấn đề phổ biến làm giảm chất lượng mô hình, vì mô hình khớp dữ liệu chưa đủ tốt hoặc quá tốt. Điều này khiến mô hình đưa ra dự đoán quá sát hoặc quá xa so với dữ liệu huấn luyện. Mô hình khớp quá mức dự đoán dữ liệu huấn luyện quá tốt vì đã học quá kỹ các chi tiết và nhiễu trong dữ liệu. Mô hình khớp thiếu không chính xác vì không thể phân tích chính xác dữ liệu huấn luyện cũng như dữ liệu mà nó chưa từng “thấy”.

![mô hình khớp quá mức](../../../../translated_images/vi/overfitting.1c132d92bfd93cb6.webp)
> Đồ họa thông tin của [Jen Looper](https://twitter.com/jenlooper)

## Điều chỉnh tham số

Sau khi hoàn tất quá trình huấn luyện ban đầu, hãy quan sát chất lượng mô hình và cân nhắc cải thiện bằng cách điều chỉnh “siêu tham số”. Đọc thêm về quy trình này [trong tài liệu](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Dự đoán

Đây là thời điểm bạn có thể sử dụng dữ liệu hoàn toàn mới để kiểm tra độ chính xác của mô hình. Trong bối cảnh ML “ứng dụng”, khi bạn xây dựng các thành phần web để sử dụng mô hình trong môi trường thực tế, quy trình này có thể bao gồm việc thu thập đầu vào của người dùng (chẳng hạn như nhấn nút) để đặt giá trị cho một biến và gửi biến đó đến mô hình để suy luận hoặc đánh giá.

Trong các bài học này, bạn sẽ khám phá cách sử dụng những bước trên để chuẩn bị, xây dựng, kiểm thử, đánh giá và dự đoán — cùng nhiều thao tác khác của một nhà khoa học dữ liệu — khi tiến gần hơn đến mục tiêu trở thành kỹ sư ML “full stack”.

---

## 🚀Thử thách

Vẽ sơ đồ luồng thể hiện các bước của một người làm thực hành ML. Hiện giờ bạn đang ở đâu trong quy trình? Bạn dự đoán mình sẽ gặp khó khăn ở bước nào? Điều gì có vẻ dễ với bạn?

## [Câu đố sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Ôn tập và tự học

Tìm trên mạng các cuộc phỏng vấn với nhà khoa học dữ liệu, trong đó họ nói về công việc hằng ngày. Đây là [một cuộc phỏng vấn](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Bài tập

[Phỏng vấn một nhà khoa học dữ liệu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->