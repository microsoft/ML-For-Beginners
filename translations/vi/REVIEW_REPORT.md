# Đánh giá tình trạng kho lưu trữ

Ngày đánh giá: **9 tháng 12 năm 2026**. Mốc cơ sở ban đầu: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Các bản sửa lỗi và lần xác thực ứng viên sau đó sử dụng các nhánh được xác định riêng như mô tả bên dưới; đây **không phải** là chứng nhận hậu sửa lỗi duy nhất, sạch cho mọi bài hướng dẫn.

Đánh giá tuân theo `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, và `TROUBLESHOOTING.md`. Sparse checkout loại trừ các tệp được tạo `translations/` và `translated_images/`. Các sửa lỗi chỉ nhắm đến nguồn tiếng Anh; bản dịch chương trình học được tạo cần đồng bộ lại qua Co-op Translator. Giữ nguyên tác giả hiện có, lời cảm ơn, giấy phép và chỗ trống bài tập của người học.

## 1. Tóm tắt điều hành

**Tình trạng tổng thể: 5/10, tạm thời.** Đây là nhận định của người bảo trì, không phải điểm chất lượng thống kê. Thực thi, độ chính xác kỹ thuật, liên kết, xác thực bảo mật và tự động hóa bảo trì đều được chấm từ 1/2: đã xác minh các cải thiện đáng kể, nhưng chưa lĩnh vực nào được xác nhận hoàn toàn. Không được diễn giải điểm số này như sự chấp thuận phát hành.

Nhật ký thực thi ban đầu ghi nhận **51 notebook: 20 chạy đạt, 22 thất bại và 9 bị chặn do không có R**. Trong số 42 notebook Python, ban đầu có 20 notebook chạy hoàn tất; các bài tập trống cũng được tính trong những số liệu thô này. Các lần chạy lại có mục tiêu sau đó đã xác minh các lời giải được sửa, cấu trúc bài khởi đầu được khôi phục, dự đoán Flask thực tế, suy luận ONNX, ứng dụng trắc nghiệm và điều hướng Docsify. Một bài khởi đầu trống chạy đạt chỉ là kiểm tra khói/thực thi trình phân tích cú pháp, không phải hoàn thành bài học.

Đã mở chín PR sửa lỗi tập trung. Sau đó GitHub báo cả chín PR đã được hợp nhất; các lần hợp nhất đó diễn ra ngoài các lệnh hợp nhất của phiên này. Tất cả 25 PR mở từ trước đều được đánh giá có kiểm tra head; hai đánh giá thời gian chạy được cập nhật sau khi các lượt thực thi kéo dài hoàn tất. Bảy issue ban đầu vẫn mở, kèm các hướng xử lý và bình luận dự thảo bên dưới.

### 10 rủi ro và quyết định còn tồn đọng hàng đầu

1. **Rò rỉ dữ liệu trong đánh giá:** dữ liệu phân loại được lấy mẫu lại trước khi chia tập huấn luyện/kiểm thử trong mã nguồn ban đầu. #1069 là chỉnh sửa quan trọng; việc xác thực Python kết hợp với #1070 đã đạt, nhưng vẫn cần người bảo trì đánh giá.
2. **Xác nhận liên ngôn ngữ chưa đầy đủ:** chín notebook R và chín mã nguồn Rmd chưa được thực thi/hay kết xuất. Không thể chứng nhận tính tương thích của gói R và HTML do R tạo ra từ các lần chạy Python.
3. **API tăng cường học tập cũ:** #Lời giải Gymnasium trong 1087 chạy được, nhưng việc chuyển đổi vẫn là một PR chức năng hiện có cần được đánh giá. Một lần chạy ngẫu nhiên đạt trung bình 190.17 điểm thưởng; điều đó không chứng minh CartPole-v1 đã được giải.
4. **Danh sách tồn đọng bảo mật chưa xử lý:** mốc cơ sở có 26 cảnh báo Dependabot và 60 cảnh báo quét mã. Các lần kiểm tra sạch cục bộ ở một số môi trường được chọn không đóng các cảnh báo đó, cũng không xác lập mức an toàn trên toàn kho lưu trữ.
5. **HTML R được tạo:** 57 cảnh báo quét mã liên quan đến HTML R được tạo/và nội dung nhà cung cấp. Hãy tạo lại bằng bộ công cụ R được hỗ trợ rồi quét lại; không chỉnh sửa thủ công các thư viện/đã rút gọn đi kèm.
6. **Điều kiện tiên quyết về dữ liệu bên ngoài:** các lời giải đánh giá khách sạn cần bộ dữ liệu Kaggle được lấy riêng và các tệp phát sinh. Không có yêu cầu xác thực, cấp phép hay tải bộ dữ liệu nào bị bỏ qua.
7. **Ngữ nghĩa ARIMA:** tần suất/tương thích tensor đã được sửa, nhưng trục chân trời dự báo trong README/vẫn còn điểm cần chỉnh sửa trong #1072, đây là quyết định đánh giá riêng. Không hợp nhất bảng mục tiêu bổ sung trong #1065.
8. **Nợ liên kết còn tồn đọng:** ban đầu có 29 đích bên ngoài duy nhất trả về 404/hoặc 410 và 32 đích không thể xác minh. Mười một điểm cuối trắc nghiệm R đã ngừng hoạt động được thay thế, nhưng chưa chạy lại toàn bộ lượt rà soát liên kết trên một bản sửa đổi kết hợp cuối cùng duy nhất.
9. **Cổng tự động hóa chưa đầy đủ:** các quy trình xây dựng hiện tại không xác nhận đủ mọi lời giải Python/R, điều kiện tiên quyết về bộ dữ liệu và liên kết trên mỗi PR. Tính năng tự động hợp nhất của kho lưu trữ đã bị tắt; không có hành vi lách qua tính năng này.
10. **Nguồn gốc phát hành vẫn dùng tạo phẩm mẫu:** kết nối đầu ra SLSA đã được sửa, nhưng quy trình vẫn tạo các tạo phẩm giữ chỗ. Người bảo trì cần chọn các đối tượng phát hành thực tế hoặc loại bỏ mẫu không sử dụng.

### Môi trường và phạm vi kiểm tra

| Khu vực | Kết quả đo được |
|---|---|
| Python | Môi trường Python 3.11.14 cô lập; thực thi mã nguồn trong các bản sao dùng một lần |
| Ngăn xếp cốt lõi đã kiểm tra | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Các môi trường chạy khác đã kiểm tra | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / container | `Rscript` không khả dụng; Linux engine của Docker không khả dụng. Không khẳng định đã xây dựng bằng R 4.x hay devcontainer |
| Tính toàn vẹn của trắc nghiệm | 52 ID trắc nghiệm tiếng Anh, 156 câu hỏi, chính xác một khóa đáp án cho mỗi câu |
| Danh mục liên kết | 1.409 lượt xuất hiện liên kết được trích xuất; 570 URL bên ngoài duy nhất: 509 truy cập thành công, 29 HTTP 404/410, 32 bị chặn/chưa xác minh; bốn đích nội bộ thực sự bị thiếu |
| Docsify | Đã kết xuất phiên bản 4.13.1; sidebar gốc có 19 liên kết; điều hướng bài học regression-tools được kết xuất với 15 liên kết sidebar và ID trắc nghiệm 9/10 |
| Đánh giá nội dung | Đánh giá kỹ thuật có mục tiêu về lỗi, API, thứ tự đánh giá, ngữ nghĩa dự báo và trắc nghiệm; không phải xác minh độc lập toàn diện mọi phát biểu trong văn xuôi, biểu đồ hay ghi công tác giả |

Phụ thuộc/danh mục import bao gồm các trợ giúp Python và ô notebook, tệp kê khai requirements của Python, cả hai tệp kê khai npm/các tệp khóa và khai báo thư viện R. Các số liệu và API lỗi thời bên dưới đáng tin cậy hơn việc cho rằng mọi phụ thuộc được khai báo đều được khóa phiên bản hoặc kiểm thử độc lập.

## 2. Kết quả theo từng bài học

Bảng phân biệt lời giải đã thực thi với bài khởi đầu có bài tập. **R bị chặn** có nghĩa là cả notebook R lẫn Rmd tương ứng đều chưa được xác nhận. **N/A** có nghĩa là bài học đó không có notebook tương ứng, không có nghĩa là văn xuôi của bài đã được chứng nhận độc lập.

Cột liên kết hỏng đếm các đích bên ngoài duy nhất trả về 404/hoặc 410 trong ảnh chụp ban đầu thuộc cây thư mục của bài học đó. Số 0 không loại trừ yêu cầu bị chặn, nội dung soft-404, liên kết chung đến trang chủ trắc nghiệm hoặc đích nội bộ bị thiếu. Tất cả 26 cặp README bài học tiếng Anh và trắc nghiệm được đánh giá đã được sửa và đối chiếu với tiêu đề trực tiếp trong #1097.

| Bài học | Lượt chạy (Python/R) | Vấn đề độ chính xác / Giới hạn | API lỗi thời | Liên kết hỏng, mốc cơ sở | Hành động |
|---|---|---|---|---:|---|
| 1. Giới thiệu về ML | N/A / N/A | Ba khái niệm trong trắc nghiệm cần diễn đạt chính xác hơn; không khẳng định mọi ML đều mô phỏng bộ não | Không xác lập được vấn đề nào qua đánh giá văn bản có mục tiêu | 0 | #1104 thay đổi bốn câu trắc nghiệm tiếng Anh |
| 2. Lịch sử ML | N/A / N/A | Không xác lập được lỗi kỹ thuật nào qua đánh giá có mục tiêu; các khẳng định lịch sử chưa được đối chiếu lại toàn diện với nguồn | N/A | 0 | Đã sửa liên kết trắc nghiệm; tiếp tục đánh giá nội dung |
| 3. Tính công bằng | N/A / N/A | Các thay thế tài nguyên về AI có trách nhiệm đã được xác minh độc lập | Các đích tài nguyên đã ngừng hoạt động | 0 | #1046 đã được đánh giá; chính sách kho lưu trữ từ chối tự động hợp nhất |
| 4. Các kỹ thuật ML | N/A / N/A | Không xác lập được lỗi có mục tiêu; đây không phải chứng nhận độ chính xác toàn diện | N/A | 0 | Đã sửa liên kết trắc nghiệm |
| 5. Công cụ hồi quy | Lời giải đạt; kiểm tra khói bài khởi đầu được khôi phục cũng đạt / R bị chặn | Bài khởi đầu trống phải vẫn là bài tập, không phải bản sao của lời giải | Không có vấn đề nào cản trở lời giải Python | 1 | #1096 đã hợp nhất; vẫn cần xác thực R |
| 6. Dữ liệu hồi quy | Bài khởi đầu Python/lời giải đạt / R bị chặn | Không xác lập được lỗi thực thi mới | Không tìm thấy API Python nào gây cản trở | 0 | Duy trì sự khác biệt giữa đầu ra lời giải và bài tập cho người mới |
| 7. Hồi quy tuyến tính / đa thức | Python đạt / R bị chặn | Thay thế được đề xuất trong #1057 trỏ đến phần biến đổi log | Liên kết tài nguyên, không phải API mô hình | 3 | Đã đăng đề xuất neo nội tuyến cho đa thức; #1048 xử lý một số liên kết R/và hình ảnh |
| 8. Hồi quy logistic | Python đạt / R bị chặn | Không xác lập được lỗi thực thi mới | Đích tài liệu pandas đã bị xóa cần được thay bằng đích phù hợp chính xác | 1 | Giữ nguyên ngữ nghĩa mô hình; hoàn tất việc xác nhận R/và liên kết |
| 9. Ứng dụng web UFO | Lời giải đạt; kiểm tra khói bài khởi đầu đạt / N/A | Dự đoán thực tế/các kiểm thử thứ tự đặc trưng đạt sau khi/sửa xác thực và thiết lập; không khẳng định về độ chính xác | Các cảnh báo vẫn còn trong notebook huấn luyện không thay đổi | 0 | #1096 và #1100 đã hợp nhất |
| 10. Giới thiệu về phân loại | Lời giải đạt; cũng đã chạy lại với các sửa lỗi ứng viên / R bị chặn | SMOTE phải được áp dụng sau khi chia dữ liệu gốc; cần tạo lại CSV đã cân bằng cũ | Chỉnh sửa thứ tự đánh giá, không chỉ sửa cú pháp | 2 | #1069 được đánh giá; bốn lần chạy lời giải Python kết hợp đều đạt |
| 11. Các bộ phân loại đầu tiên | Bản cơ sở thất bại; lời giải ứng viên đạt / R bị chặn | Giữ ý định OvR tường minh đồng thời bỏ đối số không còn được khuyến nghị | Đã loại bỏ `multi_class` | 3 | #1070 + #Lần chạy kết hợp 1069 đạt; không phải CI độc lập trên nhánh đầu PR |
| 12. Các bộ phân loại khác | Lời giải đạt; lần chạy lại ứng viên cũng đạt / R bị chặn | Kế thừa vấn đề thứ tự đánh giá/dữ liệu phân loại | Không xác lập được API riêng nào gây cản trở | 2 | #1069; R và các liên kết nguồn vẫn cần được xác nhận |
| 13. Phân loại ứng dụng | Lời giải đạt; suy luận ONNX gốc và trên trình duyệt đều đạt / N/A | Cùng mối lo rò rỉ dữ liệu; kiểm tra khói suy luận không phải xác thực độ chính xác | Môi trường chạy CDN của trình duyệt hiện có cũng đã tải mô hình | 0 | #1069 được đánh giá; vector nước tương tạo ra kết quả `japanese` ở cả hai môi trường chạy |
| 14. Trực quan hóa phân cụm | Bản cơ sở thất bại; lời giải đầy đủ đã sửa đạt / R bị chặn | Chỉ tính tương quan trên các đặc trưng số | `corr` kiểu dữ liệu hỗn hợp; seaborn `FacetGrid(size=...)` | 3 | #1098 đã hợp nhất; các/bất biến của biểu đồ số đã đạt |
| 15. K-means | Bản cơ sở thất bại; lời giải đầy đủ đã sửa đạt / R bị chặn | Notebook kiểm thử phân loại nhầm một biến mục tiêu liên tục; không chủ động thiết kế lại | seaborn theo vị trí `lineplot`; ô văn xuôi bị đánh dấu là Python | 2 | #1098 đã hợp nhất; các kiểm tra/cụm khuỷu tay đã đạt; người kiểm thử cần quyết định mô hình hóa |
| 16. Giới thiệu NLP | N/A / N/A | Cần cài đặt tài nguyên NLTK cùng với các gói Python | Kho ngữ liệu/điều kiện tiên quyết về tài nguyên | 0 | Không được xem việc cài gói là cài đặt kho ngữ liệu |
| 17. Các tác vụ NLP | N/A / N/A | Không có khẳng định thực thi có mục tiêu cho các ví dụ chỉ gồm văn xuôi | Kho ngữ liệu bên ngoài đã ngừng hoạt động/đích tài nguyên | 1 | Chọn lọc phương án thay thế tài nguyên |
| 18. Dịch thuật / phân tích cảm xúc | Bản cơ sở thiếu văn bản cục bộ; cả sáu ô lời giải sau đó đều đạt khi có đủ điều kiện tiên quyết / N/A | Sách thuộc phạm vi công cộng + `punkt_tab` là bắt buộc; dịch vụ dịch thay thế trả về giới hạn tốc độ | Đã loại bỏ `TextBlob.translate()` trong văn xuôi | 0 | #1071/#1062 đã được đánh giá; việc phê duyệt phụ thuộc vẫn chưa được giải quyết riêng tư |
| 19. Đánh giá khách sạn 1 | Kiểm tra khói bài khởi đầu đạt; lời giải bị chặn do điều kiện tiên quyết / N/A | Cần bộ dữ liệu Kaggle; lời giải đầy đủ chưa được xác nhận | Không thể kết luận về API ngoài trở ngại dữ liệu | 0 | #1096 đã hợp nhất; cần lấy bộ dữ liệu được phép sử dụng rồi chạy lại |
| 20. Đánh giá khách sạn 2 | Kiểm tra khói bài khởi đầu đạt; ba lời giải bị chặn do điều kiện tiên quyết / N/A | Nguồn/cần dữ liệu khách sạn đã lọc; độ chính xác đầu ra chưa được xác minh | Không thể kết luận về API ngoài trở ngại dữ liệu | 0 | #1096 đã hợp nhất; thực thi tất cả các giai đoạn sau khi chuẩn bị dữ liệu được phép |
| 21. Giới thiệu chuỗi thời gian | Bản cơ sở thất bại; lời giải đã sửa đầy đủ đạt trong 46.25 giây / N/A | Đã xác minh bảo toàn chính xác đầu vào 26.304 hàng | Tần suất theo giờ viết hoa | 0 | #1101 đã hợp nhất; đã bao gồm mọi bản sao trợ giúp |
| 22. ARIMA | Bản cơ sở thất bại; lời giải tương thích đầy đủ đạt trong 581.67 giây / N/A | Chân trời dự báo/trong văn xuôi/vấn đề về trục vẫn cần giải quyết riêng; MAPE được báo cáo phụ thuộc vào lần chạy | `H` tần suất, đã loại bỏ `as_matrix` | 0 | #1101 đã hợp nhất; #1072 đã được đánh giá, #1065 yêu cầu thay đổi |
| 23. SVR | Bản cơ sở thất bại; lời giải đạt trong 45.81 giây / N/A | Notebook đang hoạt động cố ý dừng ở `x_train, y_train = None`; không phải lỗi của lời giải hoàn chỉnh | Đã loại bỏ `as_matrix`, mặc định theo giờ | 0 | #1101 đã hợp nhất; cảnh báo tên đặc trưng vẫn còn |
| 24. Học Q | Bản cơ sở thất bại; cả hai lời giải ứng viên đều đạt / N/A | Chính 78.5 giây, bài tập 156.9 giây; thời gian và đầu ra ngẫu nhiên không phải bảo đảm xác định | Đã loại bỏ `np.float`; thụt lề README | 0 | #1088 đã được đánh giá với bằng chứng chạy đầy đủ cuối cùng |
| 25. Gym | Bản cơ sở thất bại; lời giải ứng viên đầy đủ đạt trong 1.207,9 giây / N/A | 100.000 lượt huấn luyện; phần thưởng đánh giá trung bình 190.17/100 lượt đánh giá, không khẳng định đã giải được tác vụ | Gym sang Gymnasium; API reset/step/và render | 1 | #1087 đã được đánh giá; gộp chung #1082; giao diện người dùng máy tính chưa được kiểm tra |
| 26. Ứng dụng thực tế | N/A / N/A | Không xác lập được lỗi kỹ thuật có mục tiêu | Triển khai đã ngừng hoạt động/tài nguyên phân đoạn | 2 | Đã sửa liên kết trắc nghiệm; việc chọn lọc tài nguyên vẫn còn |
| Phần bổ sung gỡ lỗi | N/A / N/A | Không có cặp trắc nghiệm tiếng Anh được xác định; không tự tạo hay dùng lại ID đánh giá không liên quan | N/A | 0 | Chủ sở hữu chương trình học cần quyết định đây là bài học có đánh giá hay phần bổ sung không đánh giá |
| Phần bổ sung: kiến thức cơ bản về PyTorch | Toàn bộ notebook chạy thành công trong 18,6 giây / N/A | Việc thực thi không phải là chứng nhận đầy đủ về nội dung sư phạm/nội dung | Không có API gây cản trở trong PyTorch đã kiểm thử | Xem danh mục ở thư mục gốc | Giữ riêng, không gộp với 26 bài đánh giá ML cổ điển |

Cả 27 tệp/README phần bổ sung của bài học đều có dấu hiệu về bài tập/thử thách/đánh giá hoặc kiểm tra kiến thức. Kiểm tra cấu trúc này không chứng minh chất lượng hay mức độ đầy đủ của từng bài tập. Điều hướng ở thư mục gốc liệt kê 25 bài học được đánh số và hai phần bổ sung, trong khi kho lưu trữ mô tả 26 bài học được đánh giá; hãy làm rõ cách trình bày đó mà không thay đổi phần ghi công của tác giả hay tự tạo thêm bài đánh giá.

### Kiểm tra ứng dụng

Bản sửa Flask có mười bài kiểm thử tập trung, dùng mô hình được huấn luyện từ notebook lời giải thực tế trong cây dữ liệu tạm thời. Các bài kiểm thử bao gồm đầu vào hợp lệ/được sắp xếp lại/đặc trưng thập phân, số lượng chính xác, thiếu/thừa/trùng lặp/không phải số/không hữu hạn/đầu vào ngoài phạm vi, các ranh giới bao gồm cả hai đầu, vị trí mô hình khi chạy từ thư mục làm việc khác, hướng dẫn khi thiếu mô hình và khởi động trực tiếp không ở chế độ gỡ lỗi. Tệp pickle cũ được theo dõi trong kho không bị thay thế hay giới thiệu như một mô hình có thể dùng ở nơi khác.

Mô hình ONNX phân loại đã áp dụng được tải bằng ONNX Runtime 1.32.0 và trả về `thai` với đầu vào thử nhanh là vectơ không float32 có hình dạng `(1, 380)`. Ứng dụng trình duyệt thực tế cũng tải runtime từ CDN/mô hình: chọn nước tương cho kết quả `japanese`, khớp với suy luận gốc khi đặt đặc trưng 327. Chọn trống tạo thông báo xác thực như mong đợi, không ghi nhận lỗi suy luận nào. Đây là các kiểm tra nhanh về tải/đầu vào/đầu ra và giao diện người dùng, không phải xác thực độ chính xác hay mọi tổ hợp đầu vào.

## 3. Phân loại vấn đề

Cả bảy vấn đề đang mở đều được truy xuất bằng `gh issue list --state open --limit 500` cùng các trường có cấu trúc. Cả bảy đều hợp lệ ở mốc cơ sở ban đầu có liên quan; không vấn đề nào bị âm thầm đóng vì đã lỗi thời hoặc gắn nhãn đã sửa chỉ vì có PR ứng viên.

Các bình luận sau đây là bản nháp, chưa được đăng lên vấn đề. Nhãn là đề xuất, không khẳng định rằng nhãn đã được áp dụng. Không đưa thông tin về lỗ hổng vào các bình luận vấn đề công khai này.

| # | Tiêu đề | Danh mục | Tình trạng tái hiện / trạng thái | Hành động đề xuất |
|---|---|---|---|---|
| #1084 | Liên kết tập dữ liệu bài tập bị hỏng (Giấy phép Poetic / Emily Dickinson) | Liên kết hỏng / điều kiện tiên quyết về dữ liệu | Hợp lệ; điểm cuối thay thế của PoetryDB trả về 446 bản ghi bài thơ và kiểm tra nhanh cảm xúc cục bộ thành công | Liên kết #1085; người bảo trì xem xét, sau đó đóng khi đã gộp/đã xác nhận |
| #1081 | 8-Tăng cường/2-Gym đã lỗi thời | Lỗi / phụ thuộc | API cũ hợp lệ đang lỗi; #ứng viên 1087 thực thi hoàn toàn | Hợp nhất #1087/#1082; không tự động gộp bản chuyển đổi |
| #1063 | 7-Chuỗi thời gian/2-Lỗi ARIMA | Nội dung / tính đúng đắn của dự báo | Vấn đề hợp lệ về chân trời/biểu đồ, độc lập với khả năng tương thích pandas đã sửa | Xem xét #1072; ưu tiên hơn #1065; giữ mở cho đến khi xác minh bản sửa ngữ nghĩa |
| #1061 | không tìm thấy hàm translate trên textblob | Lỗi / API đã bị loại bỏ | Hợp lệ với TextBlob hiện tại; bản thay thế đề xuất gặp giới hạn tốc độ | Hợp nhất #1071/#1062; quyết định về phụ thuộc vẫn đang được xem xét riêng |
| #1059 | multi_class được dùng trong hướng dẫn đã bị sklearn 1.5 ngừng hỗ trợ | Lỗi / API đã bị loại bỏ | Lời giải hiện tại không chạy được; ứng viên OvR tường minh chạy thành công | Xem xét #1070 với #1069; ưu tiên hơn #1060 |
| #1056 | Liên kết ví dụ hồi quy đa thức đã lỗi thời | Liên kết hỏng | Hợp lệ; trang mới đề xuất khắc phục được nhưng mục con không đúng | Áp dụng đề xuất nội tuyến trên #1057; phù hợp làm tác vụ tài liệu nhỏ, đã có PR đang hoạt động |
| #1055 | SMOTE trước khi train_test_split làm sai lệch đánh giá | Nội dung / tính đúng đắn của đánh giá | Hợp lệ; mẫu tổng hợp không được đưa vào phân phối kiểm thử | Xem xét #1069, tạo lại dữ liệu và xem xét các chỉ số; thay đổi mô hình không phù hợp làm vấn đề đầu tiên cho người mới |

**Bản nháp cho #1084:** “Cảm ơn bạn đã báo cáo. Liên kết kho ngữ liệu của bài tập cần được thay thế. Tôi đã kiểm tra điểm cuối PoetryDB được đề xuất trong #1085: JSON có tiêu đề và các dòng thơ, đồng thời tệp đã lưu/ví dụ phân tích cảm xúc TextBlob chạy được. Vui lòng xem xét bản thay thế tập trung này; vấn đề nên được giữ mở cho đến khi cập nhật bài tập được gộp và xác nhận.”

**Bản nháp cho #1081:** “Đã xác nhận với các phụ thuộc hiện tại. Toàn bộ lời giải #1087 hiện chạy được với Gymnasium, bao gồm 100.000 lượt huấn luyện và đầu ra GIF trong môi trường không giao diện. Điều này xác nhận khả năng thực thi, không xác nhận điểm số tác vụ đã giải được hay kết xuất trên máy tính để bàn. Vui lòng hợp nhất các thay đổi chồng lấn của #1082 và chỉ đóng vấn đề này sau khi bản chuyển đổi được xem xét và gộp.”

**Bản nháp cho #1063:** “Đã xác nhận. Các sửa đổi tương thích trong #1101 không tự giải quyết ngữ nghĩa về mục tiêu dự báo và biểu đồ trong README. #1072 giải quyết các mối lo ngại đó; #1065 thay vào đó bổ sung thêm một mục tiêu cho chân trời ba bước. Vui lòng xác minh chân trời 1 và 3, đồng thời giữ README và lời giải nhất quán trước khi đóng vấn đề này.”

**Bản nháp cho #1061:** “Đã xác nhận: TextBlob hiện tại không còn cung cấp translate(). #1071 đưa ra một phụ thuộc dịch thuật riêng, trong khi #1062 khiến lệnh gọi cũ không thể thực thi. Yêu cầu thay thế trực tiếp bị giới hạn tốc độ trong quá trình xem xét, nên không thể báo cáo là đã được xác thực đầy đủ. Vui lòng thống nhất phương án dịch vụ tùy chọn được hỗ trợ trước khi đóng vấn đề này.”

**Bản nháp cho #1059:** “Đã xác nhận trong môi trường scikit-learn hiện tại. Khi áp dụng #1070 cùng với phần sửa thứ tự đánh giá riêng trong #1069, cả bốn lời giải phân loại Python đều chạy được. Đây là bằng chứng từ bản vá kết hợp, không phải CI độc lập ở đầu PR. Vui lòng xem xét thay đổi OneVsRestClassifier tường minh thay vì giữ lại lệnh gọi chính đã lỗi thời.”

**Bản nháp cho #1056:** “Đã xác nhận. Trang thay thế được đề xuất trong #1057 tồn tại, nhưng đoạn được liên kết lại dẫn đến phần biến đổi log thay vì ví dụ đa thức. Đề xuất nội tuyến hiện trỏ đến mục polynomial-regression-examples đang hoạt động. Vui lòng áp dụng chỉnh sửa tập trung này và để các bản dịch được tạo tự đồng bộ lại từ tiếng Anh.”

**Bản nháp cho #1055:** “Đã xác nhận. Chia dữ liệu sau khi tái lấy mẫu làm sai lệch phân phối đánh giá. #1069 chuyển việc tái lấy mẫu sang dữ liệu huấn luyện; cả bốn notebook lời giải Python đều chạy được cùng với #1070. Vui lòng tạo lại CSV đã làm sạch ban đầu, chưa mất cân bằng, thay vì dùng lại tạo tác đã được cân bằng trước đó, rồi xem xét các chỉ số trên tập giữ lại trước khi đóng vấn đề này.”

## 4. Xem xét pull request

Danh mục ban đầu dùng `gh pr list --state open --limit 200`. Cả 25 PR hiện có đã được xem xét về phạm vi, bản sửa đổi nhánh head, các bước kiểm tra, CLA, xung đột, trạng thái gộp, bản dịch được tạo và thời gian tồn tại. Chỉ gửi đánh giá sau khi xác nhận PR vẫn mở ở nhánh head đã kiểm tra; điểm neo đa thức sai đã nhận được đề xuất nội tuyến thực tế trên GitHub./trạng thái gộp, bản dịch được tạo và thời gian tồn tại. Chỉ gửi đánh giá sau khi xác nhận PR vẫn mở ở nhánh head đã kiểm tra; điểm neo đa thức sai đã nhận được đề xuất nội tuyến thực tế trên GitHub.

Cột CI bên dưới chứa các bước kiểm tra GitHub báo cáo trong ảnh chụp trạng thái đã ghi nhận. CLA hoặc CodeQL đạt không đồng nghĩa với việc notebook đã được thực thi. Siêu dữ liệu gộp ban đầu cho biết có thể gộp nhưng đang bị chặn/do yêu cầu xem xét; các phản hồi danh sách về sau đôi khi trả về `UNKNOWN`, điều này không chứng minh rằng xung đột hoặc cổng yêu cầu xem xét đã biến mất.

Tuổi PR và số ngày không hoạt động được tính theo ngày lịch UTC đến ngày 9 tháng 12 năm 2026, dựa trên thời điểm tạo/và cập nhật được ghi nhận trước khi đăng các đánh giá này. Đây không phải số giờ đã trôi qua, cũng không phải lý do để tự động đóng một bản sửa hợp lệ.

<!-- PR_TABLE -->

| # | Tiêu đề | Tuổi / ngày không hoạt động | Ảnh chụp CI | Rủi ro | Quyết định / đánh giá thực tế |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Sửa np.float đã bị loại bỏ và lỗi thụt lề trong 1-QLearning | 8 / 8 | giấy phép/cla: SUCCESS | Thay đổi bài học về chức năng | Ứng viên đầy đủ đã chạy thành công; con người xem xét; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Chuyển bài học 2-Gym từ Gym cũ sang Gymnasium | 8 / 8 | giấy phép/cla: SUCCESS | Chuyển đổi chức năng; việc học không mang tính tất định | Ứng viên đầy đủ đã chạy thành công; hợp nhất #1082; con người xem xét; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Sửa tải dữ liệu theo giờ trên pandas 3 | 8 / 8 | giấy phép/cla: SUCCESS | Mức độ bao phủ tương thích một phần | Đề xuất đóng; đã bị thay thế bởi PR đã gộp #1101; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Khôi phục kho ngữ liệu thơ có thể tải xuống cho bài tập phân tích cảm xúc NLP | 13 / 13 | giấy phép/cla: SUCCESS | Thay đổi nhỏ về tài liệu tài nguyên dữ liệu | Điểm cuối/đã kiểm tra cảm xúc cục bộ; cần quyết định của người bảo trì; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Cập nhật mã trong readme về phân cụm | 19 / 19 | giấy phép/cla: SUCCESS | Phạm vi quy trình hỗn hợp; notebook không hợp lệ | Yêu cầu thay đổi; tách riêng/loại bỏ thay đổi bị thay thế; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Chuyển các ví dụ Gym sang Gymnasium | 31 / 18 | giấy phép/cla: QUEUED | Chuyển đổi chức năng bị chồng lấn | Hợp nhất với #1087; nhánh head riêng chưa được thực thi; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | bảo trì(bản địa hóa): đồng bộ bản dịch với các thay đổi nguồn mới nhất | 33 / 32 | Phân tích (hành động): SUCCESS; Phân tích (javascript-typescript): SUCCESS; Phân tích (python): SUCCESS; giấy phép/cla: QUEUED; CodeQL: SUCCESS | Bản dịch được tạo; nằm ngoài phạm vi chỉnh sửa | Người bảo trì bản dịch xem xét; không tự động gộp; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Sửa mục tiêu dự báo ARIMA và các trục biểu đồ | 33 / 0 | Phân tích (hành động): SUCCESS; Phân tích (javascript-typescript): SUCCESS; Phân tích (python): SUCCESS; CodeQL: SUCCESS; giấy phép/cla: SUCCESS | Tính đúng đắn của dự báo | Đề xuất xác thực chân trời/biểu đồ; con người xem xét; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Thay API dịch TextBlob đã bị loại bỏ | 33 / 0 | Phân tích (hành động): SUCCESS; Phân tích (javascript-typescript): SUCCESS; Phân tích (python): SUCCESS; CodeQL: SUCCESS; giấy phép/cla: SUCCESS | Dịch vụ mới/phụ thuộc; giới hạn tốc độ lúc chạy | Thay đổi được đề xuất; đang chờ quyết định riêng về phụ thuộc; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Thay tham số LogisticRegression đã lỗi thời multi_class tham số | 33 / 0 | Phân tích (hành động): SUCCESS; Phân tích (javascript-typescript): SUCCESS; Phân tích (python): SUCCESS; CodeQL: SUCCESS; giấy phép/cla: SUCCESS | API đã bị loại bỏ; giữ nguyên ngữ nghĩa OvR | Các lượt chạy Python kết hợp đều thành công; con người xem xét; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Chỉ áp dụng SMOTE sau khi chia dữ liệu huấn luyện và kiểm thử | 33 / 0 | Phân tích (hành động): SUCCESS; Phân tích (javascript-typescript): SUCCESS; Phân tích (python): SUCCESS; CodeQL: SUCCESS; giấy phép/cla: SUCCESS | Rò rỉ dữ liệu đánh giá / các chỉ số | Các lượt chạy Python kết hợp đều thành công; con người/R xem xét; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Sửa bảng đầu ra và biểu đồ trong bài học ARIMA | 33 / 33 | giấy phép/cla: SUCCESS | Mục tiêu thứ tư không chính xác | Yêu cầu thay đổi; ưu tiên #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Sửa ví dụ TextBlob translate trong 3-Translation-Sentiment | 35 / 33 | giấy phép/cla: SUCCESS | Bài tập vẫn không thể thực thi | Hợp nhất phương án được hỗ trợ với #1071; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Sửa lỗi: multi_class lỗi tham số đã lỗi thời | 38 / 32 | giấy phép/cla: SUCCESS | Vẫn giữ lệnh gọi chính đã lỗi thời | Yêu cầu thay đổi; ưu tiên #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Sửa liên kết ví dụ hồi quy đa thức bị hỏng (#1056) | 41 / 33 | giấy phép/cla: SUCCESS | Đích đến là mục con sai | Yêu cầu thay đổi; đã đăng đề xuất thay thế nội tuyến; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | giấy phép/cla: QUEUED | Dự án thư mục gốc không liên quan, chưa tích hợp | Đề xuất đóng hoặc gửi đề xuất riêng có phạm vi rõ ràng; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Sửa notebook trống bằng cách khôi phục cấu trúc JSON hợp lệ (#1010) | 62 / 33 | giấy phép/cla: QUEUED | Lời giải hoàn chỉnh thay thế bài tập dành cho người học | Đề xuất đóng; đã bị thay thế bởi #1096; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Sửa đường dẫn hình ảnh và liên kết bị hỏng trong notebook lời giải R | 63 / 33 | giấy phép/cla: SUCCESS | Liên kết tài liệu trong mã nguồn R | Đề xuất cập nhật nhánh cơ sở; không thể kết xuất R; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Trỏ liên kết STAT 501 Polynomial Regression Examples đến trang hiện tại | 72 / 33 | giấy phép/cla: SUCCESS | Bản dịch được tạo; mục con sai | Yêu cầu thay đổi; hợp nhất bản sửa tiếng Anh; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Thay liên kết Microsoft Responsible AI đã ngừng hoạt động | 72 / 26 | giấy phép/cla: SUCCESS | Thay đổi liên kết tài nguyên đơn giản | Từ chối tự động gộp có điều kiện; cần quyết định của người bảo trì; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | sửa pandas đã lỗi thời as_matrix cách dùng | 88 / 33 | giấy phép/cla: SUCCESS | Một phần/thay đổi hàm trợ giúp trùng lặp | Đề xuất đóng; đã bị thay thế bởi #1101; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Thêm hướng dẫn bắt đầu nhanh GitHub Codespaces và lộ trình các nhánh chương trình học vào README | 88 / 33 | giấy phép/cla: THÀNH CÔNG | Bổ sung đáng kể phần thiết lập/lộ trình | Đề xuất tách riêng/làm rõ yêu cầu; chủ sở hữu xem xét; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | sửa(tài liệu): cập nhật định dạng văn bản trong notebook 2-Regression tools | 90 / 33 | giấy phép/cla: ĐANG XẾP HÀNG | Ví dụ hoàn chỉnh thay thế phần khởi đầu | Đề xuất đóng; đã bị thay thế bởi #1096; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Thay as_matrix() bằng to_numpy() cho mảng | 121 / 33 | giấy phép/cla: THÀNH CÔNG | Thay đổi helper trung tâm bị trùng lặp | Đề xuất đóng; đã bị thay thế bởi #1101; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Thay as_matrix() bằng to_numpy() để tương thích | 121 / 33 | giấy phép/cla: THÀNH CÔNG | Chỉ có một helper cục bộ | Đề xuất đóng; đã bị thay thế bởi #1101; [BÌNH LUẬN](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Các thao tác hợp nhất

Lần thử hợp nhất duy nhất được bảo vệ bằng điều kiện `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, sau khi kiểm tra phạm vi hẹp và các đích thay thế. GitHub từ chối vì tính năng tự động hợp nhất chưa được bật cho kho lưu trữ này. Sau đó không có thao tác hợp nhất tức thời, API hợp nhất thay thế, force push hay bỏ qua cơ chế bảo vệ nào.

Phiên này không tự động hợp nhất việc di chuyển phiên bản chính, thay đổi quy trình làm việc, PR bản dịch được tạo tự động hay thay đổi mô hình đáng kể nào. Sau đó, GitHub báo cáo các PR sửa lỗi mới mở đã được hợp nhất; trạng thái trực tiếp của chúng được liệt kê bên dưới mà không quy những thao tác hợp nhất bên ngoài đó cho lần đánh giá này.

## 5. Phát hiện và giới hạn về bảo mật

Bản ghi nhạy cảm từ công cụ quét và nghiên cứu về khả năng áp dụng được lưu trong các tạo tác phiên riêng tư. Không có thông tin chi tiết về lỗ hổng nào được đăng trong issue công khai. Bản nháp phân loại riêng tư hướng đến MSRC **không phải** là thông báo tư vấn đã gửi và không khẳng định rằng các phát hiện từ công cụ quét đã được xác thực là lỗ hổng có thể khai thác.

Đường cơ sở có **26 cảnh báo Dependabot đang mở** (3 nghiêm trọng, 8 cao, 13 trung bình, 2 thấp), **60 cảnh báo quét mã đang mở** (43 cao, 17 trung bình), và không có bản ghi cảnh báo quét bí mật nào được trả về trong phản hồi API đã ghi lại. Số lượng từ các công cụ quét khác nhau có thể trùng lặp và không được cộng lại thành số lỗ hổng có thể khai thác riêng biệt. Phản hồi quét bí mật trống không chứng minh rằng không có bí mật nào trong lịch sử.

| Mức độ nghiêm trọng | Khu vực | Phát hiện / trạng thái bằng chứng | Cách khắc phục hoặc bước tiếp theo | PR |
|---|---|---|---|---|
| NGHIÊM TRỌNG / CAO / TRUNG BÌNH / THẤP, do công cụ quét gán | Cảnh báo phụ thuộc | 26 cảnh báo tại đường cơ sở; chưa xác định ảnh hưởng trên toàn kho lưu trữ và việc đóng cảnh báo | Quét lại các đồ thị đã hợp nhất; phân loại riêng tư các cảnh báo còn lại dành riêng cho từng tệp kê khai | #1102 thay thế đồ thị quiz, không phải mọi phụ thuộc trong kho lưu trữ |
| CAO / TRUNG BÌNH, do công cụ quét gán | Quét mã | 60 cảnh báo tại đường cơ sở; 57 liên quan đến HTML R được tạo/nội dung nhà cung cấp | Tạo lại bằng bộ công cụ R được hỗ trợ và quét lại; đánh giá riêng tư các bản ghi còn lại thuộc mã nguồn của dự án | Không loại bỏ hàng loạt hay vá thủ công thư viện đã rút gọn |
| Phát hiện từ kiểm tra phụ thuộc, không phải tuyên bố về khả năng khai thác | Đồ thị npm của quiz | Kiểm tra ban đầu: 41 phát hiện; đồ thị mới có khóa: không có phát hiện nào được báo cáo | Cài đặt sạch, build, lint, kiểm thử tập trung và rà soát toàn bộ trình duyệt đều đạt | #1102 |
| Gia cố mức THẤP | Phạm vi token của quy trình làm việc hiện có | Khóa/Bản build SLSA thiếu phạm vi tối thiểu được khai báo rõ ràng | Job khóa issue chỉ giới hạn quyền ghi issue; quyền mặc định của build được chuyển thành chỉ đọc; giữ nguyên các phạm vi provenance hiện có | #1103 |
| Tính đúng đắn mức THẤP / tính toàn vẹn | Đầu ra quy trình provenance | Bước băm xuất ra một khóa khác với khóa mà bên nhận đầu ra của job sử dụng | Kết nối khóa `digests` được xuất ra và xác minh hàm băm thực tế của tệp | #1103; các đối tượng phát hành thực tế vẫn cần được quyết định |
| Gia cố, chưa xác lập khả năng khai thác từ xa | Hướng dẫn Flask cục bộ | Đầu vào/thiết lập/hành vi debug thiếu ổn định; chỉ ghi nhận việc tải mô hình cục bộ đáng tin cậy | Đặc trưng hữu hạn có tên/được kiểm tra phạm vi, lỗi tường minh, đường dẫn mô hình xác định và khởi động không ở chế độ debug | #1100 |
| Khả năng áp dụng chưa được xác nhận | Phụ thuộc tùy chọn chỉ dùng để xác thực | Phạm vi mở của một thông báo tư vấn cũ tạo ra thêm một cảnh báo; chưa xác định được tính độc hại ở các phiên bản sau | Đã gỡ phần bổ sung mà không chặn thông báo tư vấn; kiểm tra môi trường được khôi phục báo cáo không có phát hiện; giữ lại việc theo dõi riêng tư | Lần đánh giá này không thêm phụ thuộc mới nào từ thử nghiệm đó |
| Chưa xác minh | Công cụ PDF ở thư mục gốc | Kiểm tra npm ở thư mục gốc thất bại với lỗi "must provide string spec" qua cả các lần thử dùng registry được cấu hình và registry trực tiếp | Sửa/tái hiện kiểm tra/đồ thị công cụ riêng; không phải kết quả sạch | Theo dõi của người bảo trì |

Cả năm quy trình làm việc hiện được kiểm tra đều đã tham chiếu action bằng SHA commit. Không xác lập được việc `pull_request_target` sử dụng hoặc nội suy trực tiếp biểu thức sự kiện không đáng tin cậy vào lệnh shell trong phạm vi rà soát mã nguồn giới hạn. Điều này không phải là bảo đảm toàn diện cho các thay đổi quy trình làm việc trong tương lai hay phần bên trong của action bên thứ ba.

Các báo cáo trong môi trường cô lập cuối cùng `pip-audit` không ghi nhận lỗ hổng đã biết **sau khi gỡ phụ thuộc tùy chọn chỉ dùng để xác thực**. Điều đó không chứng minh rằng lần thực thi trước đây an toàn, không xác lập nguồn gốc tạo tác, không kiểm tra mọi cách cài đặt có thể có của người học, cũng không thay thế việc phân loại cảnh báo GitHub. Hãy tạo lại các môi trường xác thực dùng một lần trước khi tiếp tục làm việc với phụ thuộc không đáng tin cậy.

### Định dạng tóm tắt đánh giá bảo mật

Quan sát gia cố đã xác nhận bên dưới có mức độ nghiêm trọng thấp; đây không phải là lỗ hổng có thể khai thác mới được chứng minh. Các bản ghi chỉ xuất hiện trong công cụ quét được giữ riêng với quan sát ở cấp mã nguồn này.

| # | Mức độ nghiêm trọng | Tệp | Dòng | Lỗ hổng | Độ tin cậy |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ THẤP | `.github/workflows/lock.yml` | 10-11, phạm vi đã sửa | Thiếu phạm vi token tối thiểu được khai báo rõ ràng; đã sửa | 10/10 đối với quan sát cấu hình |

Người bảo trì đã chọn "Fix all issues" trong quá trình đánh giá. Các sửa lỗi có phạm vi giới hạn ở trên đã được triển khai; khả năng áp dụng của cảnh báo còn chưa được giải quyết, việc tạo lại R và xác nhận môi trường vẫn được nêu rõ là còn mở, thay vì được trình bày như các lỗ hổng đã khắc phục.

## 6. Đã mở các PR sửa lỗi

Mỗi bản sửa dùng một nhánh riêng/chủ đề và giữ nguyên mẫu PR bản dịch đầy đủ của kho lưu trữ với N/A context. Mã nguồn quiz tiếng Anh trong `quiz-app/src/assets/translations/en.json` không phải là bản dịch gốc được tạo tự động. Không chỉnh sửa các tệp mã nguồn quiz không phải tiếng Anh.

Trạng thái bên dưới là ảnh chụp trực tiếp, không phải cam kết về trạng thái tương lai. Bằng chứng đầy đủ và các giới hạn còn lại nằm trong nội dung từng PR; cần cập nhật báo cáo thay vì ngầm coi mọi thay đổi tiếp theo trong kho lưu trữ đều thuộc lần đánh giá này.

<!-- FIX_PR_TABLE -->

| PR | Chủ đề | Trạng thái trực tiếp | Xác thực |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Khôi phục bốn notebook khởi đầu trống hợp lệ | ĐÃ HỢP NHẤT | Bốn kiểm tra khói bằng nbformat/liên kết/nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Liên kết 26 cặp quiz README tiếng Anh | ĐÃ HỢP NHẤT | 52 tiêu đề trực tiếp/ID; danh sách cho phép chỉ gồm nội dung chính xác |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Khả năng tương thích của pandas trong phân cụm/với seaborn | ĐÃ HỢP NHẤT | Hai lời giải đầy đủ cùng biểu đồ/các bất biến phân cụm |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Sửa liên kết quiz cũ trong mã nguồn R tiếng Anh | ĐÃ HỢP NHẤT | 14 tệp / 22 thay thế; 11 tiêu đề đích trực tiếp |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Đầu vào dự đoán Flask và thiết lập cục bộ | ĐÃ HỢP NHẤT | 10 kiểm thử hồi quy với mô hình thực tế |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Helper chuỗi thời gian/khả năng tương thích của bộ tải | ĐÃ HỢP NHẤT | Năm helper, ba kiểm thử tập trung, ba lời giải đầy đủ |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Quiz Vue/thời gian chạy/đồng bộ với build | ĐÃ HỢP NHẤT | Cài đặt sạch, kiểm tra phụ thuộc, kiểm thử/lint/build và rà soát toàn bộ DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Phạm vi quy trình làm việc và đầu ra provenance | ĐÃ HỢP NHẤT | Quy trình băm Bash thực tế và các bất biến YAML/ghim phiên bản |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Độ chính xác quiz tiếng Anh nhập môn | ĐÃ HỢP NHẤT | Chỉ bốn chuỗi; tính toàn vẹn quiz/lint/build |

Các kết quả chính cần kiểm tra:

- Bốn tệp khởi đầu dung lượng 0 byte được chuyển thành notebook định dạng 4 hợp lệ, trống. Cả bốn đều vượt qua kiểm tra khói bằng nbformat và nbconvert; không sao chép lời giải hoàn chỉnh hay tập dữ liệu bên ngoài vào bài tập.
- Cả 52 đích quiz README tiếng Anh được đánh giá đều trả về HTTP 200 **và tiêu đề H1 quiz như mong đợi**, chứ không chỉ là trang dự phòng SPA. Phần theo dõi mã nguồn R đã sửa 22 chỗ trong 14 tệp và kiểm tra cả 11 tiêu đề đích riêng biệt; phần này không khẳng định đã thực thi R.
- Cả hai lời giải phân cụm đều chạy được sau khi sửa tương quan số, seaborn hiện đại và loại ô. Đã kiểm tra mười giá trị elbow không tăng và việc gán đầy đủ cho ba cụm.
- Cả năm helper bộ tải chuỗi thời gian/đều giữ nguyên chính xác giá trị theo giờ và các bất biến tensor, bao gồm nhiều khoảng dự báo. Ba lời giải hoàn chỉnh đều đạt; các giới hạn của bộ lọc cảnh báo hiện có về tên đặc trưng/và hiệp phương sai/được ghi lại trong #1101.
- Lần rà soát DOM quiz production cuối cùng đã hoàn thành cả 52 quiz tiếng Anh, 156 lần nhấp đáp án đúng, 52 lần kiểm tra phản hồi đáp án sai, mỗi ngôn ngữ trong bảy ngôn ngữ có một quiz, đặt lại tuyến, khởi tạo trực tiếp ngôn ngữ Pháp, dự phòng ngôn ngữ bằng khóa kế thừa và hiển thị tuyến không xác định. Triển khai trong thư mục con cũng hiển thị nội dung tiếng Pháp với router/và đường dẫn cơ sở tài nguyên chính xác.
- Bản sửa độ chính xác quiz gồm bốn chuỗi sau đó đã vượt qua kiểm thử tính toàn vẹn, lint và build. Không được trình bày sai rằng lần rà soát trình duyệt 52 quiz trước đó đã chạy sau những chỉnh sửa câu chữ tiếp theo này.

## 7. Quyết định và theo dõi của người bảo trì

Lần đánh giá này không âm thầm đóng issue, xóa nhánh của người đóng góp khác, thay đổi quyền tác giả/giấy phép hay chỉnh sửa thủ công các bản dịch được tạo tự động. Những mục còn lại là giới hạn thực sự về xác thực/và trách nhiệm, không phải khẳng định rằng điều kiện tiên quyết còn thiếu nhất thiết là lỗi mã nguồn.

Lần đánh giá xác nhận tiếp theo nên dùng một bản sửa đổi kết hợp sau khi các bản sửa đã được xem xét và hợp nhất. Không tính một tổng mới toàn xanh bằng cách cộng các lần chạy trên những nhánh, môi trường, tập dữ liệu và chính sách thực thi khác nhau.

| Quyết định / công việc | Kết quả cần đạt |
|---|---|
| Mô hình hóa phân loại | Xem xét #1069/#1070 cùng nhau, tạo lại CSV nguồn không cân bằng, chạy lại Python và R, rồi đánh giá các chỉ số trên tập giữ lại |
| Ngữ nghĩa ARIMA | Xem xét #1072 sau #1101; kiểm thử khoảng dự báo 1/và 3 cùng các biểu đồ; chỉ đóng phương án mục tiêu bổ sung không chính xác sau khi thống nhất |
| Di chuyển Reinforcement | Hợp nhất #1087/#1082, kiểm tra hiển thị trên máy tính để bàn, ghi lại hiệu năng học không xác định; cân nhắc #1088 riêng |
| Bài tập dịch thuật | Chọn dịch vụ tùy chọn được hỗ trợ/phụ thuộc sau khi xem xét phụ thuộc riêng tư và xử lý giới hạn tốc độ; hợp nhất #1071/#1062 |
| Bộ công cụ R | Cung cấp R 4.x, các gói CRAN và kernel Jupyter cho R; thực thi chín notebook R và kết xuất cả chín nguồn Rmd |
| HTML R được tạo | Tạo lại và quét lại; lưu riêng tư bằng chứng về khả năng áp dụng của công cụ quét |
| Tập dữ liệu khách sạn | Lấy dữ liệu theo điều khoản sử dụng, tạo các tệp đã lọc cần thiết, rồi thực thi tất cả các giai đoạn đánh giá khách sạn |
| Liên kết tài nguyên nội bộ/bị thiếu | Xem xét #1048, áp dụng #sửa trực tiếp của 1057 và tuyển chọn các tài nguyên bên ngoài còn lại được liệt kê trong phụ lục |
| Cấu trúc đánh giá | Quyết định có đánh giá phần gỡ lỗi hay không; đối chiếu 25 bài học được đánh số + phần bổ sung với cách trình bày 26 bài đánh giá; đồng bộ có chủ đích mã nguồn quiz đã bản địa hóa |
| Phát hành/Công cụ PDF | Thay các đối tượng giữ chỗ SLSA bằng tạo tác thực tế hoặc xóa mẫu không dùng; tái hiện build PDF ở thư mục gốc/kiểm tra trước khi tuyên bố được hỗ trợ |
| Chính sách hợp nhất | Giữ nguyên lệnh cấm hiện tại hoặc bật rõ ràng tính năng tự động hợp nhất thông qua chính sách thông thường của kho lưu trữ; tuyệt đối không bỏ qua chính sách đó |
| Tính đầy đủ của nội dung | Hoàn thiện biểu đồ độc lập/văn xuôi/tác giả/đánh giá mức độ sẵn có của Python-R; quét dấu cấu trúc và thực thi không chứng nhận mọi phần giải thích |

### CI đề xuất, chưa triển khai hay hợp nhất

Đề xuất một PR riêng/quy trình xác nhận hằng tuần trên `pull_request` và lịch chạy hằng tuần, với quyền mặc định chỉ đọc, action được ghim bằng SHA, mức đồng thời có giới hạn/thời gian chờ và bằng chứng lỗi được tải lên. Quy trình nên chạy cài đặt sạch quiz/kiểm thử/lint/build và kiểm tra tài nguyên được tạo, kiểm tra liên kết, lời giải Python hoàn chỉnh qua nbconvert và notebook R/Rmd trong một job R 4.x đã cấu hình.

Phân loại riêng các phần giữ chỗ trong bài khởi đầu và lời giải hoàn chỉnh. Nêu rõ yêu cầu về tập dữ liệu bên ngoài và dùng dữ liệu mẫu được lưu đệm có quyền sử dụng hoặc job riêng có dữ liệu; không bao giờ tạo kết quả xanh giả bằng cách bỏ qua ô mã thất bại, tắt cảnh báo trên toàn cục hay âm thầm dùng tập dữ liệu khác. Không đưa thông tin xác thực và tập dữ liệu cần cấp quyền vào quá trình chạy PR từ nhánh rẽ. Quy trình tổng thể này chỉ là đề xuất; #1103 chỉnh sửa hai quy trình làm việc hiện có, không phải cổng kiểm tra mới được đề xuất này.

## Bằng chứng và phụ lục phụ thuộc

Bằng chứng máy có thể đọc được được lưu trong các tạo tác phiên riêng tư: danh mục kiểm kê đường cơ sở, kết quả của cả 51 notebook/thời gian/nhật ký, kết quả liên kết đã trích xuất, kết quả trình duyệt cuối cùng, các lần chạy PR ứng viên, kiểm tra hàm băm quy trình làm việc, phiên bản phụ thuộc/kết quả đã lỗi thời và ID đánh giá đã đăng. JSON cảnh báo bảo mật thô, ghi chú tư vấn riêng tư và dữ liệu kho ngữ liệu đã tải xuống **không** được commit cùng báo cáo này.

Các phần được tạo bên dưới chỉ cung cấp bằng chứng thực thi/phụ thuộc/liên kết không nhạy cảm. Các kiểm tra bị chặn hoặc thất bại được giữ nguyên có chủ đích, không thay bằng bản tóm tắt trông như thành công.

<!-- GENERATED_EVIDENCE -->

### A. Danh mục phụ thuộc và quyết định phiên bản

Các import Python bên dưới được ánh xạ sang bản phân phối khi phù hợp. Các mô-đun thư viện chuẩn và mô-đun cục bộ của kho lưu trữ được tách riêng; danh mục import theo từ vựng không thể phát hiện mọi phụ thuộc có thể được tải động. Phiên bản đã cài đặt mô tả môi trường đánh giá cô lập, không phải tệp khóa phổ quát đã commit.

Danh mục phụ thuộc [dạng máy có thể đọc được](../../REVIEW_DEPENDENCIES.json) bao gồm các import theo từng nguồn/ánh xạ gói R, mọi mục trong cả hai tệp khóa npm (không có thông tin xác thực registry/URL), các tệp kê khai trực tiếp, requirements và môi trường xác thực cô lập. Giá trị SHA-256 của tệp khóa liên kết danh mục đó với các tệp đã kiểm tra.

| Import gốc | Bản phân phối / phiên bản đã cài đặt | Tệp nguồn |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Thư viện chuẩn Python | 1 |
| `collections` | Thư viện chuẩn Python | 5 |
| `common` | mô-đun trong kho lưu trữ | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Thư viện chuẩn Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Thư viện chuẩn Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Thư viện chuẩn Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Thư viện chuẩn Python | 2 |
| `random` | Thư viện chuẩn Python | 8 |
| `rlboard` | mô-đun trong kho lưu trữ | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Thư viện chuẩn Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Thư viện chuẩn Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Thư viện chuẩn Python | 4 |
| `zipfile` | Thư viện chuẩn Python | 4 |

Tệp requirements Python duy nhất được theo dõi trong phạm vi kiểm tra là `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, tất cả đều không ghim phiên bản. Các bài học khác dựa vào chỉ dẫn/imports thay vì một tệp khóa dùng chung đầy đủ.

**Danh mục gói R trực tiếp:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Phiên bản/và tình trạng lỗi thời chưa được xác minh do không có R; các gói phụ thuộc được những gói tổng hợp này cài đặt không được ghim phiên bản riêng tại đây.

| tệp kê khai npm | Phụ thuộc trực tiếp | Phạm vi khai báo |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Danh mục đã bao gồm cả tệp khóa ở thư mục gốc và tệp khóa của quiz. Tệp kê khai PDF ở thư mục gốc khai báo docsify-to-pdf 0.0.5; registry cũng báo phiên bản mới nhất là 0.0.5, nhưng điều đó không chứng minh đồ thị phụ thuộc bắc cầu hoặc việc thực thi PDF là an toàn. Lỗi kiểm tra vẫn chưa được xử lý.

| Phụ thuộc của quiz được npm outdated báo cáo | Hiện tại | Mong muốn | Mới nhất trên registry |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/compiler 3.6 RC và Vue I18n 12 alpha chưa được áp dụng. Router 5 và ESLint 10 là các ứng viên nâng cấp phiên bản chính bổ sung; chúng không được âm thầm nâng cấp hay xem như đã được kiểm thử trong quá trình xác thực Router 4 / xác thực ESLint 9. Tất cả các phạm vi phiên bản đã khai báo đều được đáp ứng. Gói Python duy nhất được cài đặt và báo là lỗi thời là mpmath 1.3.0, trong khi phiên bản 1.4.1 là mới nhất; SymPy đã cài đặt yêu cầu `mpmath>=1.1.0,<1.4`, vì vậy nâng cấp thiếu cân nhắc sẽ vi phạm ràng buộc đó.

**Các giao diện lỗi thời/đã bị gỡ bỏ được tái hiện:** sklearn `multi_class`; pandas theo giờ `H` và `as_matrix`; NumPy `np.float`; kiểu hỗn hợp `corr`; seaborn `FacetGrid(size=...)` và theo vị trí `lineplot`; TextBlob `translate`; các hợp đồng reset cũ của Gym/step/render. Không có `mean_squared_error(squared=...)` lệnh gọi nào trong các nguồn chuỗi thời gian tiếng Anh đã kiểm tra, nên không đưa ra phương án thay thế mang tính suy đoán nào.

**Trình duyệt/các phụ thuộc CDN:** Docsify 4.13.1 được ghi nhận khi chạy. Tệp HTML về ẩm thực tham chiếu ONNX Runtime Web 1.9.0. Ứng dụng trình duyệt thực tế đã tải runtime đó/và mô hình, từ chối lựa chọn trống, đồng thời trả về japanese cho soy sauce, khớp với kết quả suy luận ONNX gốc. Các kiểm tra khói này không chứng minh được mọi tổ hợp, độ chính xác, tính toàn vẹn CDN hoặc khả năng hỗ trợ các phiên bản trình duyệt trong tương lai.

### B. Nhật ký thực thi các notebook ban đầu

Đây là kết quả ban đầu làm mốc, không phải tổng số được cập nhật sau các lần sửa độc lập. Thời lượng là số đo theo từng tiến trình notebook, không phải thời gian thực cộng dồn.

| Notebook | Kết quả ban đầu | Giây |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | không thành công | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | bị chặn - không có R | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | đạt | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | đạt | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | bị chặn - không có R | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | đạt | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | đạt | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | bị chặn - không có R | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | đạt | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | đạt | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | bị chặn - không có R | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | đạt | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | không thành công | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | đạt | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | đạt | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | bị chặn - không có R | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | đạt | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | đạt | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | bị chặn - không có R | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | không thành công | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | đạt | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | bị chặn - không có R | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | đạt | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | đạt | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | đạt | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | đạt | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | bị chặn - không có R | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | không thành công | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | đạt | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | bị chặn - không có R | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | không thành công | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | không thành công | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | không thành công | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | không thành công | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | không thành công | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | không thành công | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | không thành công | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | không thành công | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | không thành công | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | không thành công | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | đạt | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | không thành công | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | đạt | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | không thành công | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | không thành công | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | không thành công | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | không thành công | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | không thành công | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | không thành công | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | không thành công | 41.7 |
| `PyTorch_Fundamentals.ipynb` | đạt | 18.6 |

Chín nguồn Rmd cũng đã được kiểm kê nhưng chưa kết xuất. Lỗi thô, cảnh báo và các bản sao đã thực thi vẫn được giữ riêng tư. Một số notebook ban đầu tự ẩn cảnh báo, vì vậy việc ghi nhận cảnh báo không đầy đủ./Các thông báo về vòng lặp sự kiện Jupyter trên Windows và cảnh báo mô hình không nghiêm trọng không được gán nhãn lại như thể đã khắc phục thành công các cảnh báo lỗi thời.

### C. Các đích bên ngoài trả về 404/410 trong kết quả ban đầu

Mã trạng thái HTTP là ảnh chụp tại một thời điểm, không phải bằng chứng về việc ngừng hoạt động vĩnh viễn. URL được hiển thị dưới dạng mã để phụ lục bằng chứng này không trình bày các đích đã biết là hỏng như những liên kết học tập được khuyến nghị. Mười một đích quiz R đã ngừng hoạt động được thay thế trong #1099; các đích còn lại từ kết quả ban đầu vẫn cần được chọn lọc và/xác minh lại.

| Trạng thái | Đích ban đầu |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Bốn tham chiếu nội bộ còn thiếu là hai đường dẫn hình ảnh trong sổ tay R hồi quy (`../images/slope.png`, `../images/calculation.png`) và phần còn thiếu `https://` trên URL janitor trong sổ tay R và Rmd. #1048 đề cập đến những đường dẫn này cùng các đường dẫn liên quan trong bài học trước; mục này chưa được xem là đã hợp nhất.

### D. Các nhóm lệnh có thể tái lập và giới hạn

Các tập lệnh phiên đã lưu ghi lại chính xác các đối số và cách chuẩn bị bản sao dùng một lần. Sau đây là các nhóm lệnh, không phải khẳng định rằng mọi lần gọi tùy chọn đều chạy thành công.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Các lệnh đố vui ở trên đã chạy thành công trên đồ thị mới; kiểm thử tài sản production đã chạy thành công hai lần. Bản dựng `/ml-test/` theo đường dẫn cơ sở được ghi lại và tuyến trình duyệt cũng chạy thành công. Bộ khung proxy PR-1089 cũ đã đóng băng không phải là một bài kiểm thử tổng quát cho Vite và không được trình bày là đã chạy thành công trên ứng dụng mới.

Phân loại ứng viên/các lần chạy củng cố sử dụng bản sao dùng một lần. Các lệnh cài đặt được loại trừ để tránh thay đổi môi trường xác thực dùng chung; các ô nhập liệu kết hợp cài đặt/vẫn giữ nguyên các lệnh nhập. Các vòng lặp huấn luyện không bị rút ngắn. Lỗi Gym ban đầu do bỏ qua lệnh nhập và tình trạng Q-learning hết thời gian với ngân sách ngắn là các vấn đề về ngân sách của bộ khung kiểm thử/đã được khắc phục; kết quả của các lần chạy đầy đủ cuối cùng được ghi riêng, không bị lược bỏ.

Giải pháp phân tích cảm xúc sau đó đã chạy thành công cả sáu ô sau khi chuẩn bị cục bộ cuốn sách thuộc phạm vi công cộng Project Gutenberg số 1342 và cài đặt tài nguyên `punkt_tab` NLTK. Bộ dữ liệu cố định cục bộ này không được đưa vào kho mã và khác với một yêu cầu dịch vụ dịch thuật bên ngoài thành công, vốn bị giới hạn tốc độ.

Lệnh npm audit ở thư mục gốc thất bại; kết xuất R/các lần chạy kernel, bản dựng container, lời giải đầy đủ cho bài đánh giá khách sạn và một lần chạy lại thống nhất toàn bộ nội dung sau khi sửa vẫn chưa hoàn tất. Những thiếu sót đó không cho phép khẳng định chung rằng mọi thứ đều xanh hoặc mọi vấn đề bảo mật đã được khắc phục.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->