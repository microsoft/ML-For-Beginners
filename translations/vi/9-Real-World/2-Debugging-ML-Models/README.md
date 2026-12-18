# Phần tái bút: Gỡ lỗi mô hình trong học máy bằng các thành phần của bảng điều khiển Responsible AI
 

## [Bài kiểm tra trước buổi học](https://ff-quizzes.netlify.app/en/ml/)
 
## Giới thiệu

Học máy tác động đến cuộc sống hằng ngày của chúng ta. AI đang được ứng dụng trong một số hệ thống quan trọng nhất, ảnh hưởng đến mỗi cá nhân cũng như toàn xã hội, từ chăm sóc sức khỏe, tài chính, giáo dục đến việc làm. Chẳng hạn, các hệ thống và mô hình tham gia vào những nhiệm vụ ra quyết định hằng ngày, như chẩn đoán bệnh hoặc phát hiện gian lận. Vì vậy, cùng với những tiến bộ của AI và tốc độ ứng dụng ngày càng nhanh, kỳ vọng của xã hội cũng thay đổi và các quy định ngày càng được siết chặt để đáp ứng. Chúng ta thường xuyên thấy các hệ thống AI chưa đáp ứng được kỳ vọng; chúng làm nảy sinh những thách thức mới; và chính phủ các nước đang bắt đầu quản lý các giải pháp AI. Vì vậy, điều quan trọng là phải phân tích các mô hình này để tạo ra kết quả công bằng, đáng tin cậy, toàn diện, minh bạch và có trách nhiệm giải trình cho mọi người.

Trong chương trình học này, chúng ta sẽ tìm hiểu các công cụ thực tiễn có thể dùng để đánh giá xem mô hình có vấn đề về AI có trách nhiệm hay không. Các kỹ thuật gỡ lỗi học máy truyền thống thường dựa trên những phép tính định lượng, chẳng hạn như độ chính xác tổng hợp hoặc sai số mất mát trung bình. Hãy hình dung điều gì có thể xảy ra khi dữ liệu bạn dùng để xây dựng các mô hình này thiếu một số nhóm nhân khẩu học, chẳng hạn như chủng tộc, giới tính, quan điểm chính trị, tôn giáo, hoặc đại diện không cân xứng cho những nhóm đó. Còn nếu đầu ra của mô hình được diễn giải theo hướng có lợi cho một nhóm nhân khẩu học nào đó thì sao? Điều này có thể khiến một số nhóm đặc trưng nhạy cảm được đại diện quá mức hoặc chưa đủ mức, dẫn đến các vấn đề về tính công bằng, tính toàn diện hoặc độ tin cậy của mô hình. Một yếu tố khác là các mô hình học máy thường được xem như những hộp đen, khiến việc hiểu và giải thích các yếu tố chi phối dự đoán của mô hình trở nên khó khăn. Đây đều là những thách thức mà các nhà khoa học dữ liệu và nhà phát triển AI phải đối mặt khi không có đủ công cụ để gỡ lỗi và đánh giá tính công bằng hoặc độ đáng tin cậy của mô hình.

Trong bài học này, bạn sẽ tìm hiểu cách gỡ lỗi mô hình bằng cách sử dụng:

-	**Phân tích lỗi**: xác định những vùng nào trong phân phối dữ liệu có tỷ lệ lỗi cao.
-	**Tổng quan mô hình**: thực hiện phân tích so sánh trên các nhóm dữ liệu khác nhau để phát hiện sự chênh lệch trong các chỉ số hiệu suất của mô hình.
-	**Phân tích dữ liệu**: tìm hiểu những nơi dữ liệu có thể được đại diện quá mức hoặc chưa đủ mức, khiến mô hình thiên vị nhóm nhân khẩu học này hơn nhóm khác.
-	**Mức độ quan trọng của đặc trưng**: hiểu được những đặc trưng nào chi phối dự đoán của mô hình ở cấp độ tổng thể hoặc cục bộ.

## Điều kiện tiên quyết

Trước tiên, vui lòng xem bài ôn tập [Các công cụ Responsible AI dành cho nhà phát triển](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![Ảnh GIF về các công cụ Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Phân tích lỗi

Các chỉ số hiệu suất mô hình truyền thống dùng để đo độ chính xác chủ yếu được tính toán dựa trên số dự đoán đúng so với số dự đoán sai. Ví dụ, có thể xem mô hình đạt độ chính xác 89% với sai số mất mát 0.001 là hoạt động tốt. Lỗi thường không phân bố đồng đều trong tập dữ liệu nền. Bạn có thể nhận được điểm độ chính xác mô hình 89%, nhưng lại phát hiện có những vùng dữ liệu mà mô hình dự đoán sai tới 42% số lần. Hậu quả của các kiểu lỗi này đối với một số nhóm dữ liệu có thể dẫn đến vấn đề về tính công bằng hoặc độ tin cậy. Điều cốt yếu là phải hiểu những vùng mà mô hình hoạt động tốt hoặc chưa tốt. Các vùng dữ liệu có nhiều dự đoán không chính xác trong mô hình có thể thuộc về một nhóm nhân khẩu học quan trọng.  

![Phân tích và gỡ lỗi mô hình](../../../../translated_images/vi/ea-error-distribution.117452e1177c1dd8.webp)

Thành phần Phân tích lỗi trên bảng điều khiển RAI minh họa cách lỗi của mô hình phân bố giữa nhiều nhóm dữ liệu bằng hình ảnh dạng cây. Công cụ này hữu ích để xác định các đặc trưng hoặc vùng có tỷ lệ lỗi cao trong tập dữ liệu. Khi thấy phần lớn dự đoán không chính xác của mô hình xuất phát từ đâu, bạn có thể bắt đầu tìm hiểu nguyên nhân gốc rễ. Bạn cũng có thể tạo các nhóm dữ liệu để phân tích. Những nhóm dữ liệu này hỗ trợ quá trình gỡ lỗi, giúp xác định vì sao mô hình hoạt động tốt trong nhóm này nhưng lại mắc lỗi trong nhóm khác.   

![Phân tích lỗi](../../../../translated_images/vi/ea-error-cohort.6886209ea5d438c4.webp)

Các chỉ báo trực quan trên sơ đồ cây giúp xác định vùng có vấn đề nhanh hơn. Chẳng hạn, nút cây có màu đỏ càng đậm thì tỷ lệ lỗi càng cao.  

Bản đồ nhiệt là một chức năng trực quan hóa khác mà người dùng có thể dùng để điều tra tỷ lệ lỗi bằng một hoặc hai đặc trưng, nhằm tìm ra yếu tố góp phần gây lỗi cho mô hình trên toàn bộ tập dữ liệu hoặc trong các nhóm dữ liệu.

![Bản đồ nhiệt phân tích lỗi](../../../../translated_images/vi/ea-heatmap.8d27185e28cee383.webp)

Hãy sử dụng phân tích lỗi khi bạn cần:

* Hiểu sâu cách lỗi của mô hình phân bố trong tập dữ liệu và trên nhiều chiều đầu vào cũng như đặc trưng.
* Phân rã các chỉ số hiệu suất tổng hợp để tự động phát hiện các nhóm dữ liệu có lỗi, từ đó định hướng các biện pháp giảm thiểu có mục tiêu.

## Tổng quan mô hình

Đánh giá hiệu suất của một mô hình học máy đòi hỏi phải hiểu toàn diện hành vi của mô hình. Có thể thực hiện việc này bằng cách xem xét nhiều chỉ số, chẳng hạn như tỷ lệ lỗi, độ chính xác, độ bao phủ, độ chuẩn xác hoặc MAE (Sai số tuyệt đối trung bình) để tìm ra sự chênh lệch giữa các chỉ số hiệu suất. Một chỉ số hiệu suất có thể trông rất tốt, nhưng một chỉ số khác lại cho thấy những điểm không chính xác. Ngoài ra, việc so sánh các chỉ số để tìm chênh lệch trên toàn bộ tập dữ liệu hoặc giữa các nhóm dữ liệu giúp làm rõ những nơi mô hình hoạt động tốt hoặc chưa tốt. Điều này đặc biệt quan trọng khi xem xét hiệu suất của mô hình trên các đặc trưng nhạy cảm so với không nhạy cảm (ví dụ: chủng tộc, giới tính hoặc độ tuổi của bệnh nhân) để phát hiện khả năng mô hình có thể thiếu công bằng. Chẳng hạn, phát hiện mô hình mắc nhiều lỗi hơn trong một nhóm có các đặc trưng nhạy cảm có thể cho thấy mô hình tiềm ẩn sự thiếu công bằng.

Thành phần Tổng quan mô hình trên bảng điều khiển RAI không chỉ hỗ trợ phân tích các chỉ số hiệu suất của dữ liệu trong một nhóm, mà còn cho phép người dùng so sánh hành vi của mô hình giữa các nhóm khác nhau.

![Các nhóm dữ liệu – tổng quan mô hình trong bảng điều khiển RAI](../../../../translated_images/vi/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Chức năng phân tích dựa trên đặc trưng của thành phần này cho phép người dùng thu hẹp phạm vi vào các nhóm dữ liệu con trong một đặc trưng cụ thể để xác định bất thường ở mức chi tiết. Ví dụ: bảng điều khiển có khả năng tích hợp để tự động tạo các nhóm dữ liệu cho đặc trưng do người dùng chọn (ví dụ: *"time_in_hospital < 3"* hoặc *"time_in_hospital >= 7"*). Điều này cho phép người dùng tách riêng một đặc trưng cụ thể khỏi nhóm dữ liệu lớn hơn để xem liệu đó có phải là yếu tố chính dẫn đến các kết quả sai của mô hình hay không.

![Các nhóm đặc trưng – tổng quan mô hình trong bảng điều khiển RAI](../../../../translated_images/vi/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Thành phần Tổng quan mô hình hỗ trợ hai loại chỉ số chênh lệch:

**Chênh lệch về hiệu suất mô hình**: Các nhóm chỉ số này tính toán mức chênh lệch (sự khác biệt) giữa các nhóm dữ liệu theo giá trị của chỉ số hiệu suất được chọn. Dưới đây là một vài ví dụ:

* Chênh lệch về tỷ lệ chính xác
* Chênh lệch về tỷ lệ lỗi
* Chênh lệch về độ chuẩn xác
* Chênh lệch về độ bao phủ
* Chênh lệch về sai số tuyệt đối trung bình (MAE)

**Chênh lệch về tỷ lệ lựa chọn**: Chỉ số này thể hiện mức chênh lệch về tỷ lệ lựa chọn (dự đoán có lợi) giữa các nhóm. Một ví dụ là chênh lệch về tỷ lệ phê duyệt khoản vay. Tỷ lệ lựa chọn là tỷ lệ phần tử dữ liệu trong mỗi lớp được phân loại là 1 (trong bài toán phân loại nhị phân) hoặc phân phối các giá trị dự đoán (trong bài toán hồi quy).

## Phân tích dữ liệu

> “Nếu bạn hành hạ dữ liệu đủ lâu, nó sẽ thú nhận bất cứ điều gì” – Ronald Coase

Câu nói này nghe có vẻ cực đoan, nhưng đúng là dữ liệu có thể bị thao túng để ủng hộ bất kỳ kết luận nào. Đôi khi, việc thao túng như vậy xảy ra ngoài ý muốn. Là con người, ai cũng có thiên kiến, và chúng ta thường khó nhận ra một cách có ý thức khi mình đưa thiên kiến vào dữ liệu. Đảm bảo tính công bằng trong AI và học máy vẫn là một thách thức phức tạp. 

Dữ liệu là một điểm mù lớn đối với các chỉ số hiệu suất mô hình truyền thống. Bạn có thể đạt điểm độ chính xác cao, nhưng điều đó không phải lúc nào cũng phản ánh thiên kiến tiềm ẩn trong dữ liệu có thể tồn tại trong tập dữ liệu. Ví dụ: nếu một tập dữ liệu nhân viên cho thấy 27% vị trí điều hành trong công ty là phụ nữ và 73% là nam giới, thì mô hình AI quảng cáo việc làm được huấn luyện trên dữ liệu này có thể chủ yếu nhắm đến đối tượng nam giới cho các vị trí cấp cao. Sự mất cân bằng trong dữ liệu đã khiến dự đoán của mô hình thiên vị một giới tính. Điều này cho thấy vấn đề về tính công bằng, khi mô hình AI có thiên kiến giới tính.  

Thành phần Phân tích dữ liệu trên bảng điều khiển RAI giúp xác định những khu vực mà tập dữ liệu có tình trạng đại diện quá mức hoặc chưa đủ mức. Công cụ này giúp người dùng chẩn đoán nguyên nhân gốc rễ của lỗi và các vấn đề về tính công bằng phát sinh do mất cân bằng dữ liệu hoặc thiếu sự đại diện của một nhóm dữ liệu cụ thể. Nhờ đó, người dùng có thể trực quan hóa tập dữ liệu dựa trên kết quả dự đoán và thực tế, các nhóm lỗi cũng như những đặc trưng cụ thể. Đôi khi, việc phát hiện một nhóm dữ liệu ít được đại diện cũng cho thấy mô hình chưa học tốt, dẫn đến nhiều dự đoán không chính xác. Thiên kiến dữ liệu trong mô hình không chỉ là vấn đề về tính công bằng mà còn cho thấy mô hình thiếu tính toàn diện hoặc độ tin cậy.

![Thành phần Phân tích dữ liệu trên bảng điều khiển RAI](../../../../translated_images/vi/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Hãy sử dụng phân tích dữ liệu khi bạn cần:

* Khám phá thống kê của tập dữ liệu bằng cách chọn các bộ lọc khác nhau để phân chia dữ liệu theo nhiều chiều (còn gọi là các nhóm dữ liệu).
* Hiểu cách tập dữ liệu phân bố giữa các nhóm dữ liệu và nhóm đặc trưng khác nhau.
* Xác định liệu các phát hiện của bạn về tính công bằng, phân tích lỗi và quan hệ nhân quả (được suy ra từ các thành phần khác của bảng điều khiển) có phải là kết quả từ phân phối của tập dữ liệu hay không.
* Quyết định cần thu thập thêm dữ liệu ở những khu vực nào để giảm thiểu lỗi do vấn đề đại diện, nhiễu nhãn, nhiễu đặc trưng, thiên kiến nhãn và các yếu tố tương tự.

## Khả năng diễn giải mô hình

Các mô hình học máy thường là những hộp đen. Việc hiểu những đặc trưng dữ liệu chính nào chi phối dự đoán của mô hình có thể gặp nhiều khó khăn. Điều quan trọng là phải minh bạch về lý do mô hình đưa ra một dự đoán nhất định. Ví dụ: nếu một hệ thống AI dự đoán rằng bệnh nhân tiểu đường có nguy cơ phải nhập viện lại trong vòng chưa đầy 30 ngày, hệ thống cần có khả năng cung cấp dữ liệu hỗ trợ dẫn đến dự đoán đó. Các chỉ báo dữ liệu hỗ trợ tạo nên sự minh bạch, giúp bác sĩ lâm sàng hoặc bệnh viện đưa ra quyết định sáng suốt. Ngoài ra, khả năng giải thích lý do mô hình đưa ra dự đoán cho một bệnh nhân cụ thể giúp bảo đảm trách nhiệm giải trình theo các quy định về y tế. Khi sử dụng mô hình học máy theo những cách ảnh hưởng đến cuộc sống của con người, điều cốt yếu là phải hiểu và giải thích các yếu tố tác động đến hành vi của mô hình. Khả năng giải thích và diễn giải mô hình giúp trả lời các câu hỏi trong những tình huống như:

* Gỡ lỗi mô hình: Vì sao mô hình của tôi mắc lỗi này? Làm thế nào để cải thiện mô hình?
* Sự cộng tác giữa con người và AI: Làm thế nào để hiểu và tin tưởng vào các quyết định của mô hình?
* Tuân thủ quy định: Mô hình của tôi có đáp ứng các yêu cầu pháp lý không?

Thành phần Mức độ quan trọng của đặc trưng trên bảng điều khiển RAI giúp bạn gỡ lỗi và hiểu toàn diện cách mô hình đưa ra dự đoán. Đây cũng là công cụ hữu ích để các chuyên gia học máy và người ra quyết định giải thích, đưa ra bằng chứng về những đặc trưng ảnh hưởng đến hành vi của mô hình nhằm tuân thủ quy định. Tiếp theo, người dùng có thể khám phá cả phần giải thích toàn cục lẫn cục bộ để xác thực những đặc trưng chi phối dự đoán của mô hình. Phần giải thích toàn cục liệt kê các đặc trưng hàng đầu ảnh hưởng đến dự đoán tổng thể của mô hình. Phần giải thích cục bộ cho biết những đặc trưng nào dẫn đến dự đoán của mô hình trong một trường hợp cụ thể. Khả năng đánh giá phần giải thích cục bộ cũng hữu ích khi gỡ lỗi hoặc kiểm tra một trường hợp cụ thể, giúp hiểu và diễn giải rõ hơn lý do mô hình đưa ra dự đoán chính xác hoặc không chính xác. 

![Thành phần Mức độ quan trọng của đặc trưng trên bảng điều khiển RAI](../../../../translated_images/vi/9-feature-importance.cd3193b4bba3fd4b.webp)

* Giải thích toàn cục: Ví dụ, những đặc trưng nào ảnh hưởng đến hành vi tổng thể của mô hình dự đoán khả năng tái nhập viện của bệnh nhân tiểu đường?
* Giải thích cục bộ: Ví dụ, vì sao một bệnh nhân tiểu đường trên 60 tuổi từng nhập viện trước đó được dự đoán là sẽ hoặc sẽ không phải nhập viện lại trong vòng 30 ngày?

Trong quá trình gỡ lỗi khi xem xét hiệu suất của mô hình trên các nhóm dữ liệu khác nhau, Mức độ quan trọng của đặc trưng cho thấy mức độ ảnh hưởng của một đặc trưng giữa các nhóm. Công cụ này giúp phát hiện bất thường khi so sánh mức độ ảnh hưởng của đặc trưng đến các dự đoán sai của mô hình. Thành phần Mức độ quan trọng của đặc trưng có thể cho biết những giá trị nào trong một đặc trưng tác động tích cực hoặc tiêu cực đến kết quả của mô hình. Chẳng hạn, nếu mô hình đưa ra dự đoán không chính xác, thành phần này cho phép bạn tìm hiểu sâu hơn để xác định những đặc trưng hoặc giá trị đặc trưng nào đã dẫn đến dự đoán đó. Mức độ chi tiết này không chỉ hỗ trợ gỡ lỗi mà còn tạo sự minh bạch và trách nhiệm giải trình trong các tình huống kiểm toán. Cuối cùng, thành phần này có thể giúp bạn xác định các vấn đề về tính công bằng. Ví dụ, nếu một đặc trưng nhạy cảm như sắc tộc hoặc giới tính có ảnh hưởng lớn đến dự đoán của mô hình, đây có thể là dấu hiệu cho thấy mô hình có thiên kiến về chủng tộc hoặc giới tính.

![Mức độ quan trọng của đặc trưng](../../../../translated_images/vi/9-features-influence.3ead3d3f68a84029.webp)

Hãy sử dụng khả năng diễn giải khi bạn cần:

* Xác định mức độ đáng tin cậy của các dự đoán trong hệ thống AI bằng cách tìm hiểu những đặc trưng nào quan trọng nhất đối với các dự đoán đó.
* Tiếp cận việc gỡ lỗi mô hình bằng cách trước tiên tìm hiểu mô hình, rồi xác định xem mô hình có đang sử dụng các đặc trưng phù hợp hay chỉ dựa vào những mối tương quan giả.
* Phát hiện các nguồn tiềm ẩn gây thiếu công bằng bằng cách tìm hiểu liệu mô hình có dựa trên các đặc trưng nhạy cảm hoặc các đặc trưng có tương quan cao với chúng để đưa ra dự đoán hay không.
* Tạo dựng niềm tin của người dùng vào các quyết định của mô hình bằng cách tạo phần giải thích cục bộ để làm rõ kết quả.
* Hoàn thành cuộc kiểm tra tuân thủ quy định đối với hệ thống AI để xác thực mô hình và theo dõi tác động của các quyết định của mô hình lên con người.

## Kết luận

Tất cả các thành phần của bảng điều khiển RAI đều là những công cụ thực tiễn giúp bạn xây dựng các mô hình học máy ít gây hại hơn và đáng tin cậy hơn đối với xã hội. Những công cụ này giúp ngăn ngừa các mối đe dọa đối với quyền con người; việc phân biệt đối xử hoặc loại trừ một số nhóm khỏi các cơ hội trong cuộc sống; và nguy cơ gây tổn thương thể chất hoặc tâm lý. Chúng cũng giúp xây dựng niềm tin vào các quyết định của mô hình bằng cách tạo phần giải thích cục bộ để làm rõ kết quả. Một số tác hại tiềm ẩn có thể được phân loại như sau:

- **Phân bổ**, ví dụ, nếu một giới tính hoặc sắc tộc được ưu tiên hơn nhóm khác.
- **Chất lượng dịch vụ**. Nếu bạn huấn luyện dữ liệu cho một tình huống cụ thể nhưng thực tế phức tạp hơn nhiều, dịch vụ sẽ hoạt động kém hiệu quả.
- **Định kiến rập khuôn**. Gán các thuộc tính có sẵn cho một nhóm nhất định.
- **Bôi nhọ**. Chỉ trích và gán nhãn một cách bất công cho một điều gì đó hoặc một ai đó.
- **Tình trạng đại diện quá mức hoặc chưa đủ**. Ý tưởng ở đây là một nhóm nhất định không được nhìn nhận trong một ngành nghề nhất định, và bất kỳ dịch vụ hay chức năng nào tiếp tục thúc đẩy điều đó đều góp phần gây hại.

### Bảng điều khiển RAI của Azure
 
[Bảng điều khiển RAI của Azure](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) được xây dựng dựa trên các công cụ mã nguồn mở do những tổ chức và cơ sở học thuật hàng đầu phát triển; trong đó có Microsoft, các công cụ này hỗ trợ đắc lực cho nhà khoa học dữ liệu và nhà phát triển AI hiểu rõ hơn về hành vi của mô hình, phát hiện và giảm thiểu các vấn đề không mong muốn từ mô hình AI.

- Tìm hiểu cách sử dụng các thành phần khác nhau qua tài liệu về [bảng điều khiển RAI.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Tham khảo một số [sổ tay mẫu](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) về gỡ lỗi các tình huống AI có trách nhiệm hơn trong Azure Machine Learning. 
  
---
## 🚀 Thử thách 
 
Để ngăn ngừa ngay từ đầu việc đưa thiên lệch thống kê hoặc thiên lệch dữ liệu vào, chúng ta nên: 

- đảm bảo những người làm việc với các hệ thống có xuất thân và góc nhìn đa dạng 
- đầu tư vào các tập dữ liệu phản ánh sự đa dạng của xã hội 
- phát triển các phương pháp tốt hơn để phát hiện và điều chỉnh thiên lệch khi nó xảy ra 

Hãy nghĩ về những tình huống thực tế mà sự bất công thể hiện rõ trong quá trình xây dựng và sử dụng mô hình. Chúng ta còn cần cân nhắc điều gì? 

## [Bài kiểm tra sau bài học](https://ff-quizzes.netlify.app/en/ml/)
## Ôn tập và tự học 
 
Trong bài học này, bạn đã tìm hiểu một số công cụ thực tiễn để tích hợp AI có trách nhiệm vào học máy.  

Xem hội thảo này để tìm hiểu sâu hơn về các chủ đề: 

- Bảng điều khiển AI có trách nhiệm: Giải pháp toàn diện để triển khai RAI trong thực tiễn, do Besmira Nushi và Mehrnoosh Sameki trình bày

[![Bảng điều khiển AI có trách nhiệm: Giải pháp toàn diện để triển khai RAI trong thực tiễn](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Nhấp vào hình ảnh phía trên để xem video: Bảng điều khiển AI có trách nhiệm: Giải pháp toàn diện để triển khai RAI trong thực tiễn, do Besmira Nushi và Mehrnoosh Sameki trình bày
 
Tham khảo các tài liệu sau để tìm hiểu thêm về AI có trách nhiệm và cách xây dựng các mô hình đáng tin cậy hơn: 

- Các công cụ trong bảng điều khiển RAI của Microsoft để gỡ lỗi mô hình ML: [Tài nguyên về các công cụ AI có trách nhiệm](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Khám phá bộ công cụ AI có trách nhiệm: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Trung tâm tài nguyên RAI của Microsoft: [Tài nguyên về AI có trách nhiệm – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Nhóm nghiên cứu FATE của Microsoft: [FATE: Công bằng, Trách nhiệm giải trình, Minh bạch và Đạo đức trong AI - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Bài tập

[Khám phá bảng điều khiển RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->