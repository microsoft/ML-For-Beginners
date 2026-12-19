# Lời kết: Học máy trong thế giới thực


![Tóm tắt về học máy trong thế giới thực qua hình minh họa sketchnote](../../../../translated_images/vi/ml-realworld.26ee274671615577.webp)
> Hình minh họa sketchnote của [Tomomi Imura](https://www.twitter.com/girlie_mac)

Trong chương trình học này, bạn đã tìm hiểu nhiều cách chuẩn bị dữ liệu để huấn luyện và tạo mô hình học máy. Bạn đã xây dựng một loạt mô hình kinh điển về hồi quy, phân cụm, phân loại, xử lý ngôn ngữ tự nhiên và chuỗi thời gian. Xin chúc mừng! Giờ đây, có thể bạn đang tự hỏi tất cả những điều này nhằm mục đích gì... các mô hình này được ứng dụng như thế nào trong thế giới thực?

Mặc dù AI, vốn thường tận dụng học sâu, thu hút được nhiều sự quan tâm trong ngành công nghiệp, các mô hình học máy cổ điển vẫn có những ứng dụng giá trị. Có thể ngày nay bạn cũng đang sử dụng một vài ứng dụng như vậy! Trong bài học này, bạn sẽ khám phá cách tám ngành và lĩnh vực chuyên môn khác nhau sử dụng những loại mô hình này để giúp ứng dụng hoạt động hiệu quả, đáng tin cậy và thông minh hơn, đồng thời mang lại nhiều giá trị hơn cho người dùng.

## [Bài trắc nghiệm trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Tài chính

Lĩnh vực tài chính mang đến nhiều cơ hội ứng dụng học máy. Nhiều vấn đề trong lĩnh vực này rất phù hợp để mô hình hóa và giải quyết bằng ML.

### Phát hiện gian lận thẻ tín dụng

Trước đó trong khóa học, chúng ta đã tìm hiểu về [phân cụm k-means](../../5-Clustering/2-K-Means/README.md) nhưng có thể sử dụng phương pháp này như thế nào để giải quyết các vấn đề liên quan đến gian lận thẻ tín dụng?

Phân cụm k-means rất hữu ích trong một kỹ thuật phát hiện gian lận thẻ tín dụng có tên là **phát hiện điểm ngoại lệ**. Các điểm ngoại lệ, hay những sai lệch trong các quan sát của một tập dữ liệu, có thể cho chúng ta biết thẻ tín dụng đang được sử dụng bình thường hay có điều gì bất thường xảy ra. Như bài báo được liên kết bên dưới minh họa, bạn có thể sắp xếp dữ liệu thẻ tín dụng bằng thuật toán phân cụm k-means và gán mỗi giao dịch vào một cụm dựa trên mức độ ngoại lệ của nó. Sau đó, bạn có thể đánh giá những cụm có rủi ro cao nhất để phân biệt giao dịch gian lận với giao dịch hợp lệ.
[Tài liệu tham khảo](https://ijariie.com/manuscript/4783)

### Quản lý tài sản

Trong lĩnh vực quản lý tài sản, một cá nhân hoặc công ty quản lý các khoản đầu tư thay mặt khách hàng. Công việc của họ là duy trì và gia tăng tài sản về lâu dài, vì vậy việc lựa chọn các khoản đầu tư có hiệu quả tốt là điều thiết yếu.

Một cách đánh giá hiệu quả của một khoản đầu tư cụ thể là sử dụng hồi quy thống kê. [Hồi quy tuyến tính](../../2-Regression/1-Tools/README.md) là một công cụ hữu ích để tìm hiểu hiệu quả của một quỹ so với một chỉ số chuẩn nào đó. Chúng ta cũng có thể suy luận liệu kết quả hồi quy có ý nghĩa thống kê hay không, hoặc chúng ảnh hưởng đến khoản đầu tư của khách hàng ở mức độ nào. Bạn thậm chí có thể mở rộng phân tích bằng hồi quy bội, trong đó có thể tính đến các yếu tố rủi ro bổ sung. Để xem ví dụ về cách áp dụng phương pháp này cho một quỹ cụ thể, hãy tham khảo bài báo bên dưới về đánh giá hiệu quả quỹ bằng hồi quy.
[Tài liệu tham khảo](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Giáo dục

Lĩnh vực giáo dục cũng là một lĩnh vực rất thú vị để ứng dụng ML. Có nhiều vấn đề đáng quan tâm cần giải quyết, chẳng hạn như phát hiện gian lận trong bài kiểm tra hoặc bài luận, hay quản lý sự thiên lệch — dù vô tình hay cố ý — trong quá trình chấm bài.

### Dự đoán hành vi của học viên

[Coursera](https://www.coursera.org/), một nhà cung cấp khóa học trực tuyến mở, có một blog công nghệ rất hay, nơi họ thảo luận về nhiều quyết định kỹ thuật. Trong nghiên cứu tình huống này, họ vẽ một đường hồi quy để tìm hiểu xem liệu có mối tương quan nào giữa điểm NPS thấp (Chỉ số mức độ sẵn lòng giới thiệu) và việc học viên tiếp tục học hay bỏ dở khóa học hay không.
[Tài liệu tham khảo](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Giảm thiểu thiên lệch

[Grammarly](https://grammarly.com), một trợ lý viết giúp kiểm tra lỗi chính tả và ngữ pháp, sử dụng các hệ thống [xử lý ngôn ngữ tự nhiên](../../6-NLP/README.md) tinh vi trong các sản phẩm của mình. Họ đã đăng một nghiên cứu tình huống thú vị trên blog công nghệ về cách xử lý thiên lệch giới trong học máy, chủ đề bạn đã tìm hiểu trong bài học [nhập môn về tính công bằng](../../1-Introduction/3-fairness/README.md).
[Tài liệu tham khảo](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Bán lẻ

Ngành bán lẻ chắc chắn có thể hưởng lợi từ việc sử dụng ML, từ việc tạo ra hành trình khách hàng tốt hơn đến tối ưu hóa hàng tồn kho.

### Cá nhân hóa hành trình khách hàng

Tại Wayfair, một công ty bán đồ gia dụng như nội thất, giúp khách hàng tìm được sản phẩm phù hợp với sở thích và nhu cầu của họ là ưu tiên hàng đầu. Trong bài viết này, các kỹ sư của công ty mô tả cách họ sử dụng ML và NLP để “hiển thị đúng kết quả cho khách hàng”. Đáng chú ý, Công cụ Ý định Truy vấn của họ được xây dựng để sử dụng trích xuất thực thể, huấn luyện bộ phân loại, trích xuất tài sản và ý kiến, cũng như gán nhãn cảm xúc trong đánh giá của khách hàng. Đây là một trường hợp ứng dụng kinh điển của NLP trong lĩnh vực bán lẻ trực tuyến.
[Tài liệu tham khảo](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Quản lý hàng tồn kho

Các công ty sáng tạo và linh hoạt như [StitchFix](https://stitchfix.com), một dịch vụ hộp giao quần áo đến người tiêu dùng, phụ thuộc nhiều vào ML để đưa ra gợi ý và quản lý hàng tồn kho. Trên thực tế, các nhóm tạo kiểu phối hợp với các nhóm kinh doanh hàng hóa: “một trong những nhà khoa học dữ liệu của chúng tôi đã thử nghiệm một thuật toán di truyền và áp dụng nó vào lĩnh vực may mặc để dự đoán kiểu quần áo nào chưa có trên thị trường hiện nay sẽ bán chạy. Chúng tôi đã trình bày ý tưởng đó với nhóm kinh doanh hàng hóa và giờ đây họ có thể sử dụng nó như một công cụ.”
[Tài liệu tham khảo](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Chăm sóc sức khỏe

Lĩnh vực chăm sóc sức khỏe có thể tận dụng ML để tối ưu hóa các nhiệm vụ nghiên cứu cũng như giải quyết những vấn đề hậu cần như tái nhập viện hoặc ngăn bệnh dịch lây lan.

### Quản lý thử nghiệm lâm sàng

Độc tính trong các thử nghiệm lâm sàng là mối lo ngại lớn đối với các nhà sản xuất thuốc. Mức độc tính nào có thể chấp nhận được? Trong nghiên cứu này, việc phân tích nhiều phương pháp thử nghiệm lâm sàng đã dẫn đến sự phát triển của một phương pháp mới để dự đoán khả năng xảy ra các kết quả thử nghiệm lâm sàng. Cụ thể, họ đã có thể sử dụng rừng ngẫu nhiên để tạo ra một [bộ phân loại](../../4-Classification/README.md) có khả năng phân biệt các nhóm thuốc.
[Tài liệu tham khảo](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Quản lý tình trạng tái nhập viện

Chăm sóc tại bệnh viện rất tốn kém, đặc biệt khi bệnh nhân phải tái nhập viện. Bài báo này thảo luận về một công ty sử dụng ML để dự đoán khả năng tái nhập viện bằng các thuật toán [phân cụm](../../5-Clustering/README.md) . Những cụm này giúp các nhà phân tích “phát hiện các nhóm bệnh nhân tái nhập viện có thể có chung nguyên nhân”.
[Tài liệu tham khảo](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Quản lý dịch bệnh

Trong đại dịch COVID-19, các nhà nghiên cứu đã so sánh các mô hình SIR, hồi quy tuyến tính, hàm logistic và ARIMA để dự báo số ca bệnh.
[Tài liệu tham khảo](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Sinh thái và công nghệ xanh

Thiên nhiên và sinh thái bao gồm nhiều hệ thống nhạy cảm, nơi sự tương tác giữa động vật và thiên nhiên trở thành trọng tâm. Điều quan trọng là có thể đo lường chính xác các hệ thống này và hành động phù hợp khi có sự cố xảy ra, chẳng hạn như cháy rừng hoặc số lượng động vật suy giảm.

### Quản lý rừng

Trong các bài học trước, bạn đã tìm hiểu về [Học tăng cường](../../8-Reinforcement/README.md) . Phương pháp này có thể rất hữu ích khi dự đoán các mô hình trong tự nhiên. Cụ thể, nó có thể được sử dụng để theo dõi các vấn đề sinh thái như cháy rừng và sự lan rộng của các loài xâm lấn. Tại Canada, một nhóm nhà nghiên cứu đã sử dụng Học tăng cường để xây dựng các mô hình động lực cháy rừng từ ảnh vệ tinh. Bằng cách sử dụng một “quá trình lan truyền không gian” sáng tạo (SSP)”, họ hình dung đám cháy rừng như “tác nhân tại bất kỳ ô nào trong cảnh quan”. “Tập hợp các hành động mà đám cháy có thể thực hiện từ một vị trí tại bất kỳ thời điểm nào bao gồm lan về phía bắc, nam, đông hoặc tây, hoặc không lan rộng.”

Cách tiếp cận này đảo ngược thiết lập RL thông thường, vì động lực của Quy trình quyết định Markov tương ứng (MDP) là một hàm đã biết mô tả sự lan rộng tức thời của đám cháy rừng.” Hãy đọc thêm về các thuật toán kinh điển mà nhóm này sử dụng tại liên kết bên dưới.
[Tài liệu tham khảo](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Cảm biến chuyển động của động vật

Mặc dù học sâu đã tạo ra một cuộc cách mạng trong việc theo dõi chuyển động của động vật bằng hình ảnh (bạn có thể tự xây dựng [trình theo dõi gấu Bắc Cực](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) tại đây), ML cổ điển vẫn có chỗ đứng trong nhiệm vụ này.

Các cảm biến theo dõi chuyển động của vật nuôi trong trang trại và IoT sử dụng kiểu xử lý hình ảnh này, nhưng những kỹ thuật ML cơ bản hơn cũng hữu ích để tiền xử lý dữ liệu. Ví dụ, trong bài báo này, tư thế của cừu được theo dõi và phân tích bằng nhiều thuật toán phân loại. Có thể bạn sẽ nhận ra đường cong ROC ở trang 335.
[Tài liệu tham khảo](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Quản lý năng lượng
  
Trong các bài học về [dự báo chuỗi thời gian](../../7-TimeSeries/README.md), chúng ta đã nêu ý tưởng về đồng hồ đỗ xe thông minh để tạo doanh thu cho một thị trấn dựa trên việc hiểu cung và cầu. Bài viết này trình bày chi tiết cách kết hợp phân cụm, hồi quy và dự báo chuỗi thời gian để giúp dự đoán mức tiêu thụ năng lượng trong tương lai ở Ireland, dựa trên dữ liệu đo đếm thông minh.
[Tài liệu tham khảo](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Bảo hiểm

Ngành bảo hiểm là một lĩnh vực khác sử dụng ML để xây dựng và tối ưu hóa các mô hình tài chính và tính toán bảo hiểm khả thi. 

### Quản lý biến động

MetLife, một nhà cung cấp bảo hiểm nhân thọ, công khai cách họ phân tích và giảm thiểu biến động trong các mô hình tài chính. Trong bài viết này, bạn sẽ thấy các hình ảnh trực quan về phân loại nhị phân và phân loại thứ bậc. Bạn cũng sẽ khám phá các hình ảnh trực quan về dự báo.
[Tài liệu tham khảo](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (bản lưu trữ)

## 🎨 Nghệ thuật, văn hóa và văn học

Trong lĩnh vực nghệ thuật, chẳng hạn như báo chí, có nhiều vấn đề thú vị cần giải quyết. Phát hiện tin giả là một vấn đề lớn, vì nó đã được chứng minh là có thể tác động đến quan điểm của mọi người, thậm chí làm sụp đổ các nền dân chủ. Các bảo tàng cũng có thể hưởng lợi từ ML trong mọi việc, từ tìm kiếm mối liên hệ giữa các hiện vật đến lập kế hoạch nguồn lực.

### Phát hiện tin giả

Trong truyền thông ngày nay, việc phát hiện tin giả đã trở thành một cuộc rượt đuổi không hồi kết. Trong bài viết này, các nhà nghiên cứu đề xuất thử nghiệm một hệ thống kết hợp nhiều kỹ thuật ML mà chúng ta đã học và triển khai mô hình tốt nhất: “Hệ thống này dựa trên xử lý ngôn ngữ tự nhiên để trích xuất đặc trưng từ dữ liệu, sau đó sử dụng các đặc trưng này để huấn luyện những bộ phân loại học máy như Naive Bayes, Máy vectơ hỗ trợ (SVM), Rừng ngẫu nhiên (RF), Hạ dốc ngẫu nhiên (SGD)và Hồi quy logistic(LR)."
[Tài liệu tham khảo](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Bài viết này cho thấy việc kết hợp các lĩnh vực ML khác nhau có thể tạo ra những kết quả thú vị, giúp ngăn tin giả lan truyền và gây ra thiệt hại thực sự; trong trường hợp này, động lực nghiên cứu là sự lan truyền tin đồn về các phương pháp điều trị COVID, dẫn đến bạo lực đám đông.

### ML trong bảo tàng

Các bảo tàng đang đứng trước ngưỡng cửa của cuộc cách mạng AI, trong đó việc lập danh mục và số hóa các bộ sưu tập cũng như tìm kiếm mối liên hệ giữa các hiện vật ngày càng trở nên dễ dàng hơn khi công nghệ phát triển. Những dự án như [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) đang giúp hé lộ những bí ẩn trong các bộ sưu tập khó tiếp cận như Văn khố Vatican. Tuy nhiên, hoạt động quản lý của bảo tàng cũng được hưởng lợi từ các mô hình ML.

Ví dụ, Viện Nghệ thuật Chicago đã xây dựng các mô hình để dự đoán khán giả quan tâm đến điều gì và khi nào họ sẽ tham dự các buổi triển lãm. Mục tiêu là tạo ra trải nghiệm tham quan được cá nhân hóa và tối ưu hóa mỗi lần người dùng đến bảo tàng. “Trong năm tài chính 2017, mô hình đã dự đoán lượng người tham dự và doanh thu bán vé với độ chính xác trong phạm vi 1%, Andrew Simnick, phó chủ tịch cấp cao của Viện Nghệ thuật, cho biết.”
[Tài liệu tham khảo](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Tiếp thị

### Phân khúc khách hàng

Các chiến lược tiếp thị hiệu quả nhất nhắm đến khách hàng theo những cách khác nhau dựa trên nhiều nhóm phân loại. Phân tích cụm có thể giúp xác định các nhóm khách hàng để tiếp thị có mục tiêu hơn. Tìm hiểu thêm trong bài [tổng quan về phân tích cụm trong tiếp thị](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Thử thách

Hãy xác định một ngành khác được hưởng lợi từ một số kỹ thuật bạn đã học trong chương trình này và tìm hiểu cách ngành đó sử dụng ML.

## [Bài trắc nghiệm sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Ôn tập và tự học

Nhóm khoa học dữ liệu của Wayfair có một số video thú vị về cách họ sử dụng ML tại công ty. Bạn nên [xem thử](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Bài tập

[Cuộc săn tìm ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->