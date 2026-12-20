# Giới thiệu về học máy

## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![ML cho người mới bắt đầu - Giới thiệu về học máy cho người mới bắt đầu](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Nhấp vào hình ảnh phía trên để xem video ngắn hướng dẫn bài học này.

Chào mừng bạn đến với khóa học học máy cổ điển dành cho người mới bắt đầu! Dù bạn hoàn toàn mới với chủ đề này hay là một người làm ML giàu kinh nghiệm muốn ôn lại một lĩnh vực nào đó, chúng tôi rất vui khi có bạn tham gia! Chúng tôi muốn tạo một điểm khởi đầu thân thiện cho hành trình học ML của bạn và rất mong được đánh giá, phản hồi và tiếp nhận [ý kiến đóng góp của bạn](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Giới thiệu về ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Nhấp vào hình ảnh phía trên để xem video: John Guttag của MIT giới thiệu về học máy

---
## Bắt đầu với học máy

Trước khi bắt đầu chương trình học này, bạn cần thiết lập máy tính để có thể chạy notebook ngay trên máy.

- **Thiết lập máy tính của bạn bằng các video này**. Hãy sử dụng các liên kết sau để tìm hiểu [cách cài đặt Python](https://youtu.be/CXZYvNRIAKM) trên hệ thống của bạn và [cách thiết lập trình soạn thảo văn bản](https://youtu.be/EU8eayHWoZg) để phát triển.
- **Học Python**. Bạn cũng nên có hiểu biết cơ bản về [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), một ngôn ngữ lập trình hữu ích cho các nhà khoa học dữ liệu mà chúng tôi sử dụng trong khóa học này.
- **Học Node.js và JavaScript**. Chúng tôi cũng sử dụng JavaScript đôi lần trong khóa học này khi xây dựng ứng dụng web, vì vậy bạn cần cài đặt [node](https://nodejs.org) và [npm](https://www.npmjs.com/) , đồng thời có sẵn [Visual Studio Code](https://code.visualstudio.com/) để phát triển bằng Python và JavaScript.
- **Tạo tài khoản GitHub**. Vì bạn đã tìm thấy chúng tôi trên [GitHub](https://github.com), có thể bạn đã có tài khoản; nếu chưa, hãy tạo một tài khoản rồi fork chương trình học này để sử dụng cho riêng mình. (Bạn cũng có thể tặng chúng tôi một ngôi sao 😊)
- **Tìm hiểu Scikit-learn**. Làm quen với [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), bộ thư viện ML được nhắc đến trong các bài học này.

---
## Học máy là gì?

Thuật ngữ 'học máy' là một trong những thuật ngữ phổ biến và được sử dụng thường xuyên nhất hiện nay. Nếu có chút hiểu biết về công nghệ, bất kể bạn làm việc trong lĩnh vực nào, rất có thể bạn đã từng nghe thuật ngữ này ít nhất một lần. Tuy nhiên, cơ chế của học máy vẫn còn là điều bí ẩn với hầu hết mọi người. Với người mới bắt đầu học máy, chủ đề này đôi khi có thể khiến họ choáng ngợp. Vì vậy, điều quan trọng là phải hiểu học máy thực sự là gì và tìm hiểu từng bước thông qua các ví dụ thực tế.

---
## Đường cong cường điệu

![đường cong cường điệu của ML](../../../../translated_images/vi/hype.07183d711a17aafe.webp)

> Google Trends cho thấy 'đường cong cường điệu' gần đây của thuật ngữ 'học máy'

---
## Vũ trụ bí ẩn

Chúng ta sống trong một vũ trụ đầy những điều bí ẩn hấp dẫn. Những nhà khoa học vĩ đại như Stephen Hawking, Albert Einstein và nhiều người khác đã dành cả cuộc đời để tìm kiếm những thông tin có ý nghĩa giúp vén màn bí ẩn của thế giới xung quanh. Đó là bản chất của việc học ở con người: một đứa trẻ học những điều mới và khám phá cấu trúc thế giới của mình qua từng năm khi lớn lên đến tuổi trưởng thành.

---
## Bộ não của trẻ

Bộ não và các giác quan của trẻ cảm nhận những sự việc xung quanh rồi dần dần học được các quy luật ẩn giấu của cuộc sống, giúp trẻ hình thành những quy tắc logic để nhận diện các mẫu đã học. Quá trình học tập của bộ não khiến con người trở thành sinh vật sống tinh vi nhất trên thế giới này. Việc liên tục học hỏi bằng cách khám phá các quy luật ẩn giấu rồi đổi mới dựa trên những quy luật đó giúp chúng ta ngày càng hoàn thiện trong suốt cuộc đời. Năng lực học tập và khả năng phát triển này gắn liền với một khái niệm gọi là [tính dẻo của não bộ](https://www.simplypsychology.org/brain-plasticity.html). Xét ở bề ngoài, chúng ta có thể rút ra một số điểm tương đồng mang tính khích lệ giữa quá trình học tập của bộ não con người và các khái niệm về học máy.

---
## Bộ não con người

Bộ [não người](https://www.livescience.com/29365-human-brain.html) cảm nhận sự vật từ thế giới thực, xử lý thông tin đã cảm nhận, đưa ra quyết định hợp lý và thực hiện một số hành động nhất định tùy theo hoàn cảnh. Đó là điều chúng ta gọi là hành xử thông minh. Khi lập trình một bản mô phỏng quy trình hành vi thông minh này cho máy móc, nó được gọi là trí tuệ nhân tạo (AI).

---
## Một số thuật ngữ

Dù các thuật ngữ này dễ bị nhầm lẫn, học máy (ML) là một nhánh quan trọng của trí tuệ nhân tạo. **ML tập trung vào việc sử dụng các thuật toán chuyên biệt để khám phá thông tin có ý nghĩa và tìm ra các quy luật ẩn trong dữ liệu được cảm nhận, nhằm củng cố quá trình ra quyết định hợp lý**.

---
## AI, ML, Học sâu

![AI, ML, học sâu, khoa học dữ liệu](../../../../translated_images/vi/ai-ml-ds.537ea441b124ebf6.webp)

> Sơ đồ thể hiện mối quan hệ giữa AI, ML, học sâu và khoa học dữ liệu. Đồ họa thông tin của [Jen Looper](https://twitter.com/jenlooper) lấy cảm hứng từ [hình minh họa này](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Các khái niệm sẽ tìm hiểu

Trong chương trình học này, chúng ta sẽ chỉ đề cập đến những khái niệm cốt lõi về học máy mà người mới bắt đầu cần biết. Chúng ta sẽ tập trung vào cái gọi là 'học máy cổ điển', chủ yếu sử dụng Scikit-learn, một thư viện tuyệt vời được nhiều học viên dùng để tìm hiểu các kiến thức cơ bản. Để hiểu các khái niệm rộng hơn về trí tuệ nhân tạo hoặc học sâu, kiến thức nền tảng vững chắc về học máy là điều không thể thiếu; vì vậy, chúng tôi muốn cung cấp kiến thức đó tại đây.

---
## Trong khóa học này, bạn sẽ tìm hiểu:

- các khái niệm cốt lõi của học máy
- lịch sử của ML
- ML và tính công bằng
- các kỹ thuật ML về hồi quy
- các kỹ thuật ML về phân loại
- các kỹ thuật ML về phân cụm
- các kỹ thuật ML về xử lý ngôn ngữ tự nhiên
- các kỹ thuật ML về dự báo chuỗi thời gian
- học tăng cường
- các ứng dụng ML trong thực tế

---
## Những nội dung chúng ta sẽ không đề cập

- học sâu
- mạng nơ-ron
- AI

Để giúp trải nghiệm học tập tốt hơn, chúng ta sẽ tránh đi sâu vào những nội dung phức tạp như mạng nơ-ron, 'học sâu' — xây dựng mô hình nhiều lớp bằng mạng nơ-ron — và AI; chúng sẽ được đề cập trong một chương trình học khác. Chúng tôi cũng sẽ cung cấp chương trình học khoa học dữ liệu trong thời gian tới để tập trung vào khía cạnh đó của lĩnh vực rộng lớn này.

---
## Vì sao nên học máy?

Xét từ góc độ hệ thống, học máy được định nghĩa là việc tạo ra các hệ thống tự động có thể học những quy luật ẩn từ dữ liệu để hỗ trợ đưa ra quyết định thông minh.

Động lực này phần nào lấy cảm hứng từ cách bộ não con người học hỏi một số điều dựa trên dữ liệu mà nó cảm nhận được từ thế giới bên ngoài.

✅ Hãy dành một phút suy nghĩ xem vì sao một doanh nghiệp muốn thử sử dụng các chiến lược học máy thay vì tạo một hệ thống dựa trên các quy tắc được lập trình cứng.

---
## Vì sao chất lượng dữ liệu quan trọng

Dữ liệu chất lượng cao giúp cải thiện hiệu suất mô hình. Dữ liệu kém chất lượng hoặc nhiễu có thể dẫn đến dự đoán không chính xác, ngay cả khi sử dụng các thuật toán học máy tiên tiến.

---
## Ứng dụng của học máy

Ngày nay, các ứng dụng của học máy hiện diện gần như ở khắp mọi nơi và phổ biến chẳng kém gì dữ liệu đang lưu chuyển trong xã hội chúng ta, được tạo ra bởi điện thoại thông minh, thiết bị kết nối và các hệ thống khác. Xét đến tiềm năng to lớn của các thuật toán học máy tiên tiến nhất, các nhà nghiên cứu đã và đang tìm hiểu khả năng giải quyết những vấn đề thực tế đa chiều và liên ngành của chúng, với nhiều kết quả tích cực.

---
## Ví dụ về ứng dụng ML

**Bạn có thể ứng dụng học máy theo nhiều cách**:

- Dự đoán khả năng mắc bệnh dựa trên bệnh sử hoặc hồ sơ y tế của bệnh nhân.
- Tận dụng dữ liệu thời tiết để dự đoán các hiện tượng thời tiết.
- Phân tích sắc thái cảm xúc của văn bản.
- Phát hiện tin giả để ngăn chặn sự lan truyền của tuyên truyền sai lệch.

Các lĩnh vực tài chính, kinh tế, khoa học Trái Đất, khám phá không gian, kỹ thuật y sinh, khoa học nhận thức và thậm chí cả khoa học xã hội nhân văn đã ứng dụng học máy để giải quyết những vấn đề khó khăn, đòi hỏi xử lý nhiều dữ liệu trong lĩnh vực của mình.

---
## Kết luận

Học máy tự động hóa quá trình khám phá quy luật bằng cách tìm ra những thông tin chuyên sâu có ý nghĩa từ dữ liệu thực tế hoặc dữ liệu được tạo ra. Công nghệ này đã chứng minh giá trị to lớn trong các ứng dụng kinh doanh, y tế, tài chính và nhiều lĩnh vực khác.

Trong tương lai gần, việc hiểu những kiến thức cơ bản về học máy sẽ trở thành điều cần thiết đối với mọi người thuộc mọi lĩnh vực, do công nghệ này đang được ứng dụng rộng rãi.

---
# 🚀 Thử thách

Hãy phác thảo trên giấy hoặc dùng một ứng dụng trực tuyến như [Excalidraw](https://excalidraw.com/), những hiểu biết của bạn về sự khác biệt giữa AI, ML, học sâu và khoa học dữ liệu. Hãy nêu thêm một số loại vấn đề mà mỗi kỹ thuật này có thể giải quyết hiệu quả.

# [Bài kiểm tra sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Ôn tập & Tự học

Để tìm hiểu thêm về cách làm việc với các thuật toán ML trên nền tảng đám mây, hãy theo dõi [Lộ trình học tập](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Hãy tham gia [Lộ trình học tập](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) về những kiến thức cơ bản của ML.

---
# Bài tập

[Bắt đầu và sẵn sàng sử dụng](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->