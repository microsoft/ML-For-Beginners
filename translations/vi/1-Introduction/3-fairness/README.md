# Xây dựng giải pháp học máy với AI có trách nhiệm
 
![Tóm tắt về AI có trách nhiệm trong học máy dưới dạng sketchnote](../../../../translated_images/vi/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote của [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Giới thiệu

Trong chương trình học này, bạn sẽ bắt đầu khám phá cách học máy đang và có thể tác động đến cuộc sống hằng ngày của chúng ta. Ngay cả hiện nay, các hệ thống và mô hình cũng tham gia vào những quyết định thường nhật, chẳng hạn như chẩn đoán y tế, phê duyệt khoản vay hoặc phát hiện gian lận. Vì vậy, điều quan trọng là các mô hình này hoạt động tốt và đưa ra kết quả đáng tin cậy. Cũng như mọi ứng dụng phần mềm, hệ thống AI có thể không đáp ứng kỳ vọng hoặc tạo ra kết quả không mong muốn. Do đó, điều thiết yếu là có thể hiểu và giải thích hành vi của mô hình AI. 

Hãy tưởng tượng điều gì có thể xảy ra khi dữ liệu bạn dùng để xây dựng các mô hình này thiếu một số nhóm nhân khẩu học, chẳng hạn như chủng tộc, giới tính, quan điểm chính trị, tôn giáo, hoặc đại diện cho những nhóm này một cách không cân xứng. Điều gì xảy ra khi kết quả của mô hình được diễn giải theo hướng thiên vị một nhóm nhân khẩu học nào đó? Hệ quả đối với ứng dụng là gì? Ngoài ra, điều gì sẽ xảy ra khi mô hình tạo ra kết quả bất lợi và gây hại cho mọi người? Ai chịu trách nhiệm về hành vi của hệ thống AI? Đây là một số câu hỏi chúng ta sẽ tìm hiểu trong chương trình học này. 

Trong bài học này, bạn sẽ: 

- Nâng cao nhận thức về tầm quan trọng của tính công bằng trong học máy và những tác hại liên quan đến sự thiếu công bằng.
- Làm quen với việc khám phá các trường hợp ngoại lệ và tình huống bất thường để đảm bảo độ tin cậy và an toàn
- Hiểu được nhu cầu trao quyền cho mọi người bằng cách thiết kế các hệ thống toàn diện
- Khám phá tầm quan trọng thiết yếu của việc bảo vệ quyền riêng tư và bảo mật dữ liệu cũng như con người
- Nhận thấy tầm quan trọng của cách tiếp cận hộp kính nhằm giải thích hành vi của các mô hình AI
- Lưu ý rằng trách nhiệm giải trình là yếu tố thiết yếu để xây dựng lòng tin vào các hệ thống AI

## Điều kiện tiên quyết

Để chuẩn bị, vui lòng hoàn thành Lộ trình học "Các nguyên tắc AI có trách nhiệm" và xem video bên dưới về chủ đề này:

Tìm hiểu thêm về AI có trách nhiệm bằng cách theo dõi [Lộ trình học](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Cách tiếp cận AI có trách nhiệm của Microsoft](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Nhấp vào hình ảnh phía trên để xem video: Cách tiếp cận AI có trách nhiệm của Microsoft

## Công bằng

Các hệ thống AI nên đối xử công bằng với mọi người và tránh tác động khác nhau đến những nhóm người tương đồng. Ví dụ, khi hệ thống AI đưa ra hướng dẫn về điều trị y tế, đơn xin vay vốn hoặc việc làm, hệ thống nên đưa ra cùng một khuyến nghị cho tất cả những người có triệu chứng, hoàn cảnh tài chính hoặc trình độ chuyên môn tương tự. Mỗi chúng ta đều mang theo những thiên kiến được hình thành từ trước, ảnh hưởng đến quyết định và hành động của mình. Những thiên kiến này có thể hiện diện trong dữ liệu dùng để huấn luyện hệ thống AI. Đôi khi, sự sai lệch như vậy xảy ra ngoài ý muốn. Thường rất khó nhận biết một cách có ý thức khi nào ta đang đưa thiên kiến vào dữ liệu. 

**“Sự thiếu công bằng”** bao gồm những tác động tiêu cực, hay “tác hại”, đối với một nhóm người, chẳng hạn như các nhóm được xác định theo chủng tộc, giới tính, độ tuổi hoặc tình trạng khuyết tật. Những tác hại chính liên quan đến sự công bằng có thể được phân loại như sau: 

- **Phân bổ**, chẳng hạn như ưu tiên giới tính hoặc sắc tộc này hơn giới tính hoặc sắc tộc khác.
- **Chất lượng dịch vụ**. Nếu bạn huấn luyện dữ liệu cho một tình huống cụ thể nhưng thực tế phức tạp hơn nhiều, dịch vụ sẽ hoạt động kém hiệu quả. Ví dụ, một hộp đựng xà phòng rửa tay tự động dường như không thể nhận diện những người có làn da sẫm màu. [Tham khảo](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Bôi nhọ**. Chỉ trích và gán nhãn bất công cho một thứ hoặc một người nào đó. Ví dụ, một công nghệ gắn nhãn hình ảnh từng tai tiếng vì gắn nhãn sai hình ảnh người có làn da sẫm màu thành khỉ đột.
- **Đại diện quá mức hoặc thiếu đại diện**. Ý tưởng này nói đến việc một nhóm nhất định không xuất hiện trong một ngành nghề nào đó; mọi dịch vụ hoặc chức năng tiếp tục thúc đẩy điều này đều góp phần gây hại.
- **Định kiến khuôn mẫu**. Gán các thuộc tính định sẵn cho một nhóm cụ thể. Ví dụ, hệ thống dịch ngôn ngữ giữa tiếng Anh và tiếng Thổ Nhĩ Kỳ có thể mắc lỗi do những từ ngữ mang định kiến về giới tính.

![bản dịch sang tiếng Thổ Nhĩ Kỳ](../../../../translated_images/vi/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> bản dịch sang tiếng Thổ Nhĩ Kỳ

![bản dịch ngược sang tiếng Anh](../../../../translated_images/vi/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> bản dịch ngược sang tiếng Anh

Khi thiết kế và kiểm thử các hệ thống AI, chúng ta cần đảm bảo AI công bằng và không được lập trình để đưa ra những quyết định thiên vị hoặc phân biệt đối xử—những quyết định mà con người cũng bị cấm đưa ra. Đảm bảo tính công bằng trong AI và học máy vẫn là một thách thức xã hội-kỹ thuật phức tạp. 

### Độ tin cậy và an toàn

Để xây dựng lòng tin, các hệ thống AI cần đáng tin cậy, an toàn và nhất quán trong những điều kiện bình thường lẫn bất ngờ. Điều quan trọng là phải biết các hệ thống AI sẽ hoạt động như thế nào trong nhiều tình huống khác nhau, đặc biệt là các trường hợp ngoại lệ. Khi xây dựng giải pháp AI, cần tập trung đáng kể vào cách xử lý nhiều hoàn cảnh khác nhau mà giải pháp AI có thể gặp phải. Ví dụ, xe tự lái cần đặt sự an toàn của mọi người lên hàng đầu. Do đó, AI vận hành xe cần cân nhắc mọi tình huống có thể gặp phải, chẳng hạn như ban đêm, giông bão hoặc bão tuyết, trẻ em chạy băng qua đường, thú cưng, công trình xây dựng trên đường, v.v. Khả năng xử lý đáng tin cậy và an toàn nhiều điều kiện khác nhau của một hệ thống AI cho thấy mức độ dự liệu mà nhà khoa học dữ liệu hoặc nhà phát triển AI đã cân nhắc trong quá trình thiết kế hoặc kiểm thử hệ thống.  

> [🎥 Nhấp vào đây để xem video: Độ tin cậy và an toàn trong AI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Tính toàn diện

Các hệ thống AI nên được thiết kế để thu hút và trao quyền cho tất cả mọi người. Khi thiết kế và triển khai hệ thống AI, nhà khoa học dữ liệu và nhà phát triển AI xác định cũng như xử lý những rào cản tiềm ẩn trong hệ thống có thể vô tình loại trừ một số người. Ví dụ, trên thế giới có 1 tỷ người khuyết tật. Với sự phát triển của AI, họ có thể tiếp cận nhiều thông tin và cơ hội hơn trong cuộc sống hằng ngày một cách dễ dàng hơn. Việc giải quyết các rào cản tạo ra cơ hội đổi mới và phát triển các sản phẩm AI với trải nghiệm tốt hơn, mang lại lợi ích cho tất cả mọi người. 

> [🎥 Nhấp vào đây để xem video: Tính toàn diện trong AI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Bảo mật và quyền riêng tư 

Các hệ thống AI nên an toàn và tôn trọng quyền riêng tư của mọi người. Mọi người ít tin tưởng hơn vào những hệ thống khiến quyền riêng tư, thông tin hoặc tính mạng của họ gặp rủi ro. Khi huấn luyện mô hình học máy, chúng ta dựa vào dữ liệu để tạo ra kết quả tốt nhất. Khi làm như vậy, cần xem xét nguồn gốc và tính toàn vẹn của dữ liệu. Ví dụ, dữ liệu do người dùng gửi hay được công khai? Tiếp theo, trong quá trình làm việc với dữ liệu, điều quan trọng là phát triển các hệ thống AI có thể bảo vệ thông tin bí mật và chống lại các cuộc tấn công. Khi AI ngày càng phổ biến, việc bảo vệ quyền riêng tư và bảo mật thông tin cá nhân cũng như thông tin kinh doanh quan trọng trở nên cấp thiết và phức tạp hơn. Các vấn đề về quyền riêng tư và bảo mật dữ liệu đòi hỏi sự chú ý đặc biệt trong lĩnh vực AI, vì hệ thống AI cần truy cập dữ liệu để đưa ra dự đoán và quyết định chính xác, có cơ sở về con người. 

> [🎥 Nhấp vào đây để xem video: Bảo mật trong AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Với tư cách là một ngành, chúng ta đã đạt được những tiến bộ đáng kể về quyền riêng tư và bảo mật, phần lớn nhờ các quy định như GDPR (Quy định chung về bảo vệ dữ liệu). 
- Tuy nhiên, với các hệ thống AI, chúng ta phải thừa nhận sự giằng co giữa nhu cầu có thêm dữ liệu cá nhân để cá nhân hóa và nâng cao hiệu quả của hệ thống với quyền riêng tư. 
- Cũng như khi máy tính kết nối với nhau qua internet ra đời, chúng ta đang chứng kiến số lượng vấn đề bảo mật liên quan đến AI tăng mạnh. 
- Đồng thời, chúng ta cũng đã thấy AI được sử dụng để cải thiện bảo mật. Chẳng hạn, ngày nay, hầu hết các phần mềm quét chống vi-rút hiện đại đều sử dụng phương pháp phỏng đoán dựa trên AI. 
- Chúng ta cần đảm bảo các quy trình Khoa học dữ liệu kết hợp hài hòa với những phương pháp thực hành mới nhất về quyền riêng tư và bảo mật. 


### Tính minh bạch
Các hệ thống AI nên dễ hiểu. Một phần thiết yếu của tính minh bạch là giải thích hành vi của các hệ thống AI và các thành phần của chúng. Để nâng cao mức độ hiểu biết về hệ thống AI, các bên liên quan cần hiểu cách thức và lý do hệ thống hoạt động, nhờ đó họ có thể xác định các vấn đề tiềm ẩn về hiệu suất, mối lo ngại về an toàn và quyền riêng tư, thiên kiến, các hoạt động loại trừ hoặc kết quả ngoài ý muốn. Chúng tôi cũng tin rằng những người sử dụng hệ thống AI nên trung thực và thẳng thắn về thời điểm, lý do và cách họ chọn triển khai các hệ thống này, cũng như những hạn chế của chúng. Ví dụ, nếu một ngân hàng sử dụng hệ thống AI để hỗ trợ quyết định cho vay tiêu dùng, điều quan trọng là phải xem xét kết quả và hiểu dữ liệu nào ảnh hưởng đến các khuyến nghị của hệ thống. Các chính phủ đang bắt đầu quản lý AI trong nhiều ngành, vì vậy các nhà khoa học dữ liệu và tổ chức phải giải thích liệu hệ thống AI có đáp ứng các yêu cầu quy định hay không, đặc biệt khi xảy ra kết quả không mong muốn. 

> [🎥 Nhấp vào đây để xem video: Tính minh bạch trong AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Vì các hệ thống AI rất phức tạp nên khó hiểu cách chúng hoạt động và diễn giải kết quả. 
- Sự thiếu hiểu biết này ảnh hưởng đến cách quản lý, vận hành và ghi chép tài liệu về các hệ thống này. 
- Quan trọng hơn, sự thiếu hiểu biết này ảnh hưởng đến các quyết định được đưa ra dựa trên kết quả mà những hệ thống này tạo ra. 

### Trách nhiệm giải trình 
 
Những người thiết kế và triển khai hệ thống AI phải chịu trách nhiệm về cách hệ thống của họ hoạt động. Nhu cầu giải trình đặc biệt quan trọng đối với các công nghệ có ứng dụng nhạy cảm như nhận dạng khuôn mặt. Gần đây, nhu cầu về công nghệ nhận dạng khuôn mặt ngày càng tăng, đặc biệt từ các cơ quan thực thi pháp luật nhìn thấy tiềm năng sử dụng công nghệ này trong những việc như tìm trẻ em mất tích. Tuy nhiên, chính phủ có thể sử dụng những công nghệ này để đe dọa các quyền tự do cơ bản của người dân, chẳng hạn như bằng cách cho phép giám sát liên tục một số cá nhân. Vì vậy, các nhà khoa học dữ liệu và tổ chức cần chịu trách nhiệm về tác động của hệ thống AI đối với cá nhân hoặc xã hội.

[![Nhà nghiên cứu AI hàng đầu cảnh báo về giám sát hàng loạt thông qua nhận dạng khuôn mặt](../../../../translated_images/vi/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Nhấp vào hình ảnh phía trên để xem video: Cảnh báo về giám sát hàng loạt thông qua nhận dạng khuôn mặt 

Sau cùng, một trong những câu hỏi lớn nhất đối với thế hệ chúng ta—thế hệ đầu tiên đưa AI vào xã hội—là làm sao đảm bảo máy tính luôn phải giải trình với con người và những người thiết kế máy tính phải chịu trách nhiệm trước mọi người khác.

## Đánh giá tác động 

Trước khi huấn luyện mô hình học máy, điều quan trọng là phải tiến hành đánh giá tác động để hiểu mục đích của hệ thống AI; mục đích sử dụng dự kiến; nơi hệ thống sẽ được triển khai; và những ai sẽ tương tác với hệ thống. Những thông tin này hữu ích cho người đánh giá((số nhiều)) hoặc người kiểm thử khi đánh giá hệ thống, giúp họ biết cần cân nhắc những yếu tố nào để xác định các rủi ro tiềm ẩn và hệ quả dự kiến.

Sau đây là những lĩnh vực cần tập trung khi tiến hành đánh giá tác động:

* **Tác động bất lợi đối với cá nhân**.  Nhận biết mọi hạn chế hoặc yêu cầu, trường hợp sử dụng không được hỗ trợ hoặc giới hạn đã biết có thể cản trở hiệu suất của hệ thống là điều thiết yếu để đảm bảo hệ thống không bị sử dụng theo cách có thể gây hại cho cá nhân.
* **Yêu cầu về dữ liệu**.  Hiểu được hệ thống sẽ sử dụng dữ liệu như thế nào và ở đâu giúp người đánh giá xác định mọi yêu cầu về dữ liệu mà bạn cần lưu ý, (ví dụ: các quy định dữ liệu GDPR hoặc HIPAA). Ngoài ra, hãy kiểm tra xem nguồn hoặc lượng dữ liệu có đủ để huấn luyện hay không.
* **Tóm tắt tác động**.  Tổng hợp danh sách những tác hại tiềm ẩn có thể phát sinh từ việc sử dụng hệ thống. Trong suốt vòng đời ML, hãy xem xét liệu các vấn đề đã xác định có được giảm thiểu hoặc xử lý hay chưa.
* **Các mục tiêu áp dụng** cho từng nguyên tắc cốt lõi trong số sáu nguyên tắc. Đánh giá xem các mục tiêu của từng nguyên tắc đã đạt được hay chưa và còn thiếu sót nào không.


## Gỡ lỗi với AI có trách nhiệm  

Tương tự như gỡ lỗi ứng dụng phần mềm, gỡ lỗi hệ thống AI là quá trình cần thiết để xác định và khắc phục vấn đề trong hệ thống. Có nhiều yếu tố khiến mô hình không hoạt động như kỳ vọng hoặc không có trách nhiệm. Hầu hết các chỉ số hiệu suất mô hình truyền thống là các giá trị tổng hợp định lượng về hiệu suất của mô hình, nên không đủ để phân tích cách mô hình vi phạm các nguyên tắc AI có trách nhiệm. Hơn nữa, mô hình học máy là một hộp đen, khiến việc hiểu nguyên nhân tạo ra kết quả hoặc giải thích khi mô hình mắc lỗi trở nên khó khăn. Ở phần sau của khóa học này, chúng ta sẽ học cách sử dụng bảng điều khiển AI có trách nhiệm để hỗ trợ gỡ lỗi hệ thống AI. Bảng điều khiển cung cấp một công cụ toàn diện giúp nhà khoa học dữ liệu và nhà phát triển AI thực hiện:

* **Phân tích lỗi**.  Xác định phân bố lỗi của mô hình có thể ảnh hưởng đến tính công bằng hoặc độ tin cậy của hệ thống.
* **Tổng quan mô hình**. Khám phá những điểm chênh lệch về hiệu suất mô hình giữa các nhóm dữ liệu.
* **Phân tích dữ liệu**.  Hiểu phân bố dữ liệu và xác định mọi thiên kiến tiềm ẩn trong dữ liệu có thể dẫn đến các vấn đề về công bằng, tính toàn diện và độ tin cậy.
* **Khả năng diễn giải mô hình**. Hiểu những yếu tố tác động hoặc ảnh hưởng đến dự đoán của mô hình. Điều này giúp giải thích hành vi của mô hình, vốn rất quan trọng đối với tính minh bạch và trách nhiệm giải trình.


## 🚀 Thử thách 
 
Để ngăn ngừa tác hại ngay từ đầu, chúng ta nên: 

- đảm bảo những người làm việc trên các hệ thống có xuất thân và góc nhìn đa dạng 
- đầu tư vào các tập dữ liệu phản ánh sự đa dạng trong xã hội 
- phát triển các phương pháp tốt hơn trong suốt vòng đời học máy để phát hiện và khắc phục AI thiếu trách nhiệm khi điều đó xảy ra 

Hãy nghĩ về những tình huống thực tế mà sự thiếu đáng tin cậy của mô hình thể hiện rõ trong quá trình xây dựng và sử dụng mô hình. Chúng ta còn nên cân nhắc điều gì? 

## [Bài kiểm tra sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Ôn tập và tự học 
 
Trong bài học này, bạn đã tìm hiểu một số khái niệm cơ bản về tính công bằng và sự thiếu công bằng trong học máy.  
 
Xem hội thảo này để tìm hiểu sâu hơn về các chủ đề: 

- Hướng tới AI có trách nhiệm: Đưa các nguyên tắc vào thực tiễn, của Besmira Nushi, Mehrnoosh Sameki và Amit Sharma

[![RAI Toolbox: Khung nguồn mở để xây dựng AI có trách nhiệm](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Nhấp vào hình ảnh phía trên để xem video: RAI Toolbox: Khung nguồn mở để xây dựng AI có trách nhiệm, của Besmira Nushi, Mehrnoosh Sameki và Amit Sharma

Ngoài ra, hãy đọc: 

- Trung tâm tài nguyên về RAI của Microsoft: [Tài nguyên về AI có trách nhiệm – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Nhóm nghiên cứu FATE của Microsoft: [FATE: Công bằng, Trách nhiệm giải trình, Minh bạch và Đạo đức trong AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Kho GitHub của Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Tìm hiểu về các công cụ của Azure Machine Learning để đảm bảo tính công bằng:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Bài tập

[Khám phá RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->