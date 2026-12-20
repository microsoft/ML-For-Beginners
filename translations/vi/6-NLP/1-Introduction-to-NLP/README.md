# Giới thiệu về xử lý ngôn ngữ tự nhiên

Bài học này trình bày sơ lược lịch sử và các khái niệm quan trọng về *xử lý ngôn ngữ tự nhiên*, một lĩnh vực con của *ngôn ngữ học tính toán*.

## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Giới thiệu

NLP, như cách gọi phổ biến, là một trong những lĩnh vực nổi tiếng nhất mà học máy được ứng dụng và đưa vào sử dụng trong các phần mềm thực tế.

✅ Bạn có thể nghĩ ra phần mềm nào mình dùng hằng ngày có thể tích hợp NLP không? Còn các chương trình xử lý văn bản hoặc ứng dụng di động mà bạn thường dùng thì sao?

Bạn sẽ tìm hiểu về:

- **Ý tưởng về ngôn ngữ**. Ngôn ngữ phát triển như thế nào và những lĩnh vực nghiên cứu chính là gì.
- **Định nghĩa và khái niệm**. Bạn cũng sẽ tìm hiểu các định nghĩa và khái niệm về cách máy tính xử lý văn bản, bao gồm phân tích cú pháp, ngữ pháp và xác định danh từ, động từ. Bài học này có một số bài tập lập trình và giới thiệu một số khái niệm quan trọng mà bạn sẽ học cách lập trình trong các bài học tiếp theo.

## Ngôn ngữ học tính toán

Ngôn ngữ học tính toán là một lĩnh vực nghiên cứu và phát triển đã tồn tại trong nhiều thập kỷ, nghiên cứu cách máy tính có thể xử lý, thậm chí hiểu, dịch và giao tiếp bằng ngôn ngữ. Xử lý ngôn ngữ tự nhiên (NLP) là một lĩnh vực liên quan, tập trung vào cách máy tính xử lý ngôn ngữ “tự nhiên”, hay ngôn ngữ của con người.

### Ví dụ - đọc chính tả bằng điện thoại

Nếu bạn từng đọc chính tả cho điện thoại thay vì gõ chữ hoặc đặt câu hỏi cho trợ lý ảo, lời nói của bạn đã được chuyển thành văn bản rồi xử lý hoặc *phân tích cú pháp* từ ngôn ngữ bạn đã nói. Sau đó, các từ khóa được phát hiện sẽ được xử lý thành định dạng mà điện thoại hoặc trợ lý có thể hiểu và thực hiện theo.

![khả năng hiểu](../../../../translated_images/vi/comprehension.619708fc5959b0f6.webp)
> Hiểu ngôn ngữ thực sự là việc khó! Hình ảnh của [Jen Looper](https://twitter.com/jenlooper)

### Công nghệ này được tạo ra như thế nào?

Điều này có thể thực hiện được vì có người đã viết một chương trình máy tính để làm việc đó. Vài thập kỷ trước, một số nhà văn khoa học viễn tưởng dự đoán rằng con người chủ yếu sẽ nói chuyện với máy tính, và máy tính sẽ luôn hiểu chính xác ý họ. Đáng tiếc, vấn đề này hóa ra khó hơn nhiều người tưởng. Dù ngày nay chúng ta đã hiểu rõ hơn rất nhiều, vẫn còn những thách thức đáng kể để đạt được khả năng xử lý ngôn ngữ tự nhiên “hoàn hảo”, đặc biệt là khi hiểu ý nghĩa của một câu. Đây là vấn đề đặc biệt khó khi cần hiểu sự hài hước hoặc phát hiện cảm xúc như lời mỉa mai trong câu.

Đến đây, có thể bạn nhớ lại những giờ học ở trường khi giáo viên giảng về các thành phần ngữ pháp trong câu. Ở một số quốc gia, học sinh được học ngữ pháp và ngôn ngữ học như một môn riêng, nhưng tại nhiều nơi, các chủ đề này được lồng ghép vào việc học ngôn ngữ: hoặc là tiếng mẹ đẻ ở trường tiểu học (học đọc và viết) và có thể là ngoại ngữ thứ hai ở trường trung học cơ sở hoặc trung học phổ thông. Đừng lo nếu bạn chưa giỏi phân biệt danh từ với động từ hay trạng từ với tính từ!

Nếu bạn gặp khó khăn khi phân biệt *thì hiện tại đơn* với *thì hiện tại tiếp diễn*, thì bạn không phải người duy nhất. Đây là điều khó với nhiều người, kể cả người bản ngữ. Tin tốt là máy tính rất giỏi áp dụng các quy tắc hình thức, và bạn sẽ học cách viết mã có thể *phân tích cú pháp* một câu cũng tốt như con người. Thách thức lớn hơn mà bạn sẽ tìm hiểu sau này là hiểu *ý nghĩa*, và *sắc thái cảm xúc*, của một câu.

## Kiến thức tiên quyết

Kiến thức tiên quyết chính cho bài học này là khả năng đọc và hiểu ngôn ngữ được dùng trong bài. Không có bài toán hay phương trình nào cần giải. Tác giả ban đầu viết bài học này bằng tiếng Anh, nhưng bài cũng đã được dịch sang các ngôn ngữ khác, vì vậy bạn có thể đang đọc bản dịch. Có những ví dụ sử dụng một số ngôn ngữ khác nhau (để so sánh các quy tắc ngữ pháp khác nhau giữa các ngôn ngữ). Những ví dụ này *không được* dịch, nhưng phần giải thích thì có, nên ý nghĩa vẫn sẽ rõ ràng.

Trong các bài tập lập trình, bạn sẽ dùng Python và các ví dụ sử dụng Python 3.8.

Trong phần này, bạn sẽ cần và sử dụng:

- **Kiến thức về Python 3**.  Kiến thức lập trình bằng Python 3; bài học này sử dụng nhập dữ liệu, vòng lặp, đọc tệp và mảng.
- **Visual Studio Code + tiện ích mở rộng**. Chúng ta sẽ sử dụng Visual Studio Code và tiện ích mở rộng Python của phần mềm này. Bạn cũng có thể dùng IDE Python mà mình chọn.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) là một thư viện xử lý văn bản đơn giản hóa dành cho Python. Hãy làm theo hướng dẫn trên trang TextBlob để cài đặt thư viện vào hệ thống của bạn (đồng thời cài đặt cả các ngữ liệu, như minh họa bên dưới):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Mẹo: Bạn có thể chạy Python trực tiếp trong môi trường VS Code. Xem [tài liệu](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) để biết thêm thông tin.

## Giao tiếp với máy móc

Lịch sử nỗ lực giúp máy tính hiểu ngôn ngữ con người đã kéo dài nhiều thập kỷ, và một trong những nhà khoa học đầu tiên xem xét xử lý ngôn ngữ tự nhiên là *Alan Turing*.

### “Phép thử Turing”

Khi Turing nghiên cứu *trí tuệ nhân tạo* vào những năm 1950, ông đã cân nhắc liệu có thể đưa ra một bài kiểm tra hội thoại cho con người và máy tính (thông qua trao đổi bằng văn bản) trong đó người tham gia trò chuyện không biết mình đang trò chuyện với một người khác hay một chiếc máy tính.

Nếu sau một khoảng thời gian trò chuyện nhất định, con người không thể xác định câu trả lời có phải do máy tính đưa ra hay không, liệu có thể nói chiếc máy tính đang *suy nghĩ*?

### Nguồn cảm hứng - “trò chơi bắt chước”

Ý tưởng này bắt nguồn từ một trò chơi tiệc tùng có tên *Trò chơi bắt chước* trong đó một người thẩm vấn ở riêng trong một căn phòng và được giao nhiệm vụ xác định hai người (ở một căn phòng khác) lần lượt là nam hay nữ. Người thẩm vấn có thể gửi câu hỏi bằng văn bản và phải cố nghĩ ra những câu hỏi mà câu trả lời viết ra sẽ tiết lộ giới tính của người bí ẩn. Tất nhiên, những người chơi trong căn phòng kia cố đánh lừa người thẩm vấn bằng cách trả lời sao cho gây hiểu nhầm hoặc làm người thẩm vấn bối rối, đồng thời vẫn tạo vẻ như đang trả lời thành thật.

### Phát triển Eliza

Vào những năm 1960, một nhà khoa học của MIT tên là *Joseph Weizenbaum* đã phát triển [*Eliza*](https://wikipedia.org/wiki/ELIZA), một “nhà trị liệu” máy tính đặt câu hỏi cho con người và tạo cảm giác như hiểu được câu trả lời của họ. Tuy nhiên, dù Eliza có thể phân tích cú pháp câu và xác định một số cấu trúc ngữ pháp cùng từ khóa để đưa ra câu trả lời hợp lý, không thể nói rằng nó *hiểu* câu đó. Nếu Eliza nhận được một câu theo cấu trúc "**Tôi đang** <u>buồn</u>” thì có thể sắp xếp lại và thay thế các từ trong câu để tạo thành câu trả lời “Bạn đã buồn được bao lâu **rồi** <u>”</u>". 

Điều này tạo ấn tượng rằng Eliza hiểu câu nói và đang hỏi tiếp, trong khi thực tế nó chỉ thay đổi thì và thêm một vài từ. Nếu Eliza không xác định được từ khóa nào có câu trả lời tương ứng, nó sẽ đưa ra một câu trả lời ngẫu nhiên có thể phù hợp với nhiều câu nói khác nhau. Eliza có thể dễ dàng bị đánh lừa; chẳng hạn, nếu người dùng viết "**Bạn là** một <u>chiếc xe đạp</u>” thì nó có thể trả lời “Tôi đã là **bao lâu** một <u>chiếc xe đạp</u>?”, thay vì đưa ra câu trả lời có suy nghĩ hơn.

[![Trò chuyện với Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Nhấp vào hình ảnh phía trên để xem video về chương trình ELIZA nguyên bản

> Lưu ý: Bạn có thể đọc mô tả ban đầu về [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) được xuất bản năm 1966 nếu có tài khoản ACM. Hoặc đọc về Eliza trên [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Bài tập - lập trình một bot hội thoại cơ bản

Một bot hội thoại, như Eliza, là chương trình gợi người dùng nhập dữ liệu và có vẻ như hiểu rồi trả lời một cách thông minh. Khác với Eliza, bot của chúng ta sẽ không có nhiều quy tắc để tạo vẻ như đang trò chuyện thông minh. Thay vào đó, bot chỉ có một khả năng: duy trì cuộc trò chuyện bằng các câu trả lời ngẫu nhiên có thể dùng được trong hầu hết các cuộc trò chuyện đơn giản.

### Kế hoạch

Các bước xây dựng bot hội thoại:

1. In hướng dẫn cho người dùng biết cách tương tác với bot
2. Bắt đầu một vòng lặp
   1. Nhận dữ liệu người dùng nhập
   2. Nếu người dùng yêu cầu thoát thì thoát
   3. Xử lý dữ liệu người dùng nhập và xác định câu trả lời (trong trường hợp này, câu trả lời là một lựa chọn ngẫu nhiên từ danh sách các câu trả lời chung có thể dùng)
   4. In câu trả lời
3. quay lại bước 2

### Xây dựng bot

Tiếp theo, hãy tạo bot. Chúng ta sẽ bắt đầu bằng cách xác định một vài cụm từ.

1. Tự tạo bot này bằng Python với các câu trả lời ngẫu nhiên sau:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Dưới đây là một số kết quả mẫu để bạn tham khảo (dữ liệu người dùng nhập nằm trên các dòng bắt đầu bằng `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    Một lời giải khả thi cho bài tập là [tại đây](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Thử thách

Chọn một trong các mục “Dừng lại và suy ngẫm” ở trên, rồi thử triển khai mục đó bằng mã hoặc viết lời giải trên giấy bằng mã giả.

Trong bài học tiếp theo, bạn sẽ tìm hiểu một số phương pháp khác để phân tích cú pháp ngôn ngữ tự nhiên và học máy.

## [Bài kiểm tra sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Ôn tập và tự học

Hãy xem các tài liệu tham khảo bên dưới để đọc thêm.

### Tài liệu tham khảo

1. Schubert, Lenhart, “Ngôn ngữ học tính toán”, *Bách khoa toàn thư triết học Stanford* (Ấn bản mùa xuân năm 2020), Edward N. Zalta (biên tập), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Đại học Princeton, “Giới thiệu về WordNet.” [WordNet](https://wordnet.princeton.edu/). Đại học Princeton. 2010. 

## Bài tập 

[Tìm kiếm một bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->