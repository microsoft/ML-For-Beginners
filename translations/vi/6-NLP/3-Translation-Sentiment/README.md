# Dịch thuật và phân tích cảm xúc bằng ML

Trong các bài học trước, bạn đã học cách xây dựng một bot cơ bản bằng `TextBlob`, một thư viện tích hợp ML ở phía sau để thực hiện các tác vụ NLP cơ bản như trích xuất cụm danh từ. Một thách thức quan trọng khác trong ngôn ngữ học tính toán là _dịch thuật chính xác_ một câu từ ngôn ngữ nói hoặc viết này sang ngôn ngữ khác.

## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Dịch thuật là một vấn đề rất khó, càng phức tạp hơn bởi có hàng nghìn ngôn ngữ và mỗi ngôn ngữ có thể có các quy tắc ngữ pháp rất khác nhau. Một cách tiếp cận là chuyển các quy tắc ngữ pháp hình thức của một ngôn ngữ, chẳng hạn như tiếng Anh, thành một cấu trúc không phụ thuộc vào ngôn ngữ, rồi dịch bằng cách chuyển đổi cấu trúc đó trở lại thành một ngôn ngữ khác. Cách tiếp cận này có nghĩa là bạn sẽ thực hiện các bước sau:

1. **Nhận diện**. Nhận diện hoặc gắn thẻ các từ trong ngôn ngữ đầu vào thành danh từ, động từ, v.v.
2. **Tạo bản dịch**. Tạo bản dịch trực tiếp cho từng từ theo định dạng của ngôn ngữ đích.

### Câu ví dụ, từ tiếng Anh sang tiếng Ireland

Trong tiếng Anh, câu _Tôi cảm thấy vui_ gồm ba từ theo thứ tự:

- **chủ ngữ** (Tôi)
- **động từ** (cảm thấy)
- **tính từ** (vui)

Tuy nhiên, trong tiếng Ireland, cùng một câu có cấu trúc ngữ pháp rất khác — những cảm xúc như "*vui*" hoặc "*buồn*" được diễn đạt như thể chúng đang ở *trên* bạn.

Cụm từ tiếng Anh `I feel happy` trong tiếng Ireland sẽ là `Tá athas orm`. Một bản dịch *theo nghĩa đen* sẽ là `Happy is upon me`.

Người nói tiếng Ireland dịch sang tiếng Anh sẽ nói `I feel happy`, chứ không phải `Happy is upon me`, vì họ hiểu ý nghĩa của câu, dù các từ và cấu trúc câu khác nhau.

Trật tự hình thức của câu trong tiếng Ireland là:

- **động từ** (Tá hoặc là)
- **tính từ** (athas, nghĩa là vui)
- **chủ ngữ** (orm, nghĩa là trên tôi)

## Dịch thuật

Một chương trình dịch đơn giản có thể chỉ dịch từ, bỏ qua cấu trúc câu.

✅ Nếu khi trưởng thành, bạn đã học thêm một (ngôn ngữ thứ ba hoặc nhiều hơn) ngôn ngữ, có thể bạn đã bắt đầu bằng cách suy nghĩ bằng tiếng mẹ đẻ, dịch từng từ một khái niệm trong đầu sang ngôn ngữ thứ hai, rồi nói ra bản dịch của mình. Các chương trình dịch máy đơn giản cũng hoạt động tương tự. Điều quan trọng là vượt qua giai đoạn này để đạt được sự lưu loát!

Dịch đơn giản dẫn đến những bản dịch sai (và đôi khi rất buồn cười) : `I feel happy` dịch theo nghĩa đen thành `Mise bhraitheann athas` trong tiếng Ireland. Điều đó có nghĩa là (theo nghĩa đen) `me feel happy` và không phải là một câu tiếng Ireland hợp lệ. Dù tiếng Anh và tiếng Ireland được nói trên hai hòn đảo nằm sát cạnh nhau, đây vẫn là những ngôn ngữ rất khác nhau với cấu trúc ngữ pháp khác biệt.

> Bạn có thể xem một số video về truyền thống ngôn ngữ Ireland, chẳng hạn như [video này](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Các phương pháp học máy

Cho đến nay, bạn đã tìm hiểu cách tiếp cận xử lý ngôn ngữ tự nhiên dựa trên các quy tắc hình thức. Một cách tiếp cận khác là bỏ qua ý nghĩa của từ và _thay vào đó dùng học máy để phát hiện các mẫu_. Cách này có thể hiệu quả trong dịch thuật nếu bạn có nhiều văn bản (một *ngữ liệu*) hoặc các văn bản (*ngữ liệu*) bằng cả ngôn ngữ nguồn lẫn ngôn ngữ đích.

Ví dụ, hãy xét trường hợp của *Kiêu hãnh và Định kiến*, một tiểu thuyết tiếng Anh nổi tiếng do Jane Austen viết năm 1813. Nếu bạn tham khảo cuốn sách bằng tiếng Anh và một bản dịch của sách do con người thực hiện bằng *tiếng Pháp*, bạn có thể phát hiện những cụm từ trong bản này được _dịch theo cách diễn đạt tự nhiên_ sang bản kia. Bạn sẽ thực hiện việc đó trong chốc lát.

Ví dụ, khi một cụm từ tiếng Anh như `I have no money` được dịch theo nghĩa đen sang tiếng Pháp, nó có thể trở thành `Je n'ai pas de monnaie`. “Monnaie” là một từ dễ gây nhầm lẫn trong tiếng Pháp, vì “money” và “monnaie” không đồng nghĩa. Một cách dịch tốt hơn mà con người có thể chọn là `Je n'ai pas d'argent`, vì cách này truyền tải tốt hơn ý rằng bạn không có tiền (chứ không phải “tiền lẻ”, là nghĩa của “monnaie”).

![monnaie](../../../../translated_images/vi/monnaie.606c5fa8369d5c3b.webp)

> Ảnh của [Jen Looper](https://twitter.com/jenlooper)

Nếu một mô hình ML có đủ bản dịch do con người thực hiện để xây dựng mô hình, nó có thể cải thiện độ chính xác của bản dịch bằng cách nhận diện các mẫu phổ biến trong những văn bản đã được người nói thành thạo cả hai ngôn ngữ dịch trước đó.

### Bài tập tùy chọn - dịch máy

`TextBlob.translate()` đã bị loại bỏ trong TextBlob 0.18.0. Các bài tập phân tích cảm xúc cục bộ bên dưới sử dụng `TextBlob` và không cần dịch vụ dịch thuật. Nếu muốn tìm hiểu về dịch máy, bạn có thể tùy chọn sử dụng `GoogleTranslator` từ thư viện `deep-translator` .

Dịch trực tiếp là tùy chọn. Nếu bạn có kết nối internet và Google Translate khả dụng, hãy cài đặt các thư viện trong môi trường Python đang hoạt động của bạn:

```bash
python -m pip install deep-translator textblob
```

Thử câu mở đầu nổi tiếng của **Kiêu hãnh và Định kiến**. Khi chạy ví dụ này, câu sẽ được gửi đến dịch vụ dịch thuật bên ngoài của Google. Vì vậy, chỉ sử dụng đoạn văn đã xuất bản này của Jane Austen, tuyệt đối không dùng văn bản cá nhân, riêng tư hoặc nhạy cảm:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate có thể tạo ra bản dịch như sau: “C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!”. Đây là ví dụ minh họa, không phải kết quả từ lần chạy hiện tại của bạn; kết quả chính xác có thể thay đổi khi dịch vụ được cập nhật.

Hãy so sánh với bản dịch tiếng Pháp năm 1932 của cuốn sách do V. Leconte và Ch. Pressoir thực hiện:

“C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.”

Bản dịch năm 1932 có thêm chi tiết không xuất hiện trong câu gốc. Hãy dùng các ví dụ để xem xét cách lựa chọn khi dịch có thể ảnh hưởng đến ý nghĩa và ngữ cảnh; bản dịch máy không phải lúc nào cũng tốt hơn bản dịch của con người, và ngược lại.

> Điều gì đang diễn ra ở đây? Ở phía sau, `GoogleTranslator` sử dụng Google Translate, một AI tinh vi có khả năng phân tích hàng triệu cụm từ để dự đoán chuỗi phù hợp nhất cho nhiệm vụ trước mắt. Ví dụ này cần kết nối internet nhưng không cần khóa API. Văn bản sẽ được gửi đến dịch vụ bên ngoài, vì vậy đừng sử dụng văn bản nhạy cảm hoặc riêng tư. Tình trạng dịch vụ và giới hạn tần suất có thể ảnh hưởng đến bài tập.

Nếu bạn không truy cập được Google Translate, hoặc dịch vụ không khả dụng hay bị giới hạn tần suất, hãy bỏ qua ví dụ trực tiếp và dùng hai ví dụ ở trên. Bạn không cần biết tiếng Pháp hoặc cài đặt thư viện: câu tiếng Anh nói rằng một người đàn ông giàu có, chưa kết hôn được cho là muốn có vợ. Đoạn văn năm 1932 tiếp tục mô tả những người hàng xóm xem ông là người chồng tiềm năng cho con gái họ. Ngữ cảnh này giúp bạn thảo luận về ý nghĩa, nhưng độ dài tự nó không cho biết bản dịch chính xác hay có sắc thái ra sao. Sau đó, hãy suy ngẫm:

- Những ý nào trong câu tiếng Anh xuất hiện ở mỗi ví dụ? Ý nào được bổ sung trong đoạn văn năm 1932?
- Ngữ cảnh được bổ sung đó ảnh hưởng đến ý nghĩa và độ chính xác như thế nào?
- Bạn có thể nhận xét gì về độ dài và cách diễn đạt? Muốn đánh giá chính xác ý nghĩa hoặc sắc thái thì cần biết tiếng Pháp ở mức độ nào?
- Việc thêm chi tiết có tự động khiến bản dịch tốt hơn không? Vì sao có hoặc không?

✅ Nếu dịch trực tiếp khả dụng, hãy thử thêm một vài câu. So sánh kết quả với các ví dụ đã cung cấp và thảo luận xem khi nào những lựa chọn dịch khác nhau có thể hữu ích.

## Phân tích cảm xúc

Một lĩnh vực khác mà học máy có thể hoạt động rất tốt là phân tích cảm xúc. Cách tiếp cận không dùng ML là xác định các từ và cụm từ “tích cực” và “tiêu cực”. Sau đó, với một đoạn văn bản mới, tính tổng giá trị của các từ tích cực, tiêu cực và trung tính để xác định cảm xúc tổng thể. 

Cách tiếp cận này dễ bị đánh lừa, như bạn có thể đã thấy trong bài tập Marvin — câu `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` mang sắc thái mỉa mai và tiêu cực, nhưng thuật toán đơn giản lại nhận diện “tuyệt vời”, “đáng kinh ngạc”, “vui mừng” là tích cực, còn “lãng phí”, “mất” và “tối tăm” là tiêu cực. Những từ mang cảm xúc trái ngược này làm lệch kết quả cảm xúc tổng thể.

✅ Hãy dừng lại một chút và nghĩ xem chúng ta thể hiện sự mỉa mai như thế nào khi nói. Ngữ điệu đóng vai trò rất lớn. Hãy thử nói câu “Chà, bộ phim đó thật tuyệt vời” theo nhiều cách khác nhau để nhận ra giọng nói truyền tải ý nghĩa như thế nào.

### Các phương pháp ML

Cách tiếp cận ML là thu thập thủ công các văn bản tích cực và tiêu cực — bài đăng trên Twitter, bài phê bình phim hoặc bất cứ nội dung nào mà con người đã chấm điểm *và* ý kiến được viết ra. Sau đó, có thể áp dụng các kỹ thuật NLP vào ý kiến và điểm số để làm lộ ra các mẫu (ví dụ: bài phê bình phim tích cực thường có cụm từ “xứng đáng đoạt Oscar” nhiều hơn bài phê bình tiêu cực, hoặc bài đánh giá nhà hàng tích cực thường dùng từ “ẩm thực cao cấp” nhiều hơn từ “kinh tởm”).

> ⚖️ **Ví dụ**: Nếu bạn làm việc trong văn phòng của một chính trị gia và có một dự luật mới đang được thảo luận, cử tri có thể gửi email ủng hộ hoặc phản đối dự luật đó đến văn phòng. Giả sử bạn được giao nhiệm vụ đọc email và chia chúng thành hai nhóm, *ủng hộ* và *phản đối*. Nếu có rất nhiều email, bạn có thể bị quá tải khi cố đọc hết. Chẳng phải sẽ thật tuyệt nếu có một bot đọc hết, hiểu chúng và cho bạn biết mỗi email thuộc nhóm nào sao? 
> 
> Một cách để làm được điều đó là sử dụng Học máy. Bạn sẽ huấn luyện mô hình bằng một phần các email *phản đối* và một phần các email *ủng hộ* . Mô hình sẽ có xu hướng liên kết các cụm từ và từ ngữ với nhóm phản đối hoặc ủng hộ, *nhưng nó sẽ không hiểu nội dung*, mà chỉ biết một số từ và mẫu nhất định có khả năng xuất hiện cao hơn trong email *phản đối* hoặc email *ủng hộ* . Bạn có thể kiểm tra mô hình bằng một số email chưa dùng để huấn luyện, rồi xem liệu mô hình có đưa ra cùng kết luận với bạn không. Sau đó, khi đã hài lòng với độ chính xác của mô hình, bạn có thể xử lý các email sau này mà không cần đọc từng email.

✅ Quy trình này có giống những quy trình bạn đã thực hiện trong các bài học trước không?

## Bài tập - các câu thể hiện cảm xúc

Cảm xúc được đo bằng *độ phân cực* từ -1 đến 1; trong đó -1 biểu thị cảm xúc tiêu cực nhất và 1 biểu thị cảm xúc tích cực nhất. Cảm xúc cũng được đo bằng điểm khách quan (0) và chủ quan từ 0 đến 1. (1).

Hãy xem lại tác phẩm của Jane Austen *Kiêu hãnh và Định kiến*. Bạn có thể tìm văn bản ở đây, trên [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Ví dụ bên dưới trình bày một chương trình ngắn phân tích cảm xúc trong câu đầu tiên và câu cuối cùng của cuốn sách, rồi hiển thị độ phân cực và tính chủ quan của cảm xúc/cùng điểm khách quan.

Bài tập này chạy cục bộ bằng TextBlob, có trong [các gói cần thiết của khóa học](../../../../requirements.txt). Nếu chỉ làm bài tập này, hãy cài đặt bằng `python -m pip install textblob` trong môi trường đang hoạt động của bạn. Bạn không cần tải sách xuống hoặc `deep-translator` tính điểm cho hai câu này.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Đọc các giá trị `polarity` và `subjectivity` được in bên cạnh mỗi câu. TextBlob đánh giá câu nào tích cực hơn? Hãy so sánh lựa chọn của nó với cách bạn hiểu các từ *vận may* và *lòng biết ơn sâu sắc nhất*.

## Thử thách - kiểm tra độ phân cực cảm xúc

Nhiệm vụ của bạn là dùng độ phân cực cảm xúc để xác định liệu *Kiêu hãnh và Định kiến* có nhiều câu hoàn toàn tích cực hơn câu hoàn toàn tiêu cực hay không. Trong bài tập này, bạn có thể giả định điểm phân cực 1 hoặc -1 lần lượt biểu thị cảm xúc hoàn toàn tích cực hoặc tiêu cực.

**Các bước:**

1. Chọn **Văn bản thuần UTF-8** trên [trang sách của Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Lưu tệp đó với tên `pride.txt` bên cạnh notebook bạn sẽ chạy. Xóa phần siêu dữ liệu ở đầu và cuối, chỉ giữ lại nội dung cuốn sách. Với bài tập toàn văn này, TextBlob cũng cần bộ tách câu tiếng Anh của NLTK: hãy chạy `python -m nltk.downloader punkt_tab` một lần trong môi trường đang hoạt động của bạn.
2. Mở tệp trong Python và trích xuất nội dung thành một chuỗi
3. Tạo một TextBlob bằng chuỗi văn bản của cuốn sách
4. Dùng vòng lặp để phân tích từng câu trong sách
   1. Nếu độ phân cực là 1 hoặc -1, hãy lưu câu đó vào một mảng hoặc danh sách các thông điệp tích cực hoặc tiêu cực
5. Cuối cùng, in tất cả các câu tích cực và tiêu cực (riêng biệt) cùng số lượng mỗi loại.

Đây là một [lời giải mẫu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Kiểm tra kiến thức

1. Cảm xúc được xác định dựa trên các từ dùng trong câu, nhưng liệu đoạn mã có *hiểu* các từ đó không?
2. Bạn có cho rằng độ phân cực cảm xúc chính xác không, hay nói cách khác, bạn có *đồng ý* với các điểm số đó không?
   1. Cụ thể, bạn đồng ý hay không đồng ý rằng những câu sau có độ phân cực **tích cực** tuyệt đối?
      * “Các cô con gái, đúng là các cô có một người cha tuyệt vời!”, bà nói khi cánh cửa đã đóng.
      * “Tôi đoán là cô đã xem xét xong về ông Darcy,” cô Bingley nói; “vậy xin hỏi kết quả thế nào?” “Tôi hoàn toàn tin rằng ông Darcy chẳng có khuyết điểm nào.
      * Thật kỳ diệu khi những chuyện như thế này xảy ra!
      * Tôi vô cùng ghét những chuyện kiểu đó.
      * Tôi dám chắc Charlotte là một người quản lý xuất sắc.
      * “Điều này thật tuyệt vời”!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Ba câu tiếp theo được chấm là có cảm xúc tích cực tuyệt đối, nhưng đọc kỹ thì chúng không phải là những câu tích cực. Tại sao phân tích cảm xúc lại cho rằng chúng là những câu tích cực?
      * Tôi sẽ rất vui khi thời gian anh ấy ở Netherfield kết thúc!” “Tôi ước mình có thể nói điều gì đó để an ủi bạn,” Elizabeth đáp; “nhưng điều đó hoàn toàn nằm ngoài khả năng của tôi.
      * Giá mà tôi có thể thấy bạn hạnh phúc!
      * Nỗi khổ tâm của chúng tôi, Lizzy thân mến, thật lớn lao.
   3. Bạn đồng ý hay không đồng ý với sắc thái tuyệt đối **tiêu cực** của các câu sau đây?
      - Mọi người đều chán ghét sự kiêu ngạo của anh ta.
      - “Tôi muốn biết anh ấy cư xử thế nào khi ở giữa những người xa lạ.” “Vậy thì bạn sẽ được nghe—nhưng hãy chuẩn bị tinh thần trước, vì điều đó rất khủng khiếp.
      - Khoảng lặng ấy khiến Elizabeth vô cùng đau đớn.
      - Điều đó sẽ thật khủng khiếp!

✅ Bất kỳ người hâm mộ Jane Austen nào cũng sẽ hiểu rằng bà thường dùng các cuốn sách của mình để phê phán những khía cạnh lố bịch hơn của xã hội Anh thời Nhiếp chính. Elizabeth Bennett, nhân vật chính trong *Kiêu hãnh và Định kiến*, là một người quan sát xã hội tinh tế (như tác giả) và ngôn ngữ của cô thường chứa nhiều sắc thái. Ngay cả ông Darcy (đối tượng tình cảm trong truyện) cũng nhận xét về cách dùng ngôn ngữ tinh nghịch và trêu chọc của Elizabeth: "Tôi đã có đủ thời gian làm quen với cô để biết rằng đôi khi cô rất thích bày tỏ những ý kiến mà thực ra không phải là của mình."

---

## 🚀Thử thách

Bạn có thể làm cho Marvin tốt hơn nữa bằng cách trích xuất các đặc trưng khác từ dữ liệu đầu vào của người dùng không?

## [Bài kiểm tra sau bài giảng](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Ôn tập & Tự học

Có nhiều cách để ước tính cảm xúc từ văn bản. Hãy nghĩ đến những ứng dụng kinh doanh có thể sử dụng kỹ thuật này và cách chúng có thể gặp trục trặc. Hãy xem lại *Kiêu hãnh và Định kiến* các ví dụ ở trên: điểm số dựa trên từ ngữ bỏ sót ngữ cảnh hoặc sắc thái nào?

## Bài tập 

[Quyền tự do sáng tạo thi ca](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->