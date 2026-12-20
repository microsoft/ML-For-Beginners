# Các tác vụ và kỹ thuật xử lý ngôn ngữ tự nhiên phổ biến

Đối với hầu hết *các tác vụ xử lý ngôn ngữ tự nhiên* tác vụ, văn bản cần xử lý phải được chia nhỏ, xem xét, và kết quả được lưu trữ hoặc đối chiếu với các quy tắc và bộ dữ liệu. Những tác vụ này cho phép lập trình viên suy ra _ý nghĩa_ hoặc _ý định_ hoặc chỉ _tần suất_ của các thuật ngữ và từ trong văn bản.

## [Câu đố trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Hãy cùng khám phá các kỹ thuật phổ biến được dùng để xử lý văn bản. Kết hợp với học máy, những kỹ thuật này giúp bạn phân tích hiệu quả lượng lớn văn bản. Tuy nhiên, trước khi áp dụng ML vào các tác vụ này, hãy cùng tìm hiểu những vấn đề mà chuyên gia NLP gặp phải.

## Các tác vụ phổ biến trong NLP

Có nhiều cách khác nhau để phân tích văn bản bạn đang xử lý. Bạn có thể thực hiện nhiều tác vụ, qua đó hiểu được văn bản và rút ra kết luận. Thông thường, bạn thực hiện các tác vụ này theo trình tự.

### Tách từ

Có lẽ việc đầu tiên mà hầu hết thuật toán NLP cần làm là chia văn bản thành các token, hay từ. Nghe có vẻ đơn giản, nhưng việc xử lý dấu câu và các dấu phân cách từ, câu khác nhau giữa các ngôn ngữ có thể khiến công việc này trở nên phức tạp. Bạn có thể cần dùng nhiều phương pháp khác nhau để xác định ranh giới.

![tách từ](../../../../translated_images/vi/tokenization.1641a160c66cd2d9.webp)
> Tách câu từ tác phẩm **Kiêu hãnh và định kiến**. Đồ họa thông tin của [Jen Looper](https://twitter.com/jenlooper)

### Vector nhúng

[Vector nhúng từ](https://wikipedia.org/wiki/Word_embedding) là một cách chuyển đổi dữ liệu văn bản thành dạng số. Các từ được biểu diễn sao cho những từ có ý nghĩa tương tự hoặc thường được dùng cùng nhau sẽ tập trung thành cụm.

![vector nhúng từ](../../../../translated_images/vi/embedding.2cf8953c4b3101d1.webp)
> “Tôi rất kính trọng thần kinh của cô, chúng là những người bạn cũ của tôi.” - Vector nhúng cho một câu trong tác phẩm **Kiêu hãnh và định kiến**. Đồ họa thông tin của [Jen Looper](https://twitter.com/jenlooper)

✅ Hãy thử [công cụ thú vị này](https://projector.tensorflow.org/) để thử nghiệm với vector nhúng từ. Nhấp vào một từ sẽ hiển thị các cụm từ tương tự: “toy” được xếp cùng cụm với “disney”, “lego”, “playstation” và “console”.

### Phân tích cú pháp và gán nhãn từ loại

Mỗi từ đã được tách token có thể được gán nhãn từ loại — danh từ, động từ hoặc tính từ. Câu `the quick red fox jumped over the lazy brown dog` có thể được gán nhãn POS như sau: fox = danh từ, jumped = động từ.

![phân tích cú pháp](../../../../translated_images/vi/parse.d0c5bbe1106eae8f.webp)

> Phân tích cú pháp một câu từ tác phẩm **Kiêu hãnh và định kiến**. Đồ họa thông tin của [Jen Looper](https://twitter.com/jenlooper)

Phân tích cú pháp là xác định những từ nào có quan hệ với nhau trong câu — ví dụ `the quick red fox jumped` là một chuỗi tính từ-danh từ-động từ, khác với chuỗi `lazy brown dog` .  

### Tần suất từ và cụm từ

Một quy trình hữu ích khi phân tích lượng lớn văn bản là tạo từ điển gồm mọi từ hoặc cụm từ cần quan tâm cùng số lần chúng xuất hiện. Cụm từ `the quick red fox jumped over the lazy brown dog` có tần suất từ là 2 đối với từ “the”.

Hãy xem một ví dụ về văn bản, trong đó chúng ta đếm tần suất các từ. Bài thơ The Winners của Rudyard Kipling có đoạn thơ sau:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Vì tần suất cụm từ có thể không phân biệt chữ hoa chữ thường hoặc có phân biệt tùy theo yêu cầu, cụm từ `a friend` có tần suất là 2 và `the` có tần suất là 6, còn `travels` là 2.

### N-gram

Văn bản có thể được chia thành các chuỗi từ có độ dài cố định: một từ (unigram), hai từ (bigram), ba từ (trigram) hoặc bất kỳ số lượng từ nào (n-gram).

Ví dụ `the quick red fox jumped over the lazy brown dog` với điểm n-gram là 2 sẽ tạo ra các n-gram sau:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Có thể dễ hình dung hơn nếu xem đây là một ô trượt dọc theo câu. Dưới đây là ví dụ với n-gram gồm 3 từ; n-gram được in đậm trong mỗi câu:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![cửa sổ trượt n-gram](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Giá trị n-gram là 3: Đồ họa thông tin của [Jen Looper](https://twitter.com/jenlooper)

### Trích xuất cụm danh từ

Trong hầu hết các câu, có một danh từ đóng vai trò chủ ngữ hoặc tân ngữ. Trong tiếng Anh, thường có thể nhận biết danh từ nhờ các từ “a”, “an” hoặc “the” đứng trước. Xác định chủ ngữ hoặc tân ngữ của câu bằng cách “trích xuất cụm danh từ” là một tác vụ NLP phổ biến khi tìm cách hiểu ý nghĩa của câu.

✅ Trong câu “I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.”, bạn có thể xác định các cụm danh từ không?

Trong câu `the quick red fox jumped over the lazy brown dog` có 2 cụm danh từ: **quick red fox** và **lazy brown dog**.

### Phân tích cảm xúc

Có thể phân tích một câu hoặc văn bản để xác định cảm xúc, tức là mức độ *tích cực* hay *tiêu cực* của nội dung. Cảm xúc được đo bằng *cực tính* và *tính khách quan/tính chủ quan*. Cực tính được đo trên thang từ -1.0 đến 1.0 (từ tiêu cực đến tích cực) và từ 0.0 đến 1.0 (từ khách quan nhất đến chủ quan nhất).

✅ Sau này bạn sẽ học rằng có nhiều cách dùng học máy để xác định cảm xúc. Một cách là dùng danh sách từ và cụm từ được chuyên gia đánh dấu là tích cực hoặc tiêu cực, rồi áp dụng mô hình đó vào văn bản để tính điểm cực tính. Bạn có thể thấy cách này hiệu quả trong một số trường hợp nhưng kém hiệu quả hơn ở những trường hợp khác không?

Các công cụ NLP học các mẫu từ văn bản dùng để xây dựng chúng, vì vậy chúng có thể hoạt động khác nhau giữa các ngôn ngữ, phương ngữ và bối cảnh văn hóa. Điểm cảm xúc có thể bỏ sót lời mỉa mai, thành ngữ, phủ định hoặc ngữ cảnh hội thoại. Hãy xem điểm số như một gợi ý để tìm hiểu thêm, chứ không phải một đánh giá về một người.

### Biến tố

Biến tố cho phép bạn lấy một từ và tạo dạng số ít hoặc số nhiều của từ đó.

### Lemmatization

Một *lemma* là dạng gốc hoặc mục từ đại diện cho một nhóm từ, chẳng hạn *flew*, *flies*, *flying* có lemma là động từ *fly*.

Ngoài ra còn có các cơ sở dữ liệu hữu ích dành cho nhà nghiên cứu NLP, đáng chú ý là:

### WordNet

[WordNet](https://wordnet.princeton.edu/) là cơ sở dữ liệu về từ, từ đồng nghĩa, từ trái nghĩa và nhiều thông tin khác cho mỗi từ trong nhiều ngôn ngữ. Cơ sở dữ liệu này vô cùng hữu ích khi xây dựng công cụ dịch, kiểm tra chính tả hoặc bất kỳ loại công cụ ngôn ngữ nào.

## Thư viện NLP

May mắn là bạn không cần tự xây dựng tất cả những kỹ thuật này, vì có những thư viện Python tuyệt vời giúp các nhà phát triển không chuyên về xử lý ngôn ngữ tự nhiên hoặc học máy tiếp cận chúng dễ dàng hơn nhiều. Các bài học tiếp theo sẽ có thêm ví dụ, nhưng ở đây bạn sẽ học một số ví dụ hữu ích để chuẩn bị cho tác vụ tiếp theo.

### Bài tập - sử dụng `TextBlob` thư viện

Hãy dùng thư viện TextBlob vì thư viện này có các API hữu ích để thực hiện những tác vụ dạng này. TextBlob “đứng trên vai những người khổng lồ là [NLTK](https://nltk.org) và [pattern](https://github.com/clips/pattern), đồng thời tương thích tốt với cả hai.” API của thư viện tích hợp một lượng đáng kể ML.

> Lưu ý: Có một [hướng dẫn bắt đầu nhanh](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) hữu ích dành cho TextBlob, được khuyến nghị cho các nhà phát triển Python giàu kinh nghiệm 

Khi tìm cách xác định *cụm danh từ*, TextBlob cung cấp một số tùy chọn bộ trích xuất để tìm cụm danh từ. 

1. Hãy xem `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > Chuyện gì đang xảy ra ở đây? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) là “Bộ trích xuất cụm danh từ sử dụng phân tích cụm từ được huấn luyện bằng ngữ liệu huấn luyện ConLL-2000.” ConLL-2000 là Hội nghị về Học ngôn ngữ tự nhiên bằng tính toán năm 2000. Mỗi năm, hội nghị tổ chức một hội thảo nhằm giải quyết một vấn đề khó trong NLP; năm 2000, vấn đề đó là phân nhóm danh từ. Một mô hình được huấn luyện trên Wall Street Journal, sử dụng “các mục 15–18 làm dữ liệu huấn luyện (211727 token) và mục 20 làm dữ liệu kiểm tra (47377 token)”. Bạn có thể đọc [bài báo về tác vụ chung](https://aclanthology.org/W00-0726/) và [kết quả](https://ifarm.nl/erikt/research/np-chunking.html).

### Thử thách - cải thiện bot của bạn bằng NLP

Trong bài học trước, bạn đã xây dựng một bot hỏi đáp rất đơn giản. Bây giờ, hãy khiến Marvin biết cảm thông hơn một chút bằng cách phân tích cảm xúc trong nội dung bạn nhập và in ra phản hồi phù hợp với cảm xúc đó. Bạn cũng cần xác định một `noun_phrase` và hỏi thêm về chủ đề đó.

Các bước để xây dựng một bot hội thoại tốt hơn:

1. In hướng dẫn cho người dùng về cách tương tác với bot
2. Bắt đầu vòng lặp 
   1. Nhận nội dung người dùng nhập
   2. Nếu người dùng yêu cầu thoát, hãy thoát
   3. Xử lý nội dung người dùng nhập và xác định phản hồi phù hợp với cảm xúc
   4. Nếu phát hiện cụm danh từ trong nội dung thể hiện cảm xúc, hãy chuyển cụm đó sang dạng số nhiều và hỏi thêm về chủ đề đó
   5. In phản hồi
3. quay lại bước 2

Dưới đây là đoạn mã xác định cảm xúc bằng TextBlob. Lưu ý rằng chỉ có bốn *mức độ* phản hồi cảm xúc (bạn có thể thêm nhiều mức hơn nếu muốn):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Dưới đây là một số kết quả mẫu để tham khảo (nội dung người dùng nhập nằm trên các dòng bắt đầu bằng >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

Một lời giải khả thi cho tác vụ này là [tại đây](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Kiểm tra kiến thức

1. Bạn có nghĩ những phản hồi tỏ ra cảm thông sẽ “đánh lừa” ai đó, khiến họ tưởng rằng bot thực sự hiểu họ không?
2. Việc xác định cụm danh từ có khiến bot “đáng tin” hơn không?
3. Vì sao trích xuất “cụm danh từ” từ một câu lại là việc hữu ích?

---

Hãy triển khai bot trong phần kiểm tra kiến thức trước đó và thử nghiệm với một người bạn. Bot có thể đánh lừa họ không? Bạn có thể khiến bot “đáng tin” hơn không?

## 🚀 Thử thách

Chọn một tác vụ trong phần kiểm tra kiến thức trước đó và thử triển khai. Thử nghiệm bot với một người bạn. Bot có thể đánh lừa họ không? Bạn có thể khiến bot “đáng tin” hơn không?

## [Câu đố sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Ôn tập và tự học

Trong một vài bài học tiếp theo, bạn sẽ tìm hiểu thêm về phân tích cảm xúc. Hãy nghiên cứu kỹ thuật thú vị này qua các bài viết như những bài dưới đây trên [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Bài tập 

[Tạo một bot biết đáp lời](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->