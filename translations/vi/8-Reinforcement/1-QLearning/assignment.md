# Một thế giới thực tế hơn

Trong tình huống của chúng ta, Peter có thể di chuyển gần như không biết mệt hay đói. Trong một thế giới thực tế hơn, chúng ta phải thỉnh thoảng ngồi xuống nghỉ ngơi, đồng thời cũng phải ăn uống. Hãy làm cho thế giới thực tế hơn bằng cách triển khai các quy tắc sau:

1. Khi di chuyển từ nơi này sang nơi khác, Peter mất **năng lượng** và tích lũy thêm một chút **mệt mỏi**.
2. Peter có thể nạp thêm năng lượng bằng cách ăn táo.
3. Peter có thể giảm mệt mỏi bằng cách nghỉ ngơi dưới gốc cây hoặc trên cỏ (tức là đi vào một ô trên bàn cờ có cây hoặc cỏ — ô màu xanh)
4. Peter cần tìm và giết con sói
5. Để giết con sói, Peter cần có mức năng lượng và thể lực nhất định; nếu không, cậu ấy sẽ thua trận.
## Hướng dẫn

Hãy sử dụng [notebook.ipynb](notebook.ipynb) làm điểm khởi đầu cho lời giải của bạn.

Hãy sửa đổi hàm phần thưởng ở trên theo các quy tắc của trò chơi, chạy thuật toán học tăng cường để tìm hiểu chiến lược tốt nhất nhằm chiến thắng trò chơi, rồi so sánh kết quả của bước đi ngẫu nhiên với thuật toán của bạn về số ván thắng và thua.

> **Lưu ý**: Trong thế giới mới, trạng thái phức tạp hơn và ngoài vị trí của nhân vật còn bao gồm cả mức độ mệt mỏi và năng lượng. Bạn có thể biểu diễn trạng thái dưới dạng một bộ giá trị (Board,energy,fatigue), hoặc định nghĩa một lớp cho trạng thái (bạn cũng có thể muốn kế thừa lớp đó từ `Board`), hoặc thậm chí sửa đổi lớp gốc `Board` trong [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Trong lời giải của mình, vui lòng giữ lại mã phụ trách chiến lược bước đi ngẫu nhiên và so sánh kết quả thuật toán của bạn với bước đi ngẫu nhiên ở cuối.

> **Lưu ý**: Bạn có thể cần điều chỉnh các siêu tham số để chương trình hoạt động, đặc biệt là số epoch. Vì việc chiến thắng trò chơi ((chiến đấu với con sói)) là một sự kiện hiếm gặp, bạn có thể cần thời gian huấn luyện lâu hơn nhiều.
## Tiêu chí đánh giá

| Tiêu chí | Xuất sắc                                                                                                                                                                                             | Đạt yêu cầu                                                                                                                                                                                | Cần cải thiện                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Có một notebook trình bày định nghĩa các quy tắc mới của thế giới, thuật toán Q-Learning và một số giải thích bằng văn bản. Q-Learning cải thiện đáng kể kết quả so với bước đi ngẫu nhiên. | Có notebook, thuật toán Q-Learning được triển khai và cải thiện kết quả so với bước đi ngẫu nhiên, nhưng mức cải thiện không đáng kể; hoặc notebook được ghi chú sơ sài và mã được tổ chức chưa tốt | Có nỗ lực xác định lại các quy tắc của thế giới, nhưng thuật toán Q-Learning không hoạt động hoặc hàm phần thưởng chưa được định nghĩa đầy đủ |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->