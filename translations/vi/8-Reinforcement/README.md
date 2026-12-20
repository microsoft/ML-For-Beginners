# Giới thiệu về học tăng cường

Học tăng cường, RL, được xem là một trong những mô hình cơ bản của học máy, bên cạnh học có giám sát và học không giám sát. RL xoay quanh các quyết định: đưa ra quyết định đúng hoặc ít nhất là học hỏi từ chúng.

Hãy tưởng tượng bạn có một môi trường mô phỏng, chẳng hạn như thị trường chứng khoán. Điều gì sẽ xảy ra nếu bạn áp dụng một quy định nhất định? Quy định đó có tác động tích cực hay tiêu cực? Nếu có điều gì tiêu cực xảy ra, bạn cần tiếp nhận sự _củng cố tiêu cực_, học hỏi từ đó và đổi hướng. Nếu kết quả tích cực, bạn cần phát huy điều đó _củng cố tích cực_.

![Peter và chó sói](../../../translated_images/vi/peter.779730f9ba3a8a8d.webp)

> Peter và những người bạn cần trốn thoát khỏi con sói đói! Hình ảnh của [Jen Looper](https://twitter.com/jenlooper)

## Chủ đề khu vực: Peter và chó sói (Nga)

[Peter và chó sói](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) là một câu chuyện cổ tích bằng âm nhạc do nhà soạn nhạc người Nga [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev)sáng tác. Đây là câu chuyện về cậu bé tiên phong Peter, người dũng cảm rời khỏi nhà để đến khoảng đất trống trong rừng đuổi theo con sói. Trong phần này, chúng ta sẽ huấn luyện các thuật toán học máy giúp Peter:

- **Khám phá** khu vực xung quanh và xây dựng bản đồ điều hướng tối ưu
- **Học** cách sử dụng ván trượt và giữ thăng bằng trên đó để di chuyển nhanh hơn.

[![Peter và chó sói](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Nhấp vào hình ảnh phía trên để nghe tác phẩm Peter và chó sói của Prokofiev

## Học tăng cường

Trong các phần trước, bạn đã thấy hai ví dụ về bài toán học máy:

- **Có giám sát**, trong đó chúng ta có các tập dữ liệu gợi ý lời giải mẫu cho bài toán cần giải quyết. [Phân loại](../4-Classification/README.md) và [hồi quy](../2-Regression/README.md) là các tác vụ học có giám sát.
- **Không giám sát**, trong đó chúng ta không có dữ liệu huấn luyện được gắn nhãn. Ví dụ chính về học không giám sát là [Phân cụm](../5-Clustering/README.md).

Trong phần này, chúng ta sẽ giới thiệu một loại bài toán học mới không cần dữ liệu huấn luyện được gắn nhãn. Có một số loại bài toán như vậy:

- **[Học bán giám sát](https://wikipedia.org/wiki/Semi-supervised_learning)**, trong đó chúng ta có nhiều dữ liệu chưa được gắn nhãn có thể dùng để tiền huấn luyện mô hình.
- **[Học tăng cường](https://wikipedia.org/wiki/Reinforcement_learning)**, trong đó một tác tử học cách hành xử bằng cách tiến hành thử nghiệm trong một môi trường mô phỏng nào đó.

### Ví dụ - trò chơi điện tử

Giả sử bạn muốn dạy máy tính chơi một trò chơi, chẳng hạn như cờ vua hoặc [Super Mario](https://wikipedia.org/wiki/Super_Mario). Để máy tính chơi được trò chơi, chúng ta cần máy tính dự đoán nước đi cần thực hiện trong từng trạng thái của trò chơi. Dù thoạt nhìn đây có vẻ là bài toán phân loại, nhưng thực ra không phải, vì chúng ta không có tập dữ liệu gồm các trạng thái và hành động tương ứng. Dù có thể có một số dữ liệu như các ván cờ hiện có hoặc bản ghi hình người chơi Super Mario, những dữ liệu đó có lẽ không bao quát đủ số lượng lớn các trạng thái có thể xảy ra.

Thay vì tìm dữ liệu trò chơi có sẵn, **Học tăng cường** (RL) dựa trên ý tưởng *để máy tính chơi* nhiều lần và quan sát kết quả. Vì vậy, để áp dụng Học tăng cường, chúng ta cần hai thứ:

- **Một môi trường** và **một trình mô phỏng** cho phép chúng ta chơi trò chơi nhiều lần. Trình mô phỏng này sẽ xác định toàn bộ luật chơi cũng như các trạng thái và hành động có thể có.

- **Một hàm phần thưởng**, cho biết chúng ta đã làm tốt đến đâu trong mỗi lượt đi hoặc mỗi ván chơi.

Điểm khác biệt chính giữa các loại học máy khác và RL là trong RL, thông thường chúng ta không biết mình thắng hay thua cho đến khi kết thúc trò chơi. Vì vậy, chúng ta không thể nói một nước đi riêng lẻ là tốt hay không; chúng ta chỉ nhận được phần thưởng khi trò chơi kết thúc. Mục tiêu của chúng ta là thiết kế các thuật toán cho phép huấn luyện mô hình trong những điều kiện không chắc chắn. Chúng ta sẽ tìm hiểu về một thuật toán RL có tên là **Q-learning**.

## Bài học

1. [Giới thiệu về học tăng cường và Q-Learning](1-QLearning/README.md)
2. [Sử dụng môi trường mô phỏng Gymnasium](2-Gym/README.md)

## Ghi công

“Giới thiệu về Học tăng cường” được viết với ♥️ bởi [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->