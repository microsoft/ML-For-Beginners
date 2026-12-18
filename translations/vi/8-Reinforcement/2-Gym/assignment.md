# Huấn luyện Mountain Car

[Gymnasium](https://gymnasium.farama.org/) được thiết kế sao cho tất cả các môi trường đều cung cấp cùng một API, tức là cùng các phương thức `reset`, `step` và `render`, cũng như cùng các khái niệm trừu tượng về **không gian hành động** và **không gian quan sát**. Cụ thể, `reset()` trả về `(observation, info)`, `step(action)` trả về `(observation, reward, terminated, truncated, info)`, và việc kết xuất được cấu hình thông qua `render_mode` khi gọi `gym.make(...)`. Vì vậy, ta có thể áp dụng cùng một thuật toán học tăng cường cho các môi trường khác nhau với rất ít thay đổi mã.

## Môi trường Mountain Car

[Môi trường Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) có một chiếc xe mắc kẹt trong thung lũng:

<img src="../../../../translated_images/vi/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Mục tiêu là thoát khỏi thung lũng và chạm đến lá cờ bằng cách thực hiện một trong các hành động sau ở mỗi bước:

| Giá trị | Ý nghĩa |
|---|---|
| 0 | Tăng tốc sang trái |
| 1 | Không tăng tốc |
| 2 | Tăng tốc sang phải |

Tuy nhiên, điểm khó chính của bài toán này là động cơ xe không đủ mạnh để leo lên núi chỉ trong một lần chạy. Vì vậy, cách duy nhất để thành công là lái xe qua lại để tích lũy động lượng.

Không gian quan sát chỉ gồm hai giá trị:

| Số thứ tự | Quan sát  | Tối thiểu | Tối đa |
|-----|--------------|-----|-----|
|  0  | Vị trí xe | -1.2| 0.6 |
|  1  | Vận tốc xe | -0.07 | 0.07 |

Hệ thống phần thưởng của Mountain Car khá phức tạp:

 * Tác tử nhận được phần thưởng là `-1` ở mỗi bước thời gian cho đến khi tập kết thúc, khuyến khích tác tử đến được lá cờ trong ít bước nhất có thể (ngưỡng phần thưởng được đăng ký là `-110`).

Tập kết thúc khi xe đến được lá cờ tại vị trí `>= 0.5` (`terminated=True`), hoặc khi chạm đến giới hạn thời gian 200 bước (`truncated=True`).
## Hướng dẫn

Điều chỉnh thuật toán học tăng cường của chúng ta để giải bài toán Mountain Car. Bắt đầu với mã hiện có trong [notebook.ipynb](notebook.ipynb) , thay môi trường mới, sửa đổi các hàm rời rạc hóa trạng thái và thử huấn luyện thuật toán hiện có với ít thay đổi mã nhất có thể. Tối ưu hóa kết quả bằng cách điều chỉnh siêu tham số.

> **Lưu ý**: Có thể cần điều chỉnh siêu tham số để thuật toán hội tụ. 
## Tiêu chí đánh giá

| Tiêu chí | Xuất sắc | Đạt yêu cầu | Cần cải thiện |
| -------- | --------- | -------- | ----------------- |
|          | Thuật toán Q-Learning được điều chỉnh thành công từ ví dụ CartPole với rất ít thay đổi mã và có thể giải quyết bài toán chạm đến lá cờ trong vòng chưa đến 200 bước. | Một thuật toán Q-Learning mới được lấy từ Internet nhưng có tài liệu hướng dẫn đầy đủ; hoặc thuật toán hiện có được điều chỉnh nhưng không đạt kết quả mong muốn | Sinh viên không thể điều chỉnh thành công bất kỳ thuật toán nào, nhưng đã có những bước tiến đáng kể hướng tới lời giải (đã triển khai rời rạc hóa trạng thái, cấu trúc dữ liệu Q-Table, v.v.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->