# Trượt băng CartPole

Vấn đề chúng ta đã giải quyết trong bài học trước có thể trông như một bài toán đồ chơi, không thực sự áp dụng được vào các tình huống thực tế. Nhưng không phải vậy, vì nhiều vấn đề trong thế giới thực cũng có chung đặc điểm này — bao gồm chơi cờ vua hoặc cờ vây. Chúng tương tự nhau vì chúng ta cũng có một bàn cờ với các quy tắc nhất định và một **trạng thái rời rạc**.

## [Câu hỏi trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Giới thiệu

Trong bài học này, chúng ta sẽ áp dụng các nguyên tắc Q-Learning tương tự cho một vấn đề có **trạng thái liên tục**, tức là trạng thái được biểu diễn bằng một hoặc nhiều số thực. Chúng ta sẽ giải quyết vấn đề sau:

> **Vấn đề**: Nếu Peter muốn thoát khỏi con sói, cậu ấy cần có thể di chuyển nhanh hơn. Chúng ta sẽ xem Peter có thể học trượt băng như thế nào, cụ thể là giữ thăng bằng, bằng cách sử dụng Q-Learning.

![Cuộc đào thoát ngoạn mục!](../../../../translated_images/vi/escape.18862db9930337e3.webp)

> Peter và bạn bè nghĩ ra cách sáng tạo để thoát khỏi con sói! Ảnh của [Jen Looper](https://twitter.com/jenlooper)

Chúng ta sẽ sử dụng một phiên bản đơn giản hóa của bài toán giữ thăng bằng, được gọi là bài toán **CartPole** . Trong thế giới cartpole, chúng ta có một thanh trượt nằm ngang có thể di chuyển sang trái hoặc phải, và mục tiêu là giữ thăng bằng một cây sào thẳng đứng trên thanh trượt.

<img alt="a cartpole" src="../../../../translated_images/vi/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Điều kiện tiên quyết

Trong bài học này, chúng ta sẽ sử dụng **Gymnasium** (bản kế thừa được duy trì và phát triển của OpenAI Gym đời trước) để mô phỏng các **môi trường**. Bạn có thể chạy mã của bài học này trên máy cục bộ (ví dụ như từ Visual Studio Code hoặc Jupyter Notebook), trong trường hợp đó, việc tạo môi trường bằng `render_mode="human"` sẽ mở mô phỏng trong một cửa sổ mới. Khi chạy trong môi trường không giao diện hoặc trên đám mây không có màn hình, hãy bỏ qua `render_mode` trong quá trình huấn luyện hoặc sử dụng `render_mode="rgb_array"` để lưu các khung hình dưới dạng ảnh.

## Gymnasium

Trong bài học trước, các quy tắc của trò chơi và trạng thái được xác định bởi `Board` lớp mà chúng ta tự định nghĩa. Ở đây, chúng ta sẽ sử dụng một **môi trường mô phỏng**, để mô phỏng các quy luật vật lý đằng sau cây sào giữ thăng bằng. Một trong những thư viện mô phỏng phổ biến nhất để huấn luyện các thuật toán học tăng cường là [Gymnasium](https://gymnasium.farama.org/), được duy trì bởi [Farama Foundation](https://farama.org/). Với Gymnasium, chúng ta có thể tạo nhiều **môi trường**, từ các bài toán điều khiển cổ điển như CartPole đến trò chơi Atari.

> **Lưu ý**: Bạn có thể khám phá các môi trường điều khiển cổ điển khác trong [tài liệu Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Trước tiên, hãy cài đặt Gymnasium (bao gồm `classic-control` gói bổ sung để kết xuất CartPole) và nhập các thư viện cần thiết (khối mã 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Bài tập - khởi tạo môi trường cartpole

Để làm việc với bài toán giữ thăng bằng cartpole, chúng ta cần khởi tạo môi trường tương ứng. Mỗi môi trường được liên kết với:

- **Không gian quan sát** xác định cấu trúc thông tin mà chúng ta nhận được từ môi trường. Với bài toán cartpole, chúng ta nhận được vị trí của cây sào, vận tốc và một số giá trị khác.

- **Không gian hành động** xác định các hành động khả dĩ. Trong trường hợp của chúng ta, không gian hành động là rời rạc và gồm hai hành động: **trái** và **phải**. (khối mã 2)

1. Để khởi tạo môi trường với cửa sổ hiển thị cục bộ, hãy truyền `render_mode="human"` vào `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Để xem môi trường hoạt động ra sao, hãy chạy mô phỏng ngắn trong 100 bước. Ở mỗi bước, chúng ta cung cấp một trong các hành động cần thực hiện — trong mô phỏng này, chúng ta chỉ chọn ngẫu nhiên một hành động từ `action_space`. 

1. Chạy đoạn mã bên dưới và xem kết quả. Vì môi trường được tạo bằng `render_mode="human"`, Gymnasium tự động kết xuất mỗi bước — không cần gọi `env.render()` theo cách thủ công. Hãy đặt lại môi trường mỗi khi một lượt chơi kết thúc (`terminated or truncated`).

    ✅ Lưu ý rằng tốt nhất nên chạy đoạn mã này trên bản cài đặt Python cục bộ! (khối mã 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Bạn sẽ thấy hình ảnh tương tự như sau:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Trong quá trình mô phỏng, chúng ta cần lấy các quan sát để quyết định cách hành động. Trong Gymnasium, `reset()` trả về `(observation, info)`, còn `step()` trả về năm giá trị: các quan sát hiện tại, phần thưởng, một `terminated` cờ (cây sào bị đổ hoặc xe trượt ra khỏi giới hạn), một `truncated` cờ (lượt chơi đã đạt đến giới hạn số bước tối đa)và một `info` từ điển. Một lượt chơi kết thúc khi một trong hai điều kiện `terminated` hoặc `truncated` đúng `True`: (khối mã 4)

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        print(f"{obs} -> {rew}")

    env.close()
    ```

    Bạn sẽ thấy kết quả tương tự như sau trong đầu ra của notebook:

    ```text
    [ 0.03403272 -0.24301182  0.02669811  0.2895829 ] -> 1.0
    [ 0.02917248 -0.04828055  0.03248977  0.00543839] -> 1.0
    [ 0.02820687  0.14636075  0.03259854 -0.27681916] -> 1.0
    [ 0.03113408  0.34100283  0.02706215 -0.55904489] -> 1.0
    [ 0.03795414  0.53573468  0.01588125 -0.84308041] -> 1.0
    ...
    [ 0.17299878  0.15868546 -0.20754175 -0.55975453] -> 1.0
    [ 0.17617249  0.35602306 -0.21873684 -0.90998894] -> 1.0
    ```

    Vector quan sát được trả về ở mỗi bước mô phỏng chứa các giá trị sau:
    - Vị trí xe trượt
    - Vận tốc xe trượt
    - Góc của cây sào
    - Tốc độ quay của cây sào

1. Lấy giá trị nhỏ nhất và lớn nhất của các số đó: (khối mã 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Bạn cũng có thể nhận thấy giá trị phần thưởng ở mỗi bước mô phỏng luôn bằng 1. Đó là vì mục tiêu của chúng ta là tồn tại lâu nhất có thể, tức là giữ cây sào ở vị trí tương đối thẳng đứng trong thời gian dài nhất.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Rời rạc hóa trạng thái

Trong Q-Learning, chúng ta cần xây dựng Q-Table xác định việc cần làm tại mỗi trạng thái. Để làm được điều đó, trạng thái cần phải **rời rạc**, cụ thể hơn, nó phải chứa một số hữu hạn các giá trị rời rạc. Vì vậy, chúng ta cần tìm cách **rời rạc hóa** các quan sát của mình, ánh xạ chúng thành một tập hữu hạn các trạng thái.

Có một vài cách để thực hiện việc này:

- **Chia thành các khoảng**. Nếu biết khoảng giá trị của một giá trị nào đó, chúng ta có thể chia khoảng này thành một số **khoảng**, rồi thay giá trị bằng số thứ tự của khoảng mà nó thuộc về. Có thể thực hiện việc này bằng phương thức numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . Trong trường hợp này, chúng ta sẽ biết chính xác kích thước trạng thái, vì nó phụ thuộc vào số khoảng được chọn để số hóa.
  
✅ Chúng ta có thể dùng phép nội suy tuyến tính để đưa các giá trị vào một khoảng hữu hạn (chẳng hạn từ -20 đến 20), sau đó làm tròn các số thành số nguyên. Cách này giúp chúng ta kiểm soát kích thước trạng thái kém hơn một chút, đặc biệt nếu không biết chính xác phạm vi các giá trị đầu vào. Ví dụ, trong trường hợp của chúng ta, 2 trong 4 giá trị không có giới hạn trên/hoặc dưới cho các giá trị của chúng, điều này có thể dẫn đến vô số trạng thái.

Trong ví dụ này, chúng ta sẽ chọn cách tiếp cận thứ hai. Như bạn sẽ nhận thấy sau này, dù không xác định được giới hạn trên/hay dưới, những giá trị đó hiếm khi nằm ngoài một số khoảng hữu hạn nhất định, vì vậy các trạng thái có giá trị cực đoan sẽ rất hiếm gặp.

1. Đây là hàm nhận quan sát từ mô hình và tạo ra một bộ gồm 4 giá trị nguyên: (khối mã 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Hãy cùng tìm hiểu thêm một phương pháp rời rạc hóa khác bằng cách sử dụng các khoảng: (khối mã 7)

    ```python
    def create_bins(i, num):
        return np.arange(num + 1) * (i[1] - i[0]) / num + i[0]

    print("Sample bins for interval (-5,5) with 10 bins\n", create_bins((-5, 5), 10))

    ints = [(-5, 5), (-2, 2), (-0.5, 0.5), (-2, 2)]  # intervals of values for each parameter
    nbins = [20, 20, 10, 10]  # number of bins for each parameter
    bins = [create_bins(ints[i], nbins[i]) for i in range(4)]

    def discretize_bins(x):
        return tuple(int(np.digitize(x[i], bins[i])) for i in range(4))
    ```

1. Bây giờ hãy chạy một mô phỏng ngắn và quan sát các giá trị rời rạc của môi trường. Bạn có thể thử cả hai `discretize` và `discretize_bins` để xem có khác biệt gì không.

    ✅ discretize_bins trả về số thứ tự của khoảng, bắt đầu từ 0. Vì vậy, với các giá trị của biến đầu vào gần 0, hàm trả về số ở giữa khoảng (10). Trong discretize, chúng ta không quan tâm đến phạm vi giá trị đầu ra, cho phép chúng là số âm; do đó, các giá trị trạng thái không bị dịch chuyển và 0 tương ứng với 0. (khối mã 8)

    ```python
    env = gym.make("CartPole-v1")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        # print(discretize_bins(obs))
        print(discretize(obs))

    env.close()
    ```

    ✅ Vì chúng ta bỏ qua `render_mode`, mô phỏng này chạy ngầm không giao diện mà không mở cửa sổ, nhanh hơn nhiều. Truyền `render_mode="human"` vào `gym.make` nếu bạn muốn xem quá trình chạy. Chúng ta sẽ dùng chế độ không giao diện này trong vòng lặp huấn luyện Q-Learning.

## Cấu trúc Q-Table

Trong bài học trước, trạng thái là một cặp số đơn giản từ 0 đến 8, vì vậy việc biểu diễn Q-Table bằng tensor numpy có kích thước 8x8x2 rất thuận tiện. Nếu dùng phương pháp rời rạc hóa theo khoảng, kích thước vector trạng thái cũng đã biết, nên chúng ta có thể dùng cách tương tự và biểu diễn trạng thái bằng mảng có kích thước 20x20x10x10x2 (trong đó 2 là số chiều của không gian hành động, còn các chiều đầu tiên tương ứng với số khoảng được chọn cho từng tham số trong không gian quan sát).

Tuy nhiên, đôi khi chúng ta không biết chính xác kích thước của không gian quan sát. Với hàm `discretize` , chúng ta có thể không bao giờ chắc chắn trạng thái nằm trong một giới hạn nhất định, vì một số giá trị ban đầu không bị giới hạn. Vì vậy, chúng ta sẽ dùng cách tiếp cận hơi khác và biểu diễn Q-Table bằng một từ điển. 

1. Dùng cặp *(trạng thái, hành động)* làm khóa của từ điển, còn giá trị tương ứng sẽ là giá trị của mục trong Q-Table. (khối mã 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Ở đây chúng ta cũng định nghĩa một hàm `qvalues()`, hàm này trả về danh sách các giá trị Q-Table cho một trạng thái nhất định, tương ứng với tất cả hành động khả dĩ. Nếu mục đó không có trong Q-Table, chúng ta sẽ trả về 0 làm giá trị mặc định.

## Bắt đầu Q-Learning

Bây giờ chúng ta đã sẵn sàng dạy Peter giữ thăng bằng!

1. Trước tiên, hãy đặt một số siêu tham số: (khối mã 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Ở đây, `alpha` là **tốc độ học** xác định mức độ điều chỉnh các giá trị hiện tại của Q-Table ở mỗi bước. Trong bài học trước, chúng ta bắt đầu với 1, rồi giảm `alpha` xuống các giá trị thấp hơn trong quá trình huấn luyện. Trong ví dụ này, để đơn giản, chúng ta sẽ giữ giá trị này cố định; bạn có thể thử điều chỉnh các giá trị `alpha` sau.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Cải thiện thuật toán

Chúng ta cũng có thể cải thiện thuật toán từ bài học trước theo hai cách:

- **Tính phần thưởng tích lũy trung bình**, qua một số lần mô phỏng. Chúng ta sẽ in tiến trình sau mỗi 5000 lượt và tính phần thưởng tích lũy trung bình trên mỗi cửa sổ gồm 5000 lượt. Trong `CartPole-v1`Gymnasium, mỗi lượt có thể kéo dài tối đa 500 bước và ngưỡng phần thưởng đã đăng ký là **475**.
  
- **Tính kết quả tích lũy trung bình tối đa**, `Qmax`, đồng thời lưu bản sao Q-Table tương ứng với kết quả đó (`Qbest`). Khi chạy huấn luyện, bạn sẽ nhận thấy đôi khi kết quả tích lũy trung bình bắt đầu giảm; chúng ta muốn giữ lại các giá trị Q-Table tương ứng với mô hình tốt nhất đã quan sát được trong quá trình huấn luyện.

1. Thu thập tất cả phần thưởng tích lũy ở mỗi lần mô phỏng vào `rewards` vector để vẽ biểu đồ sau này. (khối mã 11)

    ```python
    def probs(v, eps=1e-4):
        v = v - v.min() + eps
        v = v / v.sum()
        return v

    env = gym.make("CartPole-v1")
    Qmax = 0
    Qbest = {}
    cum_rewards = []
    rewards = []

    for epoch in range(100000):
        obs, info = env.reset()
        terminated = False
        truncated = False
        cum_reward = 0

        # == do the simulation ==
        while not (terminated or truncated):
            s = discretize(obs)
            if random.random() < epsilon:
                # exploitation - choose an action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions, weights=v)[0]
            else:
                # exploration - choose a random action
                a = random.choice(actions)

            obs, rew, terminated, truncated, info = env.step(a)
            cum_reward += rew
            ns = discretize(obs)
            future_q = 0 if terminated else max(qvalues(ns))
            Q[(s, a)] = (1 - alpha) * Q.get((s, a), 0) + alpha * (rew + gamma * future_q)

        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)

        # == Periodically print results and calculate average reward ==
        if (epoch + 1) % 5000 == 0:
            avg_reward = np.mean(cum_rewards)
            print(f"{epoch + 1}: {avg_reward:.2f}, alpha={alpha}, epsilon={epsilon}")
            if avg_reward > Qmax:
                Qmax = avg_reward
                Qbest = Q.copy()
            cum_rewards = []

    env.close()
    ```

Một số điều bạn có thể nhận thấy từ các kết quả này:

- **So sánh giá trị trung bình trong quá trình huấn luyện với ngưỡng**. Trong quá trình huấn luyện, chúng ta vẫn khám phá ngẫu nhiên (`1 - epsilon` phần thời gian) và tính trung bình trên 5000 lượt, vì vậy giá trị trung bình trong quá trình huấn luyện có thể thấp hơn khi đánh giá chính sách đã học theo cách tham lam. Để kiểm tra xem chính sách có đạt được `CartPole-v1`ngưỡng phần thưởng của Gymnasium là **475** (trên tối đa 500 bước), hãy đánh giá `Qbest` trên 100 lượt độc lập mà không khám phá.
  
- **Phần thưởng bắt đầu giảm**. Đôi khi phần thưởng bắt đầu giảm, nghĩa là chúng ta có thể "phá hỏng" các giá trị đã học được trong Q-Table bằng những giá trị khiến tình huống trở nên tệ hơn.

Hiện tượng này thể hiện rõ hơn khi chúng ta vẽ biểu đồ tiến trình huấn luyện.

## Vẽ biểu đồ tiến trình huấn luyện

Trong quá trình huấn luyện, chúng ta đã thu thập giá trị phần thưởng tích lũy ở mỗi vòng lặp vào `rewards` vector. Đây là biểu đồ khi vẽ giá trị đó theo số vòng lặp:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![tiến trình thô](../../../../translated_images/vi/train_progress_raw.2adfdf2daea09c59.webp)

Từ biểu đồ này, không thể rút ra điều gì, vì do bản chất của quá trình huấn luyện ngẫu nhiên, độ dài các phiên huấn luyện thay đổi rất nhiều. Để biểu đồ này dễ hiểu hơn, chúng ta có thể tính **trung bình trượt** trên một loạt thí nghiệm, chẳng hạn 100 thí nghiệm. Có thể dễ dàng thực hiện việc này bằng cách sử dụng `np.convolve`: (khối mã 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![tiến trình huấn luyện](../../../../translated_images/vi/train_progress_runav.c71694a8fa9ab359.webp)

## Điều chỉnh siêu tham số

Để quá trình học ổn định hơn, chúng ta nên điều chỉnh một số siêu tham số trong quá trình huấn luyện. Cụ thể:

- **Đối với tốc độ học**, `alpha`, ta có thể bắt đầu với các giá trị gần 1, sau đó tiếp tục giảm tham số này. Theo thời gian, chúng ta sẽ có được các giá trị xác suất tốt trong Q-Table, vì vậy ta nên điều chỉnh chúng từng chút một, thay vì ghi đè hoàn toàn bằng các giá trị mới.

- **Tăng epsilon**. Chúng ta có thể muốn tăng `epsilon` từ từ để khám phá ít hơn và khai thác nhiều hơn. Có lẽ nên bắt đầu với giá trị `epsilon`thấp hơn, rồi tăng dần lên gần 1.

> **Nhiệm vụ 1**: Hãy thử các giá trị siêu tham số và xem liệu bạn có thể đạt được phần thưởng tích lũy cao hơn không. Bạn có thể tiến gần đến mức nào so với `CartPole-v1` ngưỡng phần thưởng 475 (tối đa 500)?

> **Nhiệm vụ 2**: Đánh giá chính sách đã huấn luyện của bạn (`Qbest`) trên 100 tập độc lập (khi tắt chế độ khám phá) và kiểm tra xem phần thưởng trung bình có đạt `CartPole-v1` ngưỡng 475 không!

## Quan sát kết quả thực tế

Sẽ rất thú vị nếu trực tiếp quan sát cách mô hình đã huấn luyện hoạt động. Hãy chạy mô phỏng và làm theo cùng một chiến lược lựa chọn hành động như khi huấn luyện, lấy mẫu theo phân phối xác suất trong Q-Table: (khối mã 13)

```python
env = gym.make("CartPole-v1", render_mode="human")
obs, info = env.reset()
terminated = False
truncated = False

while not (terminated or truncated):
    s = discretize(obs)
    v = probs(np.array(qvalues(s)))
    a = random.choices(actions, weights=v)[0]
    obs, _, terminated, truncated, info = env.step(a)

env.close()
```

Bạn sẽ thấy kết quả tương tự như sau:

![một xe con lắc đang giữ thăng bằng](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Thử thách

> **Nhiệm vụ 3**: Ở đây, chúng ta đã sử dụng bản sao cuối cùng của Q-Table, nhưng đây có thể không phải là bản tốt nhất. Hãy nhớ rằng chúng ta đã lưu Q-Table hoạt động tốt nhất vào `Qbest` biến! Hãy thử ví dụ tương tự với Q-Table hoạt động tốt nhất bằng cách sao chép `Qbest` sang `Q` và xem bạn có nhận thấy sự khác biệt không.

> **Nhiệm vụ 4**: Ở đây, chúng ta không chọn hành động tốt nhất ở mỗi bước, mà lấy mẫu theo phân phối xác suất tương ứng. Liệu việc luôn chọn hành động tốt nhất, tức hành động có giá trị Q-Table cao nhất, có hợp lý hơn không? Có thể thực hiện việc này bằng cách sử dụng `np.argmax` hàm để tìm số hành động tương ứng với giá trị Q-Table cao nhất. Hãy triển khai chiến lược này và xem liệu nó có cải thiện khả năng giữ thăng bằng không.

## [Bài kiểm tra sau bài giảng](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Bài tập
[Huấn luyện Mountain Car](assignment.md)

## Kết luận

Giờ đây, chúng ta đã học cách huấn luyện tác tử để đạt được kết quả tốt chỉ bằng cách cung cấp cho chúng một hàm phần thưởng xác định trạng thái mong muốn của trò chơi, đồng thời tạo cơ hội để chúng khám phá không gian tìm kiếm một cách thông minh. Chúng ta đã áp dụng thành công thuật toán Q-Learning trong các môi trường rời rạc và liên tục, nhưng với các hành động rời rạc.

Điều quan trọng là cũng cần nghiên cứu những tình huống trong đó trạng thái hành động cũng liên tục, và không gian quan sát phức tạp hơn nhiều, chẳng hạn như hình ảnh từ màn hình trò chơi Atari. Với những bài toán đó, chúng ta thường cần sử dụng các kỹ thuật học máy mạnh mẽ hơn, chẳng hạn như mạng nơ-ron, để đạt được kết quả tốt. Những chủ đề nâng cao hơn này sẽ được đề cập trong khóa học AI nâng cao sắp tới của chúng tôi.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->