# Giới thiệu về học tăng cường và Q-Learning

![Tóm tắt về học tăng cường trong học máy qua một bản sketchnote](../../../../translated_images/vi/ml-reinforcement.94024374d63348db.webp)
> Bản sketchnote của [Tomomi Imura](https://www.twitter.com/girlie_mac)

Học tăng cường bao gồm ba khái niệm quan trọng: tác tử, một số trạng thái và một tập hợp hành động cho mỗi trạng thái. Khi thực hiện một hành động trong trạng thái đã xác định, tác tử sẽ nhận được phần thưởng. Hãy hình dung lại trò chơi máy tính Super Mario. Bạn là Mario, đang ở một màn chơi và đứng cạnh mép vực. Phía trên bạn là một đồng xu. Việc bạn là Mario, ở trong một màn chơi và tại một vị trí cụ thể... chính là trạng thái của bạn. Di chuyển một bước sang phải (một hành động) sẽ khiến bạn rơi xuống vực và nhận được điểm số thấp. Tuy nhiên, nhấn nút nhảy sẽ giúp bạn ghi điểm và vẫn sống sót. Đó là một kết quả tích cực và bạn sẽ được thưởng điểm số dương.

Bằng cách sử dụng học tăng cường và một trình mô phỏng (trò chơi), bạn có thể học cách chơi để tối đa hóa phần thưởng, tức là sống sót và ghi được càng nhiều điểm càng tốt.

[![Giới thiệu về học tăng cường](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Nhấp vào hình ảnh phía trên để nghe Dmitry thảo luận về học tăng cường

## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Điều kiện tiên quyết và thiết lập

Trong bài học này, chúng ta sẽ thử nghiệm một số mã Python. Bạn cần có khả năng chạy mã Jupyter Notebook của bài học này, trên máy tính của mình hoặc trên đám mây.

Bạn có thể mở [notebook của bài học](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) và thực hành theo bài học này.

> **Lưu ý:** Nếu mở mã này từ đám mây, bạn cũng cần tải [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) tệp được sử dụng trong mã notebook. Hãy thêm tệp đó vào cùng thư mục với notebook. Đảm bảo rằng `numpy`, `matplotlib`, và `opencv-python` đã được cài đặt (`pip install numpy matplotlib opencv-python`), vì `rlboard.py` sử dụng OpenCV (`cv2`) để hiển thị bảng.

## Giới thiệu

Trong bài học này, chúng ta sẽ khám phá thế giới của **[Peter và chó sói](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, lấy cảm hứng từ một truyện cổ tích âm nhạc của nhà soạn nhạc người Nga, [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Chúng ta sẽ sử dụng **học tăng cường** để Peter khám phá môi trường, thu thập những quả táo ngon và tránh gặp chó sói.

**Học tăng cường** (RL) là một kỹ thuật học tập cho phép chúng ta tìm hiểu hành vi tối ưu của một **tác tử** trong một **môi trường** thông qua nhiều lần thử nghiệm. Một tác tử trong môi trường này cần có một **mục tiêu**, được xác định bởi một **hàm phần thưởng**.

## Môi trường

Để đơn giản, hãy xem thế giới của Peter như một bảng vuông có kích thước `width` x `height`, như sau:

![Môi trường của Peter](../../../../translated_images/vi/environment.40ba3cb66256c93f.webp)

Mỗi ô trên bảng này có thể là:

* **đất**, nơi Peter và các sinh vật khác có thể đi lại.
* **nước**, nơi hiển nhiên bạn không thể đi lại.
* một **cái cây** hoặc **cỏ**, nơi bạn có thể nghỉ ngơi.
* một **quả táo**, tượng trưng cho thứ mà Peter sẽ vui mừng tìm thấy để tự nuôi sống mình.
* một **con sói**, loài nguy hiểm và cần tránh.

Có một mô-đun Python riêng biệt, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), chứa mã để làm việc với môi trường này. Vì mã này không quan trọng để hiểu các khái niệm của chúng ta, chúng ta sẽ nhập mô-đun và dùng nó để tạo bảng mẫu (khối mã 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Mã này sẽ in ra hình ảnh môi trường tương tự như hình phía trên.

## Hành động và chính sách

Trong ví dụ của chúng ta, mục tiêu của Peter là tìm được quả táo mà không gặp chó sói hay các chướng ngại vật khác. Để làm điều đó, về cơ bản cậu ấy có thể đi quanh cho đến khi tìm thấy quả táo.

Do đó, tại bất kỳ vị trí nào, cậu ấy có thể chọn một trong các hành động sau: lên, xuống, trái và phải.

Chúng ta sẽ định nghĩa các hành động đó dưới dạng từ điển và ánh xạ chúng với các cặp thay đổi tọa độ tương ứng. Ví dụ, di chuyển sang phải (`R`) sẽ tương ứng với một cặp `(1,0)`. (khối mã 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Tóm lại, chiến lược và mục tiêu của tình huống này như sau:

- **Chiến lược**, của tác tử (Peter) được xác định bởi một thứ gọi là **chính sách**. Chính sách là một hàm trả về hành động tại bất kỳ trạng thái nào. Trong trường hợp của chúng ta, trạng thái của bài toán được biểu diễn bằng bảng, bao gồm vị trí hiện tại của người chơi.

- **Mục tiêu**, của học tăng cường là cuối cùng học được một chính sách tốt giúp giải quyết vấn đề hiệu quả. Tuy nhiên, để làm mốc cơ sở, hãy xem xét chính sách đơn giản nhất có tên là **bước đi ngẫu nhiên**.

## Bước đi ngẫu nhiên

Trước tiên, hãy giải bài toán bằng cách triển khai chiến lược bước đi ngẫu nhiên. Với cách này, chúng ta sẽ chọn ngẫu nhiên hành động tiếp theo trong số các hành động được phép cho đến khi đến được quả táo (khối mã 3).

1. Triển khai bước đi ngẫu nhiên bằng đoạn mã sau:

    ```python
    def random_policy(m):
        return random.choice(list(actions))
    
    def walk(m,policy,start_position=None):
        n = 0 # number of steps
        # set initial position
        if start_position:
            m.human = start_position 
        else:
            m.random_start()
        while True:
            if m.at() == Board.Cell.apple:
                return n # success!
            if m.at() in [Board.Cell.wolf, Board.Cell.water]:
                return -1 # eaten by wolf or drowned
            while True:
                a = actions[policy(m)]
                new_pos = m.move_pos(m.human,a)
                if m.is_valid(new_pos) and m.at(new_pos)!=Board.Cell.water:
                    m.move(a) # do the actual move
                    break
            n+=1
    
    walk(m,random_policy)
    ```

    Lệnh gọi `walk` sẽ trả về độ dài của đường đi tương ứng, giá trị này có thể thay đổi giữa các lần chạy. 

1. Chạy thử nghiệm bước đi nhiều lần (chẳng hạn 100 lần)và in ra các thống kê thu được (khối mã 4):

    ```python
    def print_statistics(policy):
        s,w,n = 0,0,0
        for _ in range(100):
            z = walk(m,policy)
            if z<0:
                w+=1
            else:
                s += z
                n += 1
        print(f"Average path length = {s/n}, eaten by wolf: {w} times")
    
    print_statistics(random_policy)
    ```

    Lưu ý rằng độ dài trung bình của một đường đi vào khoảng 30–40 bước, khá nhiều nếu xét việc khoảng cách trung bình đến quả táo gần nhất chỉ khoảng 5–6 bước.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Hàm phần thưởng

Để chính sách thông minh hơn, chúng ta cần hiểu những bước đi nào “tốt hơn” những bước khác. Để làm điều đó, chúng ta cần xác định mục tiêu.

Có thể xác định mục tiêu bằng một **hàm phần thưởng**, trả về một giá trị điểm số cho mỗi trạng thái. Số điểm càng cao thì phần thưởng càng tốt. (khối mã 5)

```python
move_reward = -0.1
goal_reward = 10
end_reward = -10

def reward(m,pos=None):
    pos = pos or m.human
    if not m.is_valid(pos):
        return end_reward
    x = m.at(pos)
    if x==Board.Cell.water or x == Board.Cell.wolf:
        return end_reward
    if x==Board.Cell.apple:
        return goal_reward
    return move_reward
```

Một điều thú vị về các hàm phần thưởng là trong hầu hết trường hợp, *chúng ta chỉ nhận được phần thưởng đáng kể khi kết thúc trò chơi*. Điều này có nghĩa là thuật toán của chúng ta cần tìm cách ghi nhớ những bước đi “tốt” dẫn đến phần thưởng tích cực ở cuối trò chơi và tăng tầm quan trọng của chúng. Tương tự, cần hạn chế mọi bước đi dẫn đến kết quả xấu.

## Q-Learning

Một thuật toán mà chúng ta sẽ thảo luận ở đây có tên là **Q-Learning**. Trong thuật toán này, chính sách được xác định bằng một hàm (hoặc một cấu trúc dữ liệu) gọi là **Q-Table**. Nó ghi lại mức độ “tốt” của từng hành động trong một trạng thái nhất định.

Tên gọi Q-Table xuất phát từ việc thường thuận tiện khi biểu diễn nó dưới dạng bảng hoặc mảng nhiều chiều. Vì bảng của chúng ta có kích thước `width` x `height`, ta có thể biểu diễn Q-Table bằng một mảng numpy có hình dạng `width` x `height` x `len(actions)`: (khối mã 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Lưu ý rằng chúng ta khởi tạo mọi giá trị trong Q-Table bằng cùng một giá trị, trong trường hợp này là 0.25. Điều này tương ứng với chính sách “bước đi ngẫu nhiên”, vì mọi bước đi ở mỗi trạng thái đều tốt như nhau. Chúng ta có thể truyền Q-Table vào `plot` hàm để trực quan hóa bảng trên môi trường: `m.plot(Q)`.

![Môi trường của Peter](../../../../translated_images/vi/env_init.04e8f26d2d60089e.webp)

Ở giữa mỗi ô có một “mũi tên” chỉ hướng di chuyển được ưu tiên. Vì mọi hướng đều như nhau nên một dấu chấm sẽ được hiển thị.

Bây giờ, chúng ta cần chạy mô phỏng, khám phá môi trường và học được một phân bố giá trị Q-Table tốt hơn, giúp tìm đường đến quả táo nhanh hơn nhiều.

## Cốt lõi của Q-Learning: Phương trình Bellman

Khi bắt đầu di chuyển, mỗi hành động sẽ có một phần thưởng tương ứng, tức là về lý thuyết, chúng ta có thể chọn hành động tiếp theo dựa trên phần thưởng tức thời cao nhất. Tuy nhiên, trong hầu hết trạng thái, bước đi sẽ không giúp đạt mục tiêu đến được quả táo, vì vậy chúng ta không thể quyết định ngay hướng nào tốt hơn.

> Hãy nhớ rằng kết quả tức thời không phải điều quan trọng; điều quan trọng là kết quả cuối cùng mà chúng ta nhận được khi kết thúc mô phỏng.

Để tính đến phần thưởng bị trì hoãn này, chúng ta cần sử dụng các nguyên lý của **[quy hoạch động](https://en.wikipedia.org/wiki/Dynamic_programming)**, cho phép chúng ta suy nghĩ về vấn đề theo cách đệ quy.

Giả sử hiện tại chúng ta đang ở trạng thái *s*, và muốn di chuyển đến trạng thái tiếp theo *s'*. Khi làm vậy, chúng ta sẽ nhận được phần thưởng tức thời *r(s,a)*, được xác định bởi hàm phần thưởng, cộng với một phần thưởng trong tương lai. Nếu giả sử Q-Table phản ánh chính xác mức độ “hấp dẫn” của mỗi hành động, thì ở trạng thái *s'* chúng ta sẽ chọn hành động *a* tương ứng với giá trị tối đa của *Q(s',a')*. Vì vậy, phần thưởng tương lai tốt nhất có thể nhận được ở trạng thái *s* sẽ được xác định là `max`<sub>a'</sub>*Q(s',a')* (giá trị cực đại ở đây được tính trên mọi hành động khả thi *a'* tại trạng thái *s'*).

Điều này tạo nên **công thức Bellman** để tính giá trị của Q-Table tại trạng thái *s*, với hành động *a*:

<img src="../../../../translated_images/vi/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Ở đây, γ là một đại lượng gọi là **hệ số chiết khấu** xác định mức độ ưu tiên phần thưởng hiện tại so với phần thưởng tương lai và ngược lại.

## Thuật toán học

Dựa trên phương trình ở trên, giờ đây chúng ta có thể viết mã giả cho thuật toán học của mình:

* Khởi tạo Q-Table Q bằng các số bằng nhau cho mọi trạng thái và hành động
* Đặt tốc độ học α ← 1
* Lặp lại mô phỏng nhiều lần
   1. Bắt đầu tại một vị trí ngẫu nhiên
   1. Lặp lại
        1. Chọn một hành động *a* tại trạng thái *s*
        2. Thực hiện hành động bằng cách di chuyển đến trạng thái mới *s'*
        3. Nếu gặp điều kiện kết thúc trò chơi hoặc tổng phần thưởng quá nhỏ thì thoát khỏi mô phỏng  
        4. Tính phần thưởng *r* tại trạng thái mới
        5. Cập nhật hàm Q theo phương trình Bellman: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Cập nhật tổng phần thưởng và giảm α.

## Khai thác và khám phá

Trong thuật toán trên, chúng ta chưa nêu rõ cách chọn hành động ở bước 2.1. Nếu chọn hành động ngẫu nhiên, chúng ta sẽ ngẫu nhiên **khám phá** môi trường và nhiều khả năng cũng thường xuyên gặp thất bại, đồng thời khám phá những khu vực mà bình thường chúng ta sẽ không đến. Một cách tiếp cận khác là **khai thác** các giá trị Q-Table đã biết để chọn hành động tốt nhất (có giá trị Q-Table cao hơn) tại trạng thái *s*. Tuy nhiên, cách này sẽ ngăn chúng ta khám phá các trạng thái khác và có khả năng khiến chúng ta không tìm được giải pháp tối ưu.

Vì vậy, cách tốt nhất là cân bằng giữa khám phá và khai thác. Có thể làm điều này bằng cách chọn hành động tại trạng thái *s* với xác suất tỷ lệ thuận với các giá trị trong Q-Table. Ban đầu, khi mọi giá trị trong Q-Table đều bằng nhau, việc này tương ứng với lựa chọn ngẫu nhiên. Nhưng khi hiểu thêm về môi trường, ta sẽ có xu hướng đi theo lộ trình tối ưu hơn, đồng thời vẫn cho phép tác tử thỉnh thoảng chọn một con đường chưa được khám phá.

## Triển khai bằng Python

Bây giờ chúng ta đã sẵn sàng triển khai thuật toán học. Trước khi thực hiện, chúng ta cũng cần một hàm để chuyển các số bất kỳ trong Q-Table thành một vectơ xác suất cho những hành động tương ứng.

1. Tạo một hàm `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Chúng ta cộng thêm một vài `eps` vào vectơ ban đầu để tránh phép chia cho 0 trong trường hợp ban đầu, khi mọi thành phần của vectơ đều giống nhau.

Chạy thuật toán học qua 5000 lần thử nghiệm, còn gọi là **epoch**: (khối mã 8)
```python
for epoch in range(5000):

    # Pick initial point
    m.random_start()

    # Start travelling
    n = 0
    cum_reward = 0
    while True:
        x, y = m.human
        v = probs(Q[x, y])
        a = random.choices(list(actions), weights=v)[0]
        dpos = actions[a]
        m.move(dpos, check_correctness=False) # we allow player to move outside the board, which terminates episode
        r = reward(m)
        cum_reward += r
        if r == end_reward or cum_reward < -1000:
            lpath.append(n)
            break
        alpha = np.exp(-n / 10e5)
        gamma = 0.5
        ai = action_idx[a]
        Q[x, y, ai] = (1 - alpha) * Q[x, y, ai] + alpha * (r + gamma * Q[x + dpos[0], y + dpos[1]].max())
        n += 1
```

Sau khi chạy thuật toán này, Q-Table sẽ được cập nhật bằng các giá trị thể hiện mức độ hấp dẫn của những hành động khác nhau tại mỗi bước. Chúng ta có thể thử trực quan hóa Q-Table bằng cách vẽ một vectơ trong mỗi ô, chỉ về hướng di chuyển mong muốn. Để đơn giản, chúng ta vẽ một vòng tròn nhỏ thay cho đầu mũi tên.

<img src="../../../../translated_images/vi/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Kiểm tra chính sách

Vì Q-Table liệt kê mức độ “hấp dẫn” của từng hành động ở mỗi trạng thái, ta có thể dễ dàng dùng nó để xác định cách di chuyển hiệu quả trong thế giới của mình. Trong trường hợp đơn giản nhất, ta có thể chọn hành động tương ứng với giá trị Q-Table cao nhất: (khối mã 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Nếu thử chạy đoạn mã trên vài lần, bạn có thể nhận thấy đôi khi chương trình bị “treo” và bạn cần nhấn nút STOP trong notebook để ngắt chương trình. Điều này xảy ra vì có thể có những tình huống mà hai trạng thái “trỏ” đến nhau theo giá trị Q tối ưu; khi đó, tác tử sẽ di chuyển qua lại giữa các trạng thái ấy vô thời hạn.

## 🚀Thử thách

> **Nhiệm vụ 1:** Hãy sửa đổi `walk` hàm để giới hạn độ dài tối đa của đường đi ở một số bước nhất định (chẳng hạn 100), và quan sát đoạn mã trên đôi khi trả về giá trị này.

> **Nhiệm vụ 2:** Hãy sửa đổi `walk` hàm sao cho tác tử không quay lại những nơi mình đã từng đến. Điều này sẽ ngăn `walk` lặp vô hạn; tuy nhiên, tác tử vẫn có thể bị “mắc kẹt” ở một vị trí mà nó không thể thoát ra.

## Điều hướng

Một chính sách điều hướng tốt hơn là chính sách ta đã dùng trong quá trình huấn luyện, kết hợp giữa khai thác và khám phá. Với chính sách này, ta sẽ chọn mỗi hành động với một xác suất nhất định, tỷ lệ thuận với các giá trị trong Q-Table. Chiến lược này vẫn có thể khiến tác tử quay lại vị trí mà nó đã khám phá, nhưng như bạn có thể thấy trong đoạn mã bên dưới, nó tạo ra độ dài đường đi trung bình rất ngắn đến vị trí mong muốn (hãy nhớ rằng `print_statistics` chạy mô phỏng 100 lần): (khối mã 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Sau khi chạy đoạn mã này, bạn sẽ nhận được độ dài đường đi trung bình nhỏ hơn nhiều so với trước, trong khoảng từ 3 đến 6.

## Tìm hiểu quá trình học

Như đã đề cập, quá trình học là sự cân bằng giữa việc khám phá và khai thác kiến thức đã thu nhận về cấu trúc của không gian vấn đề. Ta đã thấy rằng kết quả học tập (khả năng giúp tác tử tìm được đường đi ngắn đến đích) đã được cải thiện, nhưng cũng rất thú vị khi quan sát độ dài đường đi trung bình thay đổi như thế nào trong quá trình học:

<img src="../../../../translated_images/vi/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Có thể tóm tắt những điều rút ra được như sau:

- **Độ dài đường đi trung bình tăng**. Ở đây, ta thấy rằng ban đầu độ dài đường đi trung bình tăng lên. Có lẽ là vì khi chưa biết gì về môi trường, ta dễ bị mắc kẹt ở các trạng thái bất lợi như nước hoặc sói. Khi hiểu biết nhiều hơn và bắt đầu vận dụng kiến thức đó, ta có thể khám phá môi trường lâu hơn, nhưng vẫn chưa biết rõ táo ở đâu.

- **Độ dài đường đi giảm khi ta học được nhiều hơn**. Khi đã học đủ, tác tử sẽ dễ đạt được mục tiêu hơn và độ dài đường đi bắt đầu giảm. Tuy nhiên, ta vẫn tiếp tục khám phá, nên thường đi chệch khỏi đường đi tốt nhất và thử những lựa chọn mới, khiến đường đi dài hơn mức tối ưu.

- **Độ dài tăng đột ngột**. Điều ta cũng nhận thấy trên biểu đồ này là tại một thời điểm, độ dài tăng đột ngột. Điều này cho thấy tính ngẫu nhiên của quá trình và việc đôi khi ta có thể “làm hỏng” các hệ số trong Q-Table bằng cách ghi đè chúng bằng giá trị mới. Về lý tưởng, cần giảm thiểu điều này bằng cách giảm tốc độ học (chẳng hạn, khi gần kết thúc quá trình huấn luyện, ta chỉ điều chỉnh các giá trị Q-Table một lượng nhỏ).

Nhìn chung, cần nhớ rằng mức độ thành công và chất lượng của quá trình học phụ thuộc đáng kể vào các tham số như tốc độ học, mức giảm tốc độ học và hệ số chiết khấu. Những tham số này thường được gọi là **siêu tham số**, để phân biệt chúng với **các tham số**, được tối ưu hóa trong quá trình huấn luyện (chẳng hạn như các hệ số Q-Table). Quá trình tìm ra các giá trị siêu tham số tốt nhất được gọi là **tối ưu hóa siêu tham số**, và đây là một chủ đề riêng đáng được tìm hiểu.

## [Bài kiểm tra sau bài giảng](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Bài tập 
[Một thế giới thực tế hơn](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->