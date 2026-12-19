# AGENTS.md

Hướng dẫn dành cho các tác nhân lập trình làm việc trong **Machine Learning for Beginners**. Để xem phần giới thiệu dành cho con người, hãy đọc [README.md](README.md). Quy tắc dành cho mọi người nằm trong [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) và [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Không chỉnh sửa bản dịch

`translations/`, `translated_images/` và mọi thư mục con có tên `translations` hoặc `translated_images` được Co-op Translator tự động tạo.

- Không bao giờ chỉnh sửa, chạy lint, thực thi, xác thực, kiểm tra liên kết, đổi tên, di chuyển hoặc xóa tệp trong các đường dẫn này.
- Không tự dịch nội dung. Chỉ chỉnh sửa nguồn tiếng Anh; quy trình dịch sẽ tự xử lý.
- Không đưa các đường dẫn này vào bất kỳ tập lệnh, tìm kiếm, bộ lọc đường dẫn quy trình làm việc hay báo cáo nào bạn thêm.
- Nếu pull request chỉnh sửa thủ công các tệp đã dịch, hãy yêu cầu tác giả loại bỏ những chỉnh sửa đó.
- Quy tắc này cũng áp dụng cho các thư mục con được ứng dụng sử dụng, bao gồm `quiz-app/src/assets/translations/`. Không kiểm tra hoặc chạy lệnh đọc các tệp trong những thư mục này; hãy xem chúng là không thể truy cập và báo lại nếu điều đó ngăn cản việc kiểm tra được yêu cầu.

## Tổng quan dự án

Khóa học máy học kinh điển miễn phí kéo dài 12 tuần, gồm 26 bài học, dành cho người mới bắt đầu. Mỗi bài học sử dụng dữ liệu thực từ các nền văn hóa trên khắp thế giới, vì vậy hãy giữ chủ đề “du ngoạn vòng quanh thế giới”, thứ tự bài học và giọng văn thân thiện.

| Thư mục | Chủ đề |
| --- | --- |
| `1-Introduction/` | Kiến thức cơ bản về ML, lịch sử, tính công bằng, kỹ thuật |
| `2-Regression/` | Hồi quy với Python và R |
| `3-Web-App/` | Ứng dụng Flask phục vụ mô hình đã tuần tự hóa bằng pickle |
| `4-Classification/` | Bộ phân loại, cùng với ứng dụng ONNX trong `4-Applied/` |
| `5-Clustering/` | Phân cụm |
| `6-NLP/` | Xử lý ngôn ngữ tự nhiên |
| `7-TimeSeries/` | Dự báo bằng ARIMA và SVR |
| `8-Reinforcement/` | Học Q và Gymnasium |
| `9-Real-World/` | Ứng dụng và AI có trách nhiệm |
| `quiz-app/` | Ứng dụng trắc nghiệm Vue 3 và Vite (52 bài trắc nghiệm) |
| `index.html` | Trang Docsify (không cần bước build) |

Một thư mục bài học thường chứa `README.md`, `notebook.ipynb`, `solution/` (sổ tay Python và `solution/R/*.rmd`), `assignment.md` và `images/`. Hãy giữ scikit-learn làm thư viện cốt lõi. Học sâu thuộc về AI-for-Beginners, không phải dự án này.

## Lệnh thiết lập

Chỉ checkout mã nguồn tiếng Anh (sparse checkout, chạy một lần sau khi clone):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Môi trường Python (Python 3.11 trở lên):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Môi trường R (mở các `.rmd` tệp trong RStudio hoặc VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Ứng dụng trắc nghiệm (Node.js 22.12 trở lên). Theo quy định loại trừ bản dịch, không khởi chạy ứng dụng hoặc chạy kiểm thử trắc nghiệm/build: chúng tải thư mục lồng nhau `quiz-app/src/assets/translations/` . CI cài đặt các phần phụ thuộc và chỉ chạy lint trên các tệp nguồn không phải bản dịch.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Trang Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Xuất PDF (Node.js 22 trở lên, cùng với Google Chrome hoặc Microsoft Edge). `export-pdf.mjs` chuyển các bài học được liệt kê trong `docs/_sidebar.md` thành `pdf/readme.pdf`. Quy trình này không bao giờ đọc, liên kết đến hoặc yêu cầu thư mục bản dịch; trình duyệt chỉ có thể tải hình ảnh tiếng Anh cục bộ. HTML của bài học được phân tích và loại bỏ tập lệnh cùng nội dung chủ động khác, sau đó trang được hiển thị khi JavaScript bị tắt. Đặt `PDF_BROWSER_PATH` để sử dụng một trình duyệt dựa trên Chromium khác. `pdf/readme.pdf` là bản được xuất bản, vì vậy đừng commit PDF được tạo lại cùng với các thay đổi không liên quan.

```bash
npm ci
npm run convert
```

Codespaces và dev containers: mở kho lưu trữ trong Codespace. `.devcontainer/` cung cấp Python và Node. Chạy các lệnh Python ở trên sau khi môi trường khởi động.

## Lệnh build và kiểm thử

Trước khi hoàn tất, hãy chạy các lệnh phù hợp với thay đổi của bạn. CI sử dụng cùng những lệnh đó.

```bash
# Run every English notebook and check stored outputs
python .github/scripts/run_notebooks.py --timeout 300
# Fast check of stored outputs only (no execution)
python .github/scripts/run_notebooks.py --check-only

# Flask app: trains the model, then tests the home page and a prediction
python -m unittest discover -s 3-Web-App/1-Web-App/solution/web-app -p test_app.py -v

# ONNX app: model loads and makes one prediction
python -m pip install -r requirements-onnx.txt
python .github/scripts/smoke_onnx.py

# Quiz-app source lint only; do not run tests/build because they load excluded locale data
cd quiz-app && npm ci && npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'

# PDF export: sidebar order, link and image rewriting, and translation exclusions (run from the root)
npm ci && node --test .github/tests/pdf-export.test.mjs
```

- **Bài học R:** cài đặt các gói từ `r-packages.txt` bằng `pak`, sau đó render một bài bằng `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Liên kết:** `lychee` kiểm tra Markdown tiếng Anh. Quy trình làm việc trong `.github/workflows/validate-content.yml` cho biết chính xác các đối số và mục loại trừ. Sửa hoặc thay thế các liên kết hỏng. Chỉ thêm URL chính xác vào `.lycheeignore` sau khi xác nhận trang vẫn hoạt động nhưng chặn các trình kiểm tra tự động. Gắn neo cho từng ngoại lệ để các trang khác trên cùng máy chủ vẫn được kiểm tra.
- **Bỏ qua sổ tay:** `.github/scripts/run_notebooks.py` liệt kê các mẫu không thể chạy mà không cần giám sát vì chúng là phần khởi đầu hoặc cần bộ dữ liệu hay gói bên ngoài. Lỗi trong bất kỳ khối sổ tay nào được thực thi đều khiến quá trình xác thực thất bại; hãy xóa mục bỏ qua khi điều kiện tiên quyết đã được đáp ứng. Bảng `LONG_RUNNING` cung cấp lời giải Gymnasium, cần khoảng 5 đến 7 phút để huấn luyện, với thời gian chờ mỗi ô dài hơn.

## Quy ước về kiểu mã và nội dung

- Viết Python theo PEP 8, đặt tên rõ ràng và thêm chú thích ngắn cho các bước khó hiểu.
- Sử dụng API hiện hành: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` thay cho `append`, phép gán thay cho `inplace=True`, `gymnasium` thay cho `gym`, và không dùng các bí danh NumPy đã bị loại bỏ như `np.float` hoặc `np.int`.
- Sổ tay: xóa hoặc chạy lại các đầu ra để không có đầu ra nào chứa traceback hoặc cảnh báo ngừng hỗ trợ. Đặt `random_state` cho mọi yếu tố ngẫu nhiên để kết quả có thể lặp lại. Không bao giờ lưu bí mật, mã thông báo hoặc đường dẫn cá nhân.
- Cách viết: thân thiện, chào đón và khích lệ người mới bắt đầu. Giải thích mỗi thuật ngữ khi xuất hiện lần đầu, đồng thời phát triển mã từ đơn giản đến phức tạp.
- Giữ cấu trúc bài học: README, sổ tay, lời giải, bài tập và bài trắc nghiệm. Giữ ổn định số bài học, ID bài trắc nghiệm, tên bộ dữ liệu và liên kết. Nếu cần đổi tên, hãy cập nhật mọi chỗ tham chiếu bằng tiếng Anh.
- Khả năng truy cập: dùng văn bản thay thế có ý nghĩa, văn bản liên kết mang tính mô tả (không bao giờ dùng “ở đây”), và giữ các cấp tiêu đề theo đúng thứ tự.
- Giữ các đoạn mã trong README giống hệt mã trong sổ tay hoặc lời giải mà chúng mô tả.

## Phần phụ thuộc và bảo mật

- Các gói Python nằm trong `requirements.txt` (người học), `requirements-dev.txt` (người bảo trì), và `requirements-onnx.txt` (phần phụ thuộc tùy chọn để kiểm tra sơ bộ ONNX Runtime). Bài học Flask cũng có `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Các gói Node nằm trong `package.json` (thư mục gốc, dành cho việc xuất PDF: `marked`, `parse5`, dùng để phân tích HTML bài học nhằm loại bỏ nội dung chủ động, và `playwright-core`, dùng để điều khiển trình duyệt đã cài đặt mà không tải xuống trình duyệt nào) và `quiz-app/package.json`, mỗi gói có một `package-lock.json`. Tệp khóa phải sử dụng URL của kho đăng ký công khai.
- Tra cứu phiên bản hiện hành trên PyPI, npm và ghi chú phát hành của dự án tại thời điểm thực hiện. Đừng dựa vào phiên bản nhớ được; hãy ghi lại nguồn khi thay đổi mức phiên bản tối thiểu hoặc phiên bản ghim.
- Mỗi lần chỉ nâng cấp một nhóm, chạy các lệnh tương ứng ở trên và đảm bảo `npm audit` không có phát hiện mức độ cao hoặc nghiêm trọng.
- Không bao giờ commit bí mật, khóa API, mã thông báo hoặc URL riêng tư.
- Các quy trình làm việc sử dụng `permissions: contents: read` trừ khi một công việc cần nhiều hơn; hãy ghim các action bằng SHA commit đầy đủ và ghi phiên bản trong chú thích.
- Dependabot tạo các bản cập nhật hằng tuần theo nhóm cho pip, npm, devcontainers, Docker và GitHub Actions (`.github/dependabot.yml`). Chỉ gộp pull request của Dependabot khi các bước kiểm tra đều đạt và thay đổi là bản cập nhật nhỏ hoặc bản vá. Đánh dấu các bản cập nhật lớn để người bảo trì xem xét.
- Pickle không an toàn với các tệp không đáng tin cậy. Chỉ tải những mô hình do chính bạn huấn luyện, và chỉ dùng ứng dụng web làm bản demo học tập cục bộ.

## Hướng dẫn pull request

- Tạo nhánh từ `main` với tên ngắn, chẳng hạn `fix/regression-lesson-3-typo`. Không bao giờ force-push lên `main` hoặc bỏ qua các biện pháp bảo vệ nhánh.
- Định dạng tiêu đề: `[Section] Brief description`, ví dụ `[Regression] Fix typo in lesson 5`.
- Giữ mỗi pull request nhỏ và chỉ tập trung vào một chủ đề.
- Trong phần mô tả, nêu những gì đã thay đổi và lý do. Liên kết issue bằng `Fixes #123`. Ghi nhận những người đóng góp có công trình bạn kế thừa.
- Trước khi mở pull request: chạy các lệnh liên quan ở trên, kiểm tra liên kết và hình ảnh hoạt động, đồng thời xác nhận không có đường dẫn bản dịch nào bị thay đổi.
- Ký Thỏa thuận Cấp phép Người đóng góp của Microsoft và tuân thủ [Quy tắc Ứng xử](CODE_OF_CONDUCT.md).
- Các thay đổi đối với `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` và `CONTRIBUTING.md` cần được người bảo trì xem xét.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->