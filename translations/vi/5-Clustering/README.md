# Các mô hình phân cụm trong học máy

Phân cụm là một tác vụ học máy nhằm tìm những đối tượng tương tự nhau và nhóm chúng thành các nhóm gọi là cụm. Điểm khác biệt giữa phân cụm và các phương pháp học máy khác là mọi việc diễn ra tự động; thực tế, có thể nói đây là điều ngược lại với học có giám sát.

## Chủ đề khu vực: các mô hình phân cụm cho thị hiếu âm nhạc của khán giả Nigeria 🎧

Khán giả Nigeria có thị hiếu âm nhạc đa dạng. Sử dụng dữ liệu được thu thập từ Spotify (lấy cảm hứng từ [bài viết này](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), hãy cùng xem một số bản nhạc phổ biến ở Nigeria. Bộ dữ liệu này bao gồm thông tin về điểm số 'khả năng nhảy', 'độ acoustic', độ lớn âm thanh, 'độ giống lời nói', mức độ phổ biến và năng lượng của nhiều bài hát. Sẽ rất thú vị khi khám phá các mẫu trong dữ liệu này!

![Một chiếc đĩa than](../../../translated_images/vi/turntable.f2b86b13c53302dc.webp)

> Ảnh của <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> trên <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
Trong loạt bài học này, bạn sẽ khám phá những cách mới để phân tích dữ liệu bằng các kỹ thuật phân cụm. Phân cụm đặc biệt hữu ích khi bộ dữ liệu của bạn không có nhãn. Nếu dữ liệu có nhãn, thì các kỹ thuật phân loại như những kỹ thuật bạn đã học trong các bài trước có thể hữu ích hơn. Tuy nhiên, khi muốn nhóm dữ liệu chưa được gắn nhãn, phân cụm là một cách tuyệt vời để khám phá các mẫu.

> Có những công cụ ít cần viết mã hữu ích có thể giúp bạn tìm hiểu cách làm việc với các mô hình phân cụm. Hãy thử [Azure ML cho tác vụ này](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Các bài học

1. [Giới thiệu về phân cụm](1-Visualize/README.md)
2. [Phân cụm K-Means](2-K-Means/README.md)

## Ghi công

Các bài học này được viết với 🎶 bởi [Jen Looper](https://www.twitter.com/jenlooper) với phần đánh giá hữu ích từ [Rishit Dagli](https://twitter.com/rishit_dagli) và [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

Bộ dữ liệu [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) được lấy từ Kaggle, dữ liệu được thu thập từ Spotify.

Một số ví dụ K-Means hữu ích góp phần tạo nên bài học này bao gồm ví dụ [khám phá iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), [sổ tay hướng dẫn nhập môn](https://www.kaggle.com/prashant111/k-means-clustering-with-python)và một ví dụ giả định về tổ chức phi chính phủ của người dùng Kaggle ankandash hiện không còn truy cập được.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->