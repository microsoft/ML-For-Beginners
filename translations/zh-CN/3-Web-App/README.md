# 构建一个使用机器学习模型的 Web 应用

本课程的这一部分将介绍一个应用机器学习主题：如何将 Scikit-learn 模型保存为文件，以便在 Web 应用中用于进行预测。保存模型后，你将学习如何在使用 Flask 构建的 Web 应用中使用它。你将首先使用一些有关不明飞行物目击事件的数据创建一个模型! 然后，你将构建一个 Web 应用，让你输入秒数、纬度和经度值，以预测哪个国家报告了不明飞行物目击事件。

![UFO 停车场](../../../translated_images/zh-CN/ufo.9e787f5161da9d4d.webp)

照片由 <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> 发表于 <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## 课程

1. [构建 Web 应用](1-Web-App/README.md)

## 鸣谢

《构建 Web 应用》由以下作者倾注 ♥️ 撰写： [Jen Looper](https://twitter.com/jenlooper).

♥️ 测验由 Rohan Raj 编写。

该数据集包含向国家 UFO 报告中心报告的不明飞行物目击事件 (NUFORC)。最初发布于 [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (存档副本)，此代码库将其作为 [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

此 Web 应用架构的部分灵感来自 [Abhinav Sagar 的作品](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->