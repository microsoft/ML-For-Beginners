# 强化生成的 R lesson HTML

已纳入版本控制的 `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
和 `lesson_12.html` 嵌入了 Bootstrap 3.3.5 和 jQuery UI 1.11.4 (第 1–2 课) 或
1.13.2 (第 4、11–12 课)。这些是本地的定点供应商代码补丁，并非
上游库升级。现有许可证声明予以保留。

使用任一相邻的 `.Rmd` 文件完成渲染后 `rmarkdown::render`，运行
以下命令（从仓库根目录执行） (Node.js 18 或更高版本):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

该命令会处理脚本中列出的五个明确路径。它会保留
换行符、课程内容、样式、导航以及嵌入的源代码下载
负载。重复应用不会产生任何更改。写入前会验证每个输入，拒绝意外的 Bootstrap 代码或缺失的
重复 UI 补丁模式，/并且
会以失败状态退出，而不是悄悄跳过已更改的供应商代码包。
渲染工具更改这些代码包时，请在更新预期哈希或补丁模式之前检查其新代码。
Bootstrap SHA-256 指纹会在将 CRLF 规范化为 LF 后进行检查，
因此渲染和检出时使用的换行符格式均可正常处理。

## 本地补丁策略

- UI 选项卡会对反斜杠进行转义 <strong>之后再处理</strong> 标点符号。旧版 UI 单选按钮分组
  会逐字比较 DOM 名称，而不是将其插入选择器中，
  并保留现有的表单和无表单作用域。
- Bootstrap 的 alert、carousel、collapse、dropdown、modal 和 tab 目标使用
  仅限选择器的查找方式，而不使用可处理 HTML 的 jQuery 字符串构造。
  选项卡仍接受现有的 DOM/jQuery 目标。
- Tooltip/和 popover 的视口以及 affix 目标会将字符串视为选择器，同时
  保留 DOM、jQuery 和默认 window 目标。视口回调仍会使用原始上下文和参数
  运行一次；字符串结果也会使用仅限选择器的
  查找方式。
- 旧版 UI 定位会将字符串 `of` 目标视为选择器，与
  较新的捆绑 UI 版本保持一致。两个 UI 版本也都对字符串
  容器 `within` 使用仅限选择器的查找方式，同时保留元素、window 和 document
  容器。旧版定位对 window/和 document
  容器使用零偏移量，避免对这些对象调用仅适用于元素的 jQuery `offset()` 方法。
- Tooltip 标题和 popover 标题/内容均为 **纯文本，**, 包括
  来自 DOM 属性或回调的值，即使提供了 `html: true` 或 `data-html="true"`
  也是如此。标记会按字面显示。Bootstrap 默认的 tooltip/和 popover
  模板构造方式予以保留；自定义模板仍被视为可信代码。

这些防御纵深措施针对七项转义不完整问题和三十项
Bootstrap DOM 处理高严重性问题，以及十二项中严重性的
视口、affix 和旧版定位问题。与之密切相关的 `within`
容器处理也得到了强化。在这些静态页面中，尚未确认存在攻击者可控的输入路径。
现代 UI 中已有保护的 `of` 处理方式以及
仅限片段的 location 导航保持不变；其八条警报似乎是误报，而不是删除保护性代码的理由。通过这些检查
并不能证明 CodeQL 警报已解决；请另行重新运行 CodeQL 进行确认。
此命令不会关闭任何警报。
验证

## 无依赖项的 Node 测试会对实际的内联 JavaScript 进行语法检查，将非供应商内容与 Git 比较

，并检查重复应用以及对意外输入的拒绝情况。
如果安装了 Chrome 或 Edge，测试还会在无头 Chromium 中运行 `HEAD`实际的
嵌入式供应商脚本，检查危险字符串、字面 **选择器
单选按钮名称、常规目标导航、浮动目录、** tooltip 和
popover 文本策略、视口回调、affix 选项、定位/目标、
容器以及源代码下载文件名/负载。
测试会查找标准的 Windows Chrome/或 Edge 安装，也可以使用/中的可执行文件路径。

如果找不到浏览器，测试会明确跳过；/跳过并不代表已通过浏览器验证。浏览器测试框架和独立配置文件会在
下创建 `R_HTML_BROWSER`并在之后删除。运行器要求在 40 秒内收到
完整的浏览器报告，并且只会终止使用其独立配置文件的进程，因此后台浏览器
崩溃处理进程不会导致 `.github\tests` 测试无限期等待。
此测试套件不会调用 R、R Markdown 渲染或 CodeQL。
后台浏览器/崩溃处理进程不会让
测试无限期等待。此测试套件不会调用 R、R Markdown 渲染或 CodeQL。
此测试套件不会调用 R、R Markdown 渲染或 CodeQL。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->