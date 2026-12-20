# 仓库健康状况审查

审查日期： **2026年12月9日**. 原始基线： `7b31226f1764ee012cdfccd352ddad8de8dc23d9`。后续修复和候选验证使用下文逐一标明的分支；本审查 <strong>并非</strong> 对所有教程进行的一次完整、统一的修复后认证。

审查遵循了 `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`，并且 `TROUBLESHOOTING.md`。稀疏检出排除了生成的 `translations/` 和 `translated_images/`。修复仅针对英文源文件；生成的课程译文必须通过 Co-op Translator 重新同步。保留了现有作者信息、致谢、许可信息和学习者练习占位内容。

## 1. 执行摘要

**总体健康度：5/10，暂定.** 这是维护者的判断，并非统计质量分数。执行情况、技术准确性、链接、安全验证和维护自动化各项均为 1/2：已验证有实质性改进，但这些领域无一完全通过。不得将该分数解读为发布批准。

初始执行记录包含 **51 个 notebook：20 个通过、22 个失败，另有 9 个因 R 不可用而受阻**. 42 个 Python notebook 中，20 个最初执行完成；空练习也计入这些原始数量。随后针对性重跑验证了修复后的解决方案、恢复的起始结构、真实的 Flask 预测、ONNX 推理、测验应用和 Docsify 导航。空起始文件通过，只能算解析器/执行冒烟检查，不能说明课程已完成。

已创建 9 个针对性修复 PR。GitHub 随后报告这 9 个 PR 均已合并；这些合并是在本次会话的合并命令之外完成的。对所有 25 个原先已打开的 PR 均进行了带头部提交保护的审查；其中两项运行时审查在长时间执行结束后进行了更新。原有的七个 issue 仍处于打开状态，下文列出了处理意见和拟定评论。

### 仍待处理的十大风险与决策

1. **评估数据泄漏:** 分类数据在原始代码中先经过重采样，然后才划分训练/集。 #1069 是实质性修正；它与 #1070
2. **的组合 Python 验证已通过，但仍需维护者审查。:** 九个 R notebook 和九个 Rmd 源文件均未执行/或渲染。无法通过 Python 运行认证 R 包兼容性和 R 生成的 HTML。
3. **旧版强化学习 API:** #1087 的 Gymnasium 解决方案可以执行，但迁移仍是一个现有功能 PR，需要审查。一次随机运行的平均奖励为 190.17；这并不能证明 CartPole-v1 已解决。
4. **尚未解决的安全积压:** 基线中有 26 个 Dependabot 警报和 60 个代码扫描警报。对选定环境进行的本地干净审计不会关闭这些警报，也不能证明整个仓库安全。
5. **生成的 R HTML:** 有 57 个代码扫描警报涉及生成的 R HTML/供应商内容。请使用受支持的 R 工具链重新生成并再次扫描；不要手动编辑打包的/压缩库。
6. **外部数据前置条件:** 酒店评论解决方案需要单独获取的 Kaggle 数据集及其派生文件。没有绕过身份验证、许可或数据集下载前置条件。
7. **ARIMA 语义:** 小时/张量兼容性已修复，但 README 中的预测范围/坐标轴修正（位于 #1072）仍需单独审查决策。不要合并 #1065.
8. **中额外目标表格的修改。:** 尚待处理的链接问题/最初有 29 个唯一外部目标返回 404
9. **或 410，另有 32 个无法验证。已替换 11 个已停用的 R 测验端点，但没有在单个最终组合修订版上重新运行完整链接扫描。:** 自动化门禁不完整/当前构建工作流不会在每个 PR 上对所有 Python/R 解决方案、数据集前置条件和链接进行认证。仓库自动合并处于禁用状态；没有绕过此设置。
10. **发布来源验证仍使用模板产物:** SLSA 输出连接已修复，但工作流仍会创建占位产物。维护者必须选择真实的发布对象，或停用未使用的模板。

### 环境与覆盖范围

| 领域 | 测量结果 |
|---|---|
| Python | 隔离的 Python 3.11.14 环境；在一次性副本中执行源代码 |
| 核心测试技术栈 | NumPy 2.4.6、pandas 3.1.2、scikit-learn 1.9.1、seaborn 0.13.2、statsmodels 0.15.0 |
| 其他已测试运行时 | Flask 3.1.3、Werkzeug 3.1.9、TextBlob 0.20.1、NLTK 3.10.4、PyTorch 2.15.0、ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / 容器 | `Rscript` 不可用；Docker 的 Linux 引擎不可用。不能声称已构建 R 4.x 或 devcontainer |
| 测验完整性 | 52 个英文测验 ID、156 道题，每题恰有一个答案键 |
| 链接清单 | 提取到 1,409 个链接实例；570 个唯一外部 URL：509 个成功，29 个 HTTP 404/410，32 个受阻/个未验证；4 个确实缺失的内部目标 |
| Docsify | 已渲染版本 4.13.1；根侧边栏有 19 个链接；回归工具课程导航已渲染，包含 15 个侧边栏链接和测验 ID 9/10 |
| 内容审查 | 针对失败、API、评估顺序、预测语义和测验进行了技术审查；并未对每条说明文字、图表或作者署名进行穷尽式独立验证 |

依赖项/导入清单包括 Python 辅助工具和 notebook 单元格、Python requirements 清单、两个 npm 清单/锁文件以及 R 库声明。下文的计数和弃用 API 比假定每个声明的依赖都经过独立锁定或测试更可靠。

## 2. 逐课结果

此表区分了已执行的解决方案和包含练习的起始文件。 **R 受阻** 表示 R notebook 和对应的 Rmd 均未通过认证。 **无/对应项** 表示该课程没有对应的 notebook，并不代表其说明文字已经过独立认证。

损坏链接列统计了在该课程目录树的原始快照中返回 404/或 410 的唯一外部目标。数量为零不代表没有受阻请求、软 404 内容、通用测验主页链接或缺失的内部目标。所有 26 组经过评估的英文课程 README 测验链接均已修复，并已依据在线标题进行核对，网址为 #1097.

| 课程 | 运行情况 (Python/R) | 准确性问题 / 限制 | 过时 API | 损坏链接，基线 | 处理措施 |
|---|---|---|---|---:|---|
| 1. 机器学习导论 | 无/对应项 / 无/对应项 | 三个测验概念需要更严谨的措辞；没有声称所有机器学习都在模拟大脑 | 针对性文字审查未发现可确认的问题 | 0 | #1104 修改了四条英文测验字符串 |
| 2. 机器学习历史 | 无/对应项 / 无/对应项 | 未确认有针对性的技术缺陷；未对历史说法进行全面的来源复核 | 无/对应项 | 0 | 测验链接已修复；保留后续内容审查 |
| 3. 公平性 | 无/对应项 / 无/对应项 | 负责任 AI 资源替换项已独立解决问题 | 已停用的资源目标 | 0 | #1046 已审查；仓库策略拒绝了自动合并 |
| 4. 机器学习技术 | 无/对应项 / 无/对应项 | 未发现针对性缺陷；并非完整准确性认证 | 无/对应项 | 0 | 测验链接已修复 |
| 5. 回归工具 | 解决方案通过；恢复后的起始文件冒烟检查通过 / R 受阻 | 空起始文件必须保留为练习，不能复制解决方案内容 | 没有阻碍 Python 解决方案的问题 | 1 | #1096 已合并；仍需进行 R 验证 |
| 6. 回归数据 | Python 起始文件/解决方案通过 / R 受阻 | 未发现新的执行缺陷 | 未发现阻碍性的 Python API 问题 | 0 | 保持解决方案输出与初学者练习之间的区别 |
| 7. 线性 / 多项式回归 | Python 通过 / R 受阻 | 提议的替换项位于 #1057 指向对数变换部分 | 资源链接，而非模型 API | 3 | 已发布行内多项式锚点建议； #1048 涵盖若干 R 链接/图片 |
| 8. 逻辑回归 | Python 通过 / R 受阻 | 未发现新的执行缺陷 | 已移除的 pandas 文档目标需要替换为匹配正确的目标 | 1 | 保留模型语义；完成 R/链接认证 |
| 9. UFO Web 应用 | 解决方案通过；起始文件冒烟检查通过 / 无/对应项 | 真实预测/特征顺序测试在/验证设置修复后通过；未声称准确率 | 未更改的训练 notebook 中仍有警告 | 0 | #1096 和 #1100 已合并 |
| 10. 分类导论 | 解决方案通过；还使用候选修复重新运行 / R 受阻 | SMOTE 必须在原始数据拆分之后进行；旧的平衡 CSV 必须重新生成 | 这是评估顺序修正，而不只是语法修复 | 2 | #1069 已审查；组合运行中的四个 Python 解决方案均通过 |
| 11. 首批分类器 | 基线失败；候选解决方案通过 / R 受阻 | 移除已弃用参数的同时保留明确的 OvR 意图 | 已移除 `multi_class` | 3 | #1070 + #1069 的组合运行已通过；不是独立的 PR 头部提交 CI |
| 12. 更多分类器 | 解决方案通过；候选版本重新运行也通过 / R 受阻 | 继承了分类数据/评估顺序问题 | 未确认有单独的阻碍性 API 问题 | 2 | #1069；R 和源代码链接仍需认证 |
| 13. 分类应用 | 解决方案通过；原生和浏览器端 ONNX 推理均通过 / 无/对应项 | 存在相同的数据泄漏问题；推理冒烟测试不等于准确性验证 | 现有浏览器 CDN 运行时也成功加载了模型 | 0 | #1069 已审查；酱油向量在 `japanese` 两种运行时中均产生了结果 |
| 14. 可视化聚类 | 基线失败；修复后的完整解决方案通过 / R 受阻 | 将相关性计算限制为数值特征 | `corr` 混合类型；seaborn `FacetGrid(size=...)` | 3 | #1098 已合并；数值/绘图不变量检查通过 |
| 15. K-means | 基线失败；修复后的完整解决方案通过 / R 受阻 | 测试者 notebook 错误地将连续目标分类；有意不重新设计 | 位置参数 seaborn `lineplot`；文字单元格被标记为 Python | 2 | #1098 已合并；肘部法/聚类检查通过；测试者 notebook 仍需建模决策 |
| 16. NLP 导论 | 无/对应项 / 无/对应项 | 除 Python 包外，还必须安装 NLTK 资源 | 语料库/资源前置条件 | 0 | 不要将安装软件包视为安装语料库 |
| 17. NLP 任务 | 无/对应项 / 无/对应项 | 未对纯说明性示例作出针对性执行声明 | 已停用的外部语料库/资源目标 | 1 | 整理并确定资源替代项 |
| 18. 翻译 / 情感 | 基线缺少本地文本；满足前置条件后，六个解决方案单元格均通过 / 无/对应项 | 公有领域书籍 + `punkt_tab` 为必需；替代翻译服务返回了限流错误 | 已移除 `TextBlob.translate()` 在说明文字中 | 0 | #1071/#1062 已审查；依赖项审批尚未公开解决 |
| 19. 酒店评论 1 | 起始文件冒烟检查通过；解决方案因前置条件受阻 / 无/对应项 | 需要 Kaggle 数据集；完整解决方案尚未通过认证 | 除数据阻塞问题外，不对 API 作结论 | 0 | #1096 已合并；获取获准使用的数据集并重新运行 |
| 20. 酒店评论 2 | 起始文件冒烟检查通过；三个解决方案因前置条件受阻 / 无/对应项 | 源数据/需要筛选后的酒店数据；输出准确率未验证 | 除数据阻塞问题外，不对 API 作结论 | 0 | #1096 已合并；获准准备数据后执行所有阶段 |
| 21. 时间序列导论 | 基线失败；修复后的完整解决方案通过，用时 46.25 秒 / 无/对应项 | 已验证精确保留 26,304 行输入 | 大写的小时频率 | 0 | #1101 已合并；覆盖了所有辅助副本 |
| 22. ARIMA | 基线失败；完整兼容性解决方案通过，用时 581.67 秒 / 无/对应项 | 预测范围/说明文字/坐标轴问题仍需单独处理；报告的 MAPE 仅适用于本次运行 | `H` 频率、已移除的 `as_matrix` | 0 | #1101 已合并； #1072 已审查， #1065 要求修改 |
| 23. SVR | 基线失败；解决方案通过，用时 45.81 秒 / 无/对应项 | 可运行的 notebook 有意在 `x_train, y_train = None`处停止；这不是已完成解决方案的缺陷 | 已移除 `as_matrix`，小时默认值 | 0 | #1101 已合并；特征名称警告仍存在 |
| 24. Q-learning | 基线失败；两个候选解决方案均通过 / 无/对应项 | 主 notebook 用时 78.5 秒，作业用时 156.9 秒；随机运行时间和输出并非确定性保证 | 已移除 `np.float`；README 缩进问题 | 0 | #1088 已依据最终完整运行证据完成审查 |
| 25. Gym | 基线失败；候选完整解决方案通过，用时 1,207.9 秒 / 无/对应项 | 100,000 个训练回合；评估平均奖励为 190.17/100 个回合，不代表任务已解决 | Gym 迁移至 Gymnasium；reset/step/render API | 1 | #1087 已审查；整合 #1082；桌面 UI 未检查 |
| 26. 现实世界应用 | 无/对应项 / 无/对应项 | 未确认有针对性的技术缺陷 | 已停用的部署/分割资源 | 2 | 测验链接已修复；仍需整理资源 |
| 额外调试后记 | 无/对应项 / 无/对应项 | 没有定义的英文测验配对；不要编造或重复使用无关的评估 ID | 无/对应项 | 0 | 课程负责人必须决定该内容是纳入评估的课程，还是不纳入评估的后记 |
| 补充：PyTorch 基础知识 | 完整笔记本通过，耗时 18.6 秒 / N/A | 执行通过不等于完整的教学/内容认证 | 在已测试的 PyTorch 中没有阻塞性 API 问题 | 参见根目录清单 | 与 26 项经典机器学习评估分开保留 |

全部 27 个课程/后记 README 文件均包含作业/挑战/审查或知识检查标记。这项结构检查无法证明每项练习的质量或完整性。根目录导航列出 25 个编号课程和两个后记，而仓库描述的是 26 个评估课程；应澄清这种表述，不要更改作者署名或虚构评估项目。

### 应用检查

Flask 修复包含十项针对性测试，在临时数据目录中使用从实际解决方案笔记本训练的模型进行测试。测试涵盖有效的/重排后的/小数特征、精确基数、缺失的/额外的/重复的/非数值/非有限/超出范围的输入、包含边界值、从其他工作目录定位模型、缺少模型时的提示，以及非调试模式下直接启动。旧的已跟踪 pickle 文件没有被替换，也没有被宣称为可移植模型。

应用分类 ONNX 模型在 ONNX Runtime 1.32.0 下成功加载，并针对形状为 `thai` 的 float32 零向量冒烟测试输入返回了 `(1, 380)`。实际浏览器应用也成功加载了其 CDN 运行时/模型：选择酱油后得到 `japanese`，与设置特征 327 时的原生推理结果一致。未选择任何项目时显示了预期的验证消息，未捕获到推理错误。这些只是加载、/输入/输出和 UI 冒烟检查，并非准确率或所有输入组合的验证。

## 3. 问题分类

已使用 `gh issue list --state open --limit 500` 及结构化字段获取全部七个开放问题。以相关的原始基线为准，这七个问题均有效；没有将任何问题悄悄标记为过时而关闭，也没有仅仅因为存在候选 PR 就将其标记为已修复。

以下评论均为草稿，尚未发布到问题中。标签是建议，并不代表已实际应用标签。这些公开问题评论中不应包含漏洞信息。

| # | 标题 | 类别 | 复现 / 状态 | 建议操作 |
|---|---|---|---|---|
| #1084 | 作业数据集链接已失效 (诗歌数据库 / 艾米莉·狄金森) | 失效链接 / 数据前置条件 | 有效；PoetryDB 替代端点返回了 446 首诗歌记录，本地情感分析冒烟测试通过 | 链接 #1085；维护者审查后，合并时关闭/已确认 |
| #1081 | 8-强化学习/2-Gym 已过时 | 缺陷 / 依赖项 | 旧版 API 故障仍有效； #1087 候选方案可完整运行 | 合并处理 #1087/#1082；不要自动合并迁移 |
| #1063 | 7-时间序列/2-ARIMA 错误 | 内容 / 预测正确性 | 预测步数/绘图问题，与已修复的 pandas 兼容性问题无关 | 审查 #1072；优先于 #1065；在语义问题得到验证并修复前保持开放 |
| #1061 | 找不到用于 textblob 的 translate 函数 | 缺陷 / 已移除的 API | 在当前 TextBlob 版本中仍有效；建议的替代方案遭遇了速率限制 | 合并处理 #1071/#1062；依赖项决策仍需私下讨论 |
| #1059 | multi_class 教程中使用的 API 在 sklearn 1.5 中已弃用 | 缺陷 / 已移除的 API | 当前解决方案失败；显式 OvR 候选方案通过 | 审查 #1070 与 #1069；优先于 #1060 |
| #1056 | 多项式回归示例链接已过时 | 失效链接 | 有效；建议的新页面已解决问题，但其子章节不正确 | 在 #1057 上应用行内建议；这是合适的小型文档任务，且已有活跃 PR |
| #1055 | 在 train_test_split 之前应用 SMOTE 会污染评估 | 内容 / 评估正确性 | 有效；合成样本不得进入测试数据分布 | 审查 #1069，重新生成数据并审查指标；这不是适合标记为 good-first-issue 的建模更改 |

**给 #1084:** 的草稿：“感谢报告此问题。作业中的语料库链接需要替换。我检查了 #1085 中建议的 PoetryDB 端点：JSON 包含标题和诗句，保存文件后的/TextBlob 情感分析示例可以运行。请审查这个范围明确的替代方案；在作业更新合并并确认之前，此问题应保持开放。”

**给 #1081:** 的草稿：“已使用当前依赖项确认。完整的 #1087 解决方案现在可以使用 Gymnasium 运行，包括 100,000 次训练回合以及在无头环境中生成 GIF。这验证的是可执行性，而非任务已解决的得分或桌面渲染效果。请合并处理重叠的 #1082 更改，并仅在迁移经过审查和合并后关闭此问题。”

**给 #1063:** 的草稿：“已确认。 #1101 中的兼容性修复本身并未解决 README 中的预测目标和绘图语义问题。 #1072 处理了这些问题； #1065 则为三步预测增加了一个额外目标。请验证预测步数为 1 和 3 的情况，并确保 README 与解决方案保持一致后再关闭此问题。”

**给 #1061:** 的草稿：“已确认：当前 TextBlob 不再提供 translate(). #1071 提供了独立的翻译依赖项，而 #1062 会使旧调用无法执行。审查期间，实时替代服务请求遭遇速率限制，因此不能报告为已完全验证。请在关闭此问题前确定一种受支持的可选服务方案。”

**给 #1059:** 的草稿：“已在当前 scikit-learn 环境中确认。将 #1070 与 #1069 中单独进行的评估顺序修正一并应用后，四个 Python 分类解决方案均可执行。这是组合补丁的证据，并非各 PR 分支头部独立运行 CI 的结果。请审查显式的 OneVsRestClassifier 更改，而不要保留已过时的主调用。”

**给 #1056:** 的草稿：“已确认。 #1057 中建议的替代页面确实存在，但其片段指向的是对数变换，而不是多项式示例。现在的行内建议已指向实际可用的多项式回归示例章节。请应用这一针对性修正，并让生成的译文从英文重新同步。”

**给 #1055:** 的草稿：“已确认。在重采样之后再拆分会损害评估数据分布。 #1069 将重采样移至训练数据；四个 Python 解决方案笔记本与 #1070 一同使用时均可执行。请重新生成原始的、未平衡的清理后 CSV，而不要重复使用之前已平衡的产物，并在关闭此问题前审查相应的留出集指标。”

## 4. 拉取请求审查

原始清单使用了 `gh pr list --state open --limit 200`。已根据范围、分支头修订、检查、CLA、冲突、合并状态、生成的译文和创建时长审查全部 25 个现有 PR。仅在确认 PR 于检查时仍处于开放状态且分支头未变后才发布审查；对于错误的多项式锚点，实际发布了 GitHub 行内建议。/下表 CI 栏列出了 GitHub 在所捕获快照中报告的检查。CLA 或 CodeQL 检查通过并不等于笔记本执行通过。原始合并元数据显示可合并，但因需要审查而受阻；之后的列表响应有时返回

，这并不能证明冲突或审查门槛已经消失。/； `UNKNOWN`这并不能证明冲突或审查门槛已经消失。

年龄和不活跃天数是截至 2026 年 12 月 9 日的 UTC 日历日差，使用创建/和更新时间（在发布这些审查前记录）。它们不是按小时计算的经过时长，也不是自动关闭其他方面有效的修复的理由。

<!-- PR_TABLE -->

| # | 标题 | 创建时长 / 不活跃天数 | CI 快照 | 风险 | 决定 / 实际审查 |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] 修复 1-QLearning 中已移除的 np.float 和缩进错误 | 8 / 8 | 许可证/cla：成功 | 课程功能更改 | 候选方案完整测试通过；需人工审查； [评论](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] 将 2-Gym 课程从旧版 Gym 迁移到 Gymnasium | 8 / 8 | 许可证/cla：成功 | 功能迁移；学习过程具有非确定性 | 候选方案完整测试通过；合并处理 #1082；需人工审查； [评论](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] 修复 pandas 3 中的每小时数据加载问题 | 8 / 8 | 许可证/cla：成功 | 兼容性覆盖不完整 | 建议关闭；已被合并的 #1101; [评论](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | 为 NLP 情感分析作业恢复可下载的诗歌语料库 | 13 / 13 | 许可证/cla：成功 | 小型数据资源文档更改 | 端点/已检查本地情感分析；由维护者决定； [评论](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] 更新聚类 README 代码 | 19 / 19 | 许可证/cla：成功 | 工作流范围混杂；笔记本无效 | 请求更改；拆分/移除已被取代的更改； [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | 将 Gym 示例迁移到 Gymnasium | 31 / 18 | 许可证/cla：排队中 | 功能迁移存在重叠 | 与 #1087 合并处理；未执行不同的分支头； [评论](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | chore(国际化): 将译文与最新源代码更改同步 | 33 / 32 | 分析 (操作): 成功；分析 (javascript-typescript): 成功；分析 (python): 成功；许可证/cla：排队中；CodeQL：成功 | 生成的译文；超出编辑范围 | 由译文维护者审查；不自动合并； [评论](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] 修正 ARIMA 预测目标和绘图坐标轴 | 33 / 0 | 分析 (操作): 成功；分析 (javascript-typescript): 成功；分析 (python): 成功；CodeQL：成功；许可证/cla：成功 | 预测正确性 | 建议预测步数/绘图验证；需人工审查； [评论](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] 替换已移除的 TextBlob 翻译 API | 33 / 0 | 分析 (操作): 成功；分析 (javascript-typescript): 成功；分析 (python): 成功；CodeQL：成功；许可证/cla：成功 | 新服务/依赖项；运行时速率限制 | 已提出建议更改；依赖项决策待私下讨论； [评论](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] 替换已弃用的 LogisticRegression multi_class 参数 | 33 / 0 | 分析 (操作): 成功；分析 (javascript-typescript): 成功；分析 (python): 成功；CodeQL：成功；许可证/cla：成功 | 已移除的 API；保留 OvR 语义 | 组合 Python 运行测试通过；需人工审查； [评论](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] 仅在拆分训练集和测试集后应用 SMOTE | 33 / 0 | 分析 (操作): 成功；分析 (javascript-typescript): 成功；分析 (python): 成功；CodeQL：成功；许可证/cla：成功 | 评估数据泄漏 / 指标 | 组合 Python 运行测试通过；需人工/R 审查； [评论](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | 修复 ARIMA 课程输出表格和绘图 | 33 / 33 | 许可证/cla：成功 | 第四个目标不正确 | 请求更改；优先选择 #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] 修复 3-Translation-Sentiment 中的 TextBlob translate 示例 | 35 / 33 | 许可证/cla：成功 | 练习仍无法执行 | 与 #1071; [评论](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | 修复： multi_class 参数弃用错误 | 38 / 32 | 许可证/cla：成功 | 仍保留过时的主调用 | 请求更改；优先选择 #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | 修复失效的多项式回归示例链接 (#1056) | 41 / 33 | 许可证/cla：成功 | 指向了错误的子章节 | 请求更改；已发布行内替换建议； [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | 许可证/cla：排队中 | 未整合且无关的根目录项目 | 建议关闭或另行提交范围明确的方案； [评论](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | 通过恢复有效 JSON 结构修复空笔记本 (#1010) | 62 / 33 | 许可证/cla：排队中 | 有效解决方案取代了学习者练习 | 建议关闭；已被取代 #1096; [评论](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] 修复 R 解决方案笔记本中的图片路径和链接 | 63 / 33 | 许可证/cla：成功 | R 源文件中的文档链接 | 建议变基；无法渲染 R； [评论](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | 将 STAT 501 多项式回归示例链接指向当前页面 | 72 / 33 | 许可证/cla：成功 | 生成的译文；子章节错误 | 请求更改；合并处理英文修复； [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] 替换已失效的 Microsoft Responsible AI 链接 | 72 / 26 | 许可证/cla：成功 | 简单的资源链接更改 | 受保护的自动合并被拒绝；由维护者决定； [评论](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | 修复已弃用的 pandas as_matrix 用法 | 88 / 33 | 许可证/cla：成功 | 部分/重复的辅助函数更改 | 建议关闭；已被取代 #1101; [评论](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] 在 README 中添加 GitHub Codespaces 快速入门和课程路线图 | 88 / 33 | 许可证/CLA：成功 | 大量设置工作/路线图补充 | 建议拆分/需求澄清；负责人审查； [评论](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | 修复(文档)：更新 2-Regression tools notebook 中的文本格式 | 90 / 33 | 许可证/CLA：排队中 | 用完整示例替换入门内容 | 建议关闭；已被取代 #1096; [评论](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | 将 as_matrix() 替换为 to_numpy() 用于数组 | 121 / 33 | 许可证/CLA：成功 | 重复的集中式辅助函数变更 | 建议关闭；已被取代 #1101; [评论](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | 将 as_matrix() 替换为 to_numpy() 以保持兼容性 | 121 / 33 | 许可证/CLA：成功 | 仅有一个本地辅助函数 | 建议关闭；已被取代 #1101; [评论](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### 合并操作

唯一一次合并尝试受到保护 `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`，在确认其范围有限且替代目标明确后进行。GitHub 拒绝了该操作，因为此仓库未启用自动合并。之后没有立即合并、改用其他合并 API、强制推送或绕过保护规则。

本次会话没有自动合并主版本迁移、工作流变更、生成的翻译 PR 或实质性的建模变更。GitHub 后来报告新建的修复 PR 已合并；下文列出其当前状态，但不会将这些外部合并操作归因于本次审查。

## 5. 安全发现与局限

敏感的扫描器记录和适用性研究均保存在私有会话资料中。没有在公开 issue 中披露漏洞详情。面向 MSRC 的私有分诊草稿 <strong>并非</strong> 已提交的安全公告，也没有声称扫描器发现已被验证为可利用漏洞。

基线中有 **26 个未解决的 Dependabot 警报** (3 个严重、8 个高危、13 个中危、2 个低危), **60 个未解决的代码扫描警报** (43 个高危、17 个中危)，且捕获的 API 响应中没有返回秘密扫描警报记录。不同扫描器的计数可能重叠，不应相加后当作可利用漏洞的去重数量。秘密扫描响应为空，并不能证明历史记录中不存在秘密。

| 严重程度 | 领域 | 发现 / 证据状态 | 修复或后续操作 | PR |
|---|---|---|---|---|
| 严重 / 高危 / 中危 / 低危，扫描器指定 | 依赖项警报 | 基线中有 26 个警报；尚未确认整个仓库是否受影响或是否已全部关闭 | 重新扫描已合并的依赖图；私下分诊剩余的特定清单警报 | #1102 替换的是测验依赖图，并非仓库中的所有依赖项 |
| 高危 / 中危，扫描器指定 | 代码扫描 | 基线中有 60 个警报；其中 57 个涉及生成的 R HTML/供应商内容 | 使用受支持的 R 工具链重新生成并扫描；私下评估其余第一方记录 | 不进行一概驳回，也不手动修补压缩库 |
| 依赖审计发现，不是漏洞利用声明 | 测验 npm 依赖图 | 原始审计：41 个发现；新锁定的依赖图：报告为零 | 干净安装、构建、lint、针对性测试和完整浏览器检查均通过 | #1102 |
| 低危加固 | 现有工作流令牌权限范围 | 锁定/SLSA 构建缺少明确的最小权限范围 | issue-lock 作业仅限写入 issue；构建默认权限改为只读；保留现有来源证明权限范围 | #1103 |
| 低危正确性问题 / 完整性 | 来源证明工作流输出 | 哈希步骤输出的键与作业输出使用方所需的键不同 | 连接输出的 `digests` 键并验证实际文件哈希 | #1103；实际发布对象仍需作出决定 |
| 加固措施；未确认存在远程漏洞利用 | 本地 Flask 教程 | 输入/设置/调试行为不稳定；观察到的仅是加载受信任的本地模型 | 指定有限/范围检查特征、明确错误、确定性模型路径以及非调试启动 | #1100 |
| 适用性未确认 | 仅用于可选验证的依赖项 | 历史公告中的开放范围产生了额外标记；未确认后续版本存在恶意行为 | 已移除该依赖项，且未屏蔽公告；恢复后的环境审计报告为零；保留私下跟进事项 | 本次审查没有因此实验而新增依赖项 |
| 未验证 | 根目录 PDF 工具 | 通过已配置和直接访问的注册表尝试执行根目录 npm audit 均失败，报错为“must provide string spec” | 修复/单独复现审计/工具依赖图；不能视为审计通过 | 维护者后续跟进 |

检查的五个现有工作流均已使用提交 SHA 引用 action。有限范围的源码审查未发现 `pull_request_target` 使用或直接将不受信任的事件表达式插入 shell 命令。这并不代表对未来工作流变更或第三方 action 内部实现作出了全面保证。

最终隔离环境 `pip-audit` 报告已知漏洞为零 <strong>这是在移除仅用于可选验证的依赖项之后</strong>. 这不能证明先前的执行是安全的，不能确立构件来源，也不能审计所有可能的学习者安装环境，更不能替代 GitHub 警报分诊。在继续处理不受信任的依赖项之前，请重新创建一次性验证环境。

### 安全审查摘要格式

下方确认的加固观察为低危；这不是新近证实的可利用漏洞。仅由扫描器记录的发现与此源码级观察分开列出。

| # | 严重程度 | 文件 | 行号 | 漏洞 | 置信度 |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ 低危 | `.github/workflows/lock.yml` | 10-11，已修复权限范围 | 缺少明确的最小令牌权限范围；现已修正 | 10/配置观察为 10 |

维护者在审查期间选择了“修复所有问题”。上述权限范围明确的修复已实施；尚未解决的扫描器适用性、R 重新生成和环境资格确认事项仍明确保持未完成，而没有被说成已修复的漏洞。

## 6. 已创建修复 PR

每项修复使用单独的分支/主题，并保留仓库完整的翻译 PR 模板及 N/A 上下文。位于 `quiz-app/src/assets/translations/en.json` 下的英语测验源文件不是生成的根目录翻译文件。未编辑非英语测验源文件。

下方状态是当前快照，并非对未来状态的承诺。完整证据和剩余局限见各 PR 正文；应更新报告，而不是默默将仓库之后发生的所有变更都视为本次审查的一部分。

<!-- FIX_PR_TABLE -->

| PR | 主题 | 当前状态 | 验证 |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | 恢复四个有效的空白入门 notebook | 已合并 | 四个 nbformat/链接/nbconvert 冒烟测试 |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | 为英文 README 中的 26 组测验添加链接 | 已合并 | 52 个在线标题/ID；精确的仅内容允许列表 |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | 使聚类代码兼容 pandas/和 seaborn | 已合并 | 两份完整解答及绘图/聚类不变量 |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | 修复英语 R 源文件中的旧测验链接 | 已合并 | 14 个文件 / 22 处替换；11 个在线端点标题 |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask 预测输入和本地设置 | 已合并 | 10 项实际模型回归测试 |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | 时间序列辅助函数/加载器兼容性 | 已合并 | 五个辅助函数、三项针对性测试、三份完整解答 |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | 测验 Vue/运行时/构建对齐 | 已合并 | 干净安装、审计、测试/lint/构建和完整 DOM 检查 |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | 工作流权限范围和来源证明输出 | 已合并 | 实际 Bash 哈希管道和 YAML/固定版本不变量 |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | 入门英语测验准确性 | 已合并 | 仅四处字符串；测验完整性/lint/构建 |

关键结果检查：

- 四个零字节入门文件已变为有效的空白格式 4 notebook。四个文件均通过 nbformat 和 nbconvert 冒烟测试；练习中没有复制已完成的解答或外部数据集。
- 评估的 52 个英文 README 测验端点均返回 HTTP 200 **且包含预期的测验 H1 标题**, 而不只是 SPA 回退页面。R 源文件的后续修复在 14 个文件中修正了 22 处替换，并检查了 11 个不同的端点标题；这并不表示已执行 R 代码。
- 修复数值相关性、现代 seaborn 兼容性和单元格类型问题后，两份聚类解答均成功运行。检查了 10 个不递增的肘部值以及完整的三簇分配。
- 所有五个时间序列加载器/辅助函数均保留了精确的小时值和张量不变量，包括多个预测期。三份完整解答均通过；现有特征名称/协方差/警告过滤器的限制记录在 #1101.
- 最终测验生产环境 DOM 检查完成了全部 52 个英文测验、156 次正确答案点击、52 次错误答案反馈检查、七种语言各一个测验、路由重置、法语区域设置直接初始化、继承键区域设置回退以及未知路由渲染。子目录部署也正确显示了法语内容，并使用正确的路由器/资源基路径。
- 之后对测验准确性所作的四处字符串修正通过了完整性测试、lint 和构建。不得将此前的 52 个测验浏览器检查误称为在后续措辞修改之后运行。

## 7. 需要人工维护者决定和跟进的事项

本次审查没有悄悄关闭 issue、删除其他贡献者的分支、变更作者身份/或许可，也没有手动编辑生成的翻译。剩余事项属于真实的验证/和责任归属限制，而不是断言缺少的前置条件必然是代码缺陷。

下一轮资格确认应使用一份在已审查修复合并后的统一修订版本。不要把不同分支、环境、数据集和执行策略下的运行结果相加，得出新的全绿总分。

| 决定 / 事项 | 所需结果 |
|---|---|
| 分类建模 | 审查 #1069/#与 1070 一并审查，重新生成类别不平衡的源 CSV，重新运行 Python 和 R，并评估留出集指标 |
| ARIMA 语义 | 审查 #在 1072 之后 #测试 1101 中的预测期 1/和 3 及其绘图；达成一致后再关闭错误的额外目标替代方案 |
| 强化学习迁移 | 整合 #1087/#1082，检查桌面端渲染，记录学习表现的非确定性；另行考虑 #1088 |
| 翻译练习 | 在私下审查依赖项并处理速率限制后，选择受支持的可选服务/依赖项；整合 #1071/#1062 |
| R 工具链 | 提供 R 4.x、CRAN 软件包和 R Jupyter 内核；执行九个 R notebook 并渲染全部九个 Rmd 源文件 |
| 生成的 R HTML | 重新生成并扫描；私下保留扫描器适用性证据 |
| 酒店数据集 | 依据其使用条款获取数据，生成所需的筛选文件，然后执行酒店评论分析的所有阶段 |
| 缺失的内部/资源链接 | 审查 #1048，应用 #1057 的行内更正，并整理附录所列的其余外部资源 |
| 评估结构 | 决定是否将调试纳入评估；协调 25 个编号课程加后记与 26 项评估的展示方式；有意同步本地化测验源文件 |
| 发布/PDF 工具 | 用真实构件替换 SLSA 占位对象，或移除未使用的模板；复现根目录 PDF 构建/审计后再声称其受支持 |
| 合并策略 | 维持当前的禁用设置，或通过仓库的常规策略明确启用自动合并；绝不绕过策略 |
| 内容完整性 | 完成独立的图表/说明文字/编写者/Python/R 可用性审查；结构标记扫描和执行并不能证明每条说明都准确 |

### 建议的 CI；尚未实施或合并

提议单独创建一个 PR/每周资格确认工作流，放在 `pull_request` 并按每周计划运行，默认权限只读、action 固定到 SHA、并发受限/并设置超时和失败证据上传。该工作流应运行测验的干净安装/测试/lint/构建和生成资源检查、链接检查、通过 nbconvert 执行已完成的 Python 解答，以及 R notebook/和配置了 R 4.x 的作业中的 Rmd。

将入门占位内容与已完成的解答分别分类。明确说明外部数据集要求，并使用获准缓存的测试数据或专门启用数据的作业；绝不要通过跳过失败代码单元、全局屏蔽警告或悄悄改用其他数据集来制造全绿结果。不要在 fork PR 执行时使用凭据和受限数据集。此总括工作流仅为提案； #1103 修改的是两个现有工作流，而不是这个拟议的新门禁。

## 证据和依赖项附录

机器可读证据保存在私有会话资料中：基线清单、全部 51 项 notebook 结果/计时/日志、提取的链接结果、最终浏览器结果、候选 PR 运行结果、工作流哈希检查、依赖项版本/过时结果和已发布的审查 ID。原始安全警报 JSON、私有安全公告备注和下载的语料数据均 <strong>未</strong> 随本报告提交。

以下生成的部分仅公开非敏感的执行/依赖项/链接证据。受阻或失败的检查会有意保留，而不是替换成看似成功的摘要。

<!-- GENERATED_EVIDENCE -->

### A. 依赖项清单和版本决定

下列 Python 导入项在适用时映射到相应发行包。标准库模块和仓库本地模块分别列出；基于词法的导入清单无法发现所有可能动态加载的依赖项。已安装版本描述的是隔离审查环境，并非提交的通用锁文件。

机器可读的 [依赖项清单](../../REVIEW_DEPENDENCIES.json) 包含按源文件划分的导入项/R 软件包映射、两个 npm 锁文件中的所有条目 (不含注册表凭据的/URL)、直接清单、requirements 文件和隔离验证环境。锁文件的 SHA-256 值将该清单与所检查的文件绑定。

| 已导入的根模块 | 发行包 / 已安装版本 | 源文件 |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Python 标准库 | 1 |
| `collections` | Python 标准库 | 5 |
| `common` | 仓库本地模块 | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Python 标准库 | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Python 标准库 | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Python 标准库 | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Python 标准库 | 2 |
| `random` | Python 标准库 | 8 |
| `rlboard` | 仓库本地模块 | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Python 标准库 | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Python 标准库 | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Python 标准库 | 4 |
| `zipfile` | Python 标准库 | 4 |

在范围内找到的唯一受版本控制的 Python requirements 文件是 `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`，且所有依赖均未固定版本。其他课程依赖说明中的/导入语句，而非完整的共享锁定文件。

**R 直接依赖包清单:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`。未使用 R 验证版本/是否过时；这些元包安装的传递依赖在此处未单独固定版本。

| npm 清单 | 直接依赖 | 声明的版本范围 |
|---|---|---|
| `package.json` (开发依赖) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (依赖) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (依赖) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (依赖) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (开发依赖) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (开发依赖) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (开发依赖) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (开发依赖) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (开发依赖) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (开发依赖) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (开发依赖) | `vue-eslint-parser` | `^10.0.0` |

已对根目录和测验锁定文件进行清点。根目录 PDF 清单声明了 docsify-to-pdf 0.0.5；注册表也报告 0.0.5 是最新版本，但这并不能证明其传递依赖关系或 PDF 执行是安全的。其审计失败仍未解决。

| npm outdated 报告的测验依赖 | 当前版本 | 期望版本 | 注册表最新版本 |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/未采用 compiler 3.6 RC 和 Vue I18n 12 alpha。Router 5 和 ESLint 10 是其他候选的主版本升级，并未被悄然升级，也未被宣称已通过 Router 4 / 和 ESLint 9 验证。所有现有声明的版本范围均得到满足。报告为过时的已安装 Python 包只有 mpmath 1.3.0（相较于 1.4.1）；已安装的 SymPy 要求 `mpmath>=1.1.0,<1.4`，因此盲目升级会违反该约束。

**已弃用/复现的已移除接口:** sklearn `multi_class`；pandas 小时频率 `H` 和 `as_matrix`；NumPy `np.float`；混合类型 `corr`；seaborn `FacetGrid(size=...)` 和位置参数 `lineplot`；TextBlob `translate`；旧版 Gym 的 reset/、step/和 render 契约。经检查的英文时间序列源代码中不存在 `mean_squared_error(squared=...)` 调用，因此没有进行推测性替换。

**浏览器/CDN 依赖:** 运行时观察到 Docsify 4.13.1。cuisine HTML 引用了 ONNX Runtime Web 1.9.0。实际浏览器应用加载了该运行时/模型，拒绝空选择，并返回了 japanese，与原生 ONNX 推理结果一致。这些冒烟测试不能证明所有组合、准确性、CDN 完整性或对未来浏览器版本的支持。

### B. 原始笔记本执行记录

这些是原始基线结果，并非独立修复后的更新总数。耗时是每个笔记本进程的测量值，不能相加作为总墙钟时间。

| 笔记本 | 基线结果 | 秒 |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | 失败 | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | 因 R 不可用而受阻 | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | 通过 | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | 通过 | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | 因 R 不可用而受阻 | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | 通过 | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | 通过 | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | 因 R 不可用而受阻 | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | 通过 | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | 通过 | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | 因 R 不可用而受阻 | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | 通过 | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | 失败 | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | 通过 | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | 通过 | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | 因 R 不可用而受阻 | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | 通过 | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | 通过 | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | 因 R 不可用而受阻 | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | 失败 | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | 通过 | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | 因 R 不可用而受阻 | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | 通过 | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | 通过 | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | 通过 | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | 通过 | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | 因 R 不可用而受阻 | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | 失败 | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | 通过 | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | 因 R 不可用而受阻 | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | 失败 | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | 失败 | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | 失败 | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | 失败 | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | 失败 | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | 失败 | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | 失败 | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | 失败 | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | 失败 | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | 失败 | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | 通过 | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | 失败 | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | 通过 | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | 失败 | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | 失败 | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | 失败 | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | 失败 | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | 失败 | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | 失败 | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | 失败 | 41.7 |
| `PyTorch_Fundamentals.ipynb` | 通过 | 18.6 |

还对九个 Rmd 源文件进行了清点，但没有渲染。原始错误、警告和执行副本仍为私有内容。一些原始笔记本会在内部抑制警告，因此警告捕获并不全面。/Windows Jupyter 事件循环通知和非致命模型警告没有被重新标记为已成功解决弃用问题。

### C. 返回 404 的外部目标/基线时为 410

HTTP 状态只是一个快照，不能证明目标永久退役。URL 以代码形式显示，避免本证据附录将已知失效的目标呈现为推荐学习链接。11 个已退役的 R 测验目标已在 #1099 中替换；其余基线目标仍需整理/并重新验证。

| 状态 | 原始目标 |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

四个缺失的内部引用中，有两个是回归测试 R notebook 的图像路径 (`../images/slope.png`, `../images/calculation.png`) 以及缺失的 `https://` 在 R notebook 和 Rmd 中的 janitor URL 上。 #1048 涵盖了这些路径以及此前课程中的相关路径；它并未被视为已经合并。

### D. 可复现的命令系列及其限制

保留的会话脚本记录了确切的参数和一次性副本的准备过程。以下是命令系列，并不表示每个可选调用都已通过。

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

上面的测验命令在新图结构上通过；生产资源测试通过了两次。文档中说明的 `/ml-test/` 基础路径构建和浏览器路由也通过了。旧的、冻结的 PR-1089 代理测试框架并非对 Vite 的通用测试，也没有声称它通过了新应用的测试。

候选项分类/强化学习执行使用了一次性副本。为避免更改共享验证环境，排除了安装命令；混合安装/导入单元保留了其导入语句。训练循环未缩短。最初因跳过导入而导致的 Gym 失败以及短预算下的 Q-learning 超时，是已修正的测试框架预算问题/；最终完整运行的结果另行记录，并未被抹去。

情感分析解决方案后来在准备本地公有领域的 Project Gutenberg 第 1342 号书籍并安装 NLTK `punkt_tab` 资源后，通过了全部六个单元。该本地测试样本未提交，与成功的外部翻译服务请求不同；后者受到了速率限制。

根目录的 npm audit 失败；R 渲染/内核运行、容器构建、完整的酒店评论解决方案以及修复后统一进行的全内容重跑仍未完成。这些缺漏意味着不能笼统地声称所有项目都已通过，或所有安全问题都已修复。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->