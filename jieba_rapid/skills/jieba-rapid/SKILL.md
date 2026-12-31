---
name: jieba-rapid
version: 0.0.8
display_name: jieba-rapid中文文本处理加速
display_name_en: jieba-rapid Chinese Text Processing
description: jieba-rapid包的使用手册。进行中文分词、全模式与搜索引擎模式、词性标注、未登录词识别、关键词与特征词抽取、自定义词典与用户词典、停用词与自定义IDF、并行批量分词、默认并发配置、本地ONNX词法分析与命令行调用时，应先阅读本文件。用户提到jieba-rapid、jieba_rapid、中文分词、搜索引擎模式、词性标注、TF-IDF、TextRank、cut_parallel、并行分词、用户词典、停用词或本地ONNX词法分析时使用。
description_zh: jieba-rapid包的使用手册。覆盖完整公开接口、分词与词性标注、关键词与特征词抽取、自定义词典、并行与批量调用、默认并发阈值、本地ONNX词法分析、命令行与常见问题。
description_en: Manual for jieba-rapid, a Rust-rewritten implementation compatible with jieba 0.42.1. Covers tokenization modes, POS tagging, TF-IDF and TextRank keyword extraction, dictionaries, parallel batch processing, local ONNX lexical analysis, CLI and troubleshooting.
---

# jieba-rapid使用手册

`jieba-rapid`保留jieba 0.42.1的公开模块、函数、方法与默认行为，导入名为`jieba_rapid`。核心的分词、前缀词典、DAG与动态规划、未登录词识别、词性标注、TF-IDF与TextRank关键词抽取由Rust实现，Python层负责接口兼容、自定义分词器回退与可选集成。

本文件用于确认任务入口、默认参数、最小可运行示例与结果读取方式。细则按需查阅以下参考文档：

| 文件 | 内容 |
|---|---|
| `references/api.md` | 顶层入口、Tokenizer、posseg、finalseg的签名、默认值、返回结构与属性 |
| `references/analysis.md` | TF-IDF与TextRank关键词及特征词抽取、停用词、自定义IDF、可选Whoosh集成 |
| `references/parallel.md` | 默认分词内部并发、批量接口cut_parallel、自动线程阈值、进度条与命令行 |
| `references/pitfalls.md` | 安装、版本、随包skill同步、并发边界、接口差异与常见故障 |

## 任务类型与入口

| 目标 | 入口 |
|---|---|
| 精确模式分词 | `jieba_rapid.lcut(text)`或`jieba_rapid.cut(text)` |
| 全模式分词 | `jieba_rapid.lcut(text, cut_all=True)` |
| 搜索引擎模式 | `jieba_rapid.lcut_for_search(text)`或`tokenize(text, mode="search")` |
| 带字符起止位置的词元 | `jieba_rapid.tokenize(text, mode="default", HMM=True)` |
| 禁用未登录词识别 | 传入`HMM=False` |
| 词性标注 | `jieba_rapid.posseg.cut(text)`或`posseg.lcut(text)` |
| 单独调用未登录词识别 | `jieba_rapid.finalseg.cut(text)` |
| 关键词与特征词抽取 | `jieba_rapid.analyse.extract_tags(text)`与`jieba_rapid.analyse.textrank(text)` |
| 自定义词典与词频 | `Tokenizer.load_userdict`、`add_word`、`del_word`、`suggest_freq` |
| 静态词典 | `Tokenizer(dictionary=path)`或`set_dictionary(path)` |
| 批量文本并发 | `jieba_rapid.cut_parallel(docs, threads="auto")` |
| 调整默认分词并发 | `set_parallel(enabled=True, threads="auto")`与`parallel=False` |
| 本地ONNX词法分析 | `enable_paddle()`后传入`use_paddle=True` |
| 检索分词集成 | `analyse.ChineseAnalyzer`，需要另行安装`whoosh` |
| 命令行 | `jieba-rapid`或`python -m jieba_rapid` |

`jieba_rapid.analyse`只提供关键词与特征词抽取，没有独立摘要生成方法。需要摘要时由调用方基于关键词、TextRank排序结果或外部摘要模型自行组织，接口边界与jieba 0.42.1保持一致。

## 安装与版本核对

```bash
pip install jieba-rapid
```

安装名为`jieba-rapid`，导入名为`jieba_rapid`。Windows x64稳定ABI轮子标签为`cp38-abi3-win_amd64`，从Python 3.8起兼容后续新版解释器。运行时不依赖第三方Python库。本地ONNX词法分析需要可选依赖：

```bash
pip install "jieba-rapid[lac]"
```

版本核对：

```python
import sys
import jieba_rapid

print(jieba_rapid.__version__, jieba_rapid.__file__, sys.executable)
```

从源码目录运行时，将仓库根目录加入`PYTHONPATH`，不要只加入`jieba_rapid`子目录。安装后确认`jieba_rapid.__file__`位于站点包目录，避免源码与已安装版本混用。升级后必须开启新进程复验，同一进程中的模块缓存不会自动重新导入。

### 随包skill同步

本skill随wheel分发，位于包的`skills/jieba-rapid`目录，包含本文件与`references/`下四份参考文档。执行`import jieba_rapid`时，包按`jieba_rapid.__version__`将skill同步到用户主目录下的`.agents/skills/jieba-rapid`。目标目录版本相同时跳过覆盖，包版本变化时逐文件覆盖，用户自行添加的附件不会被删除。设置环境变量`JIEBA_RAPID_NO_SKILL=1`可关闭同步。修改skill但未提升包版本时，可显式刷新：

```python
import jieba_rapid
jieba_rapid._skill_install.install(jieba_rapid.__version__, force=True)
```

同步失败不会影响分词、词性标注与关键词抽取，也不会改变顶层模块的公开接口。使用环境变量关闭同步后需要手动复制skill目录或直接调用`install`并显式传入目标根目录。

## 最小示例

### 基础分词

```python
import jieba_rapid as jieba

text = "我来到北京清华大学"
print(jieba.lcut(text))
print(jieba.lcut(text, cut_all=True))
print(jieba.lcut_for_search(text))
print(list(jieba.tokenize(text)))
```

结果说明：

1. 精确模式默认开启HMM与内部并发；小文本自动走串行，输出与串行完全一致。
2. `cut`返回生成器，需要列表时用`lcut`或`list(cut(...))`。生成器只能消费一次。
3. `tokenize`的起止位置是原字符串上的左闭右开索引，切出的词元按原顺序拼接后还原原字符串。
4. 字节输入按UTF-8优先解码，失败时回退GBK并忽略无法解码的字节。`tokenize`只接受`str`，传入字节会抛出`ValueError`。

### 词性标注

```python
import jieba_rapid.posseg as pseg

for item in pseg.cut("我爱北京天安门"):
    print(item.word, item.flag)

print(pseg.lcut("人工智能推动产业升级", HMM=False))
```

`posseg.cut`返回`pair`对象，包含`word`与`flag`属性，可以按二元组解包。`pseg.dt.tokenizer`默认指向`jieba_rapid.dt`，用户词典中添加的词性会同步到默认词性分词器。

### 关键词与特征词抽取

```python
import jieba_rapid.analyse as analyse

text = "人工智能推动产业升级，人工智能技术应用于医疗影像。机器学习是人工智能的重要分支。"
print(analyse.extract_tags(text, topK=5, withWeight=True))
print(analyse.extract_tags(text, topK=5, allowPOS=("n", "vn", "v", "ns"), withFlag=True))
print(analyse.textrank(text, topK=5, withWeight=True))
print(analyse.textrank(text, topK=5, allowPOS=("n", "vn", "v", "ns"), withFlag=True))
```

`extract_tags`使用TF-IDF，默认`topK=20`、`withWeight=False`、`allowPOS=()`、`withFlag=False`。`textrank`默认`allowPOS=("ns", "n", "vn", "v")`、`topK=20`。`withFlag=True`只在`allowPOS`非空时返回带词性的结果，不是所有调用都会返回`pair`对象。

### 自定义词典

```python
import io
import jieba_rapid as jieba

tokenizer = jieba.Tokenizer()
tokenizer.load_userdict(io.BytesIO("量子计算 50 n\n".encode("utf-8")))
print(tokenizer.lcut("量子计算", HMM=False))
```

`load_userdict`支持文件路径、字节流与文本流，编码为UTF-8，行首BOM会被去除。每行格式为`词语 [词频] [词性]`，词频与词性均可省略。省略词频时自动估算，省略词性时只更新词频。

### 命令行

```bash
jieba-rapid input.txt
python -m jieba_rapid -d "|" -n input.txt
python -m jieba_rapid -p : input.txt
echo "我来到北京清华大学" | jieba-rapid
```

命令行参数与jieba保持一致，支持分隔符`-d`、词性模式`-p`、词典`-D`、用户词典`-u`、全模式`-a`、关闭HMM的`-n`、静默模式`-q`与版本`-V`。未指定文件名时从标准输入逐行读取。

## 分词模式与搜索引擎模式剪枝

| 模式 | 调用 | 行为 |
|---|---|---|
| 精确模式 | `lcut(text, cut_all=False, HMM=True)` | 按DAG与动态规划求最优切分，连续单字片段交给未登录词识别 |
| 精确模式关闭HMM | `lcut(text, HMM=False)` | 只使用词典与动态规划，不合并连续单字 |
| 全模式 | `lcut(text, cut_all=True)` | 列出所有可能成词的结果，允许重叠 |
| 搜索引擎模式 | `lcut_for_search(text, HMM=True)` | 先精确分词，再对长词输出命中的二元与三元子词，最后输出主词 |
| 词元位置 | `tokenize(text, mode="search")` | 与搜索引擎模式相同，并返回每个词元的起止位置 |

搜索引擎模式对每个主词`w`先枚举长度2的子词，再枚举长度3的子词，最后输出`w`本身。Rust实现对短词做等价剪枝：

- `len(w) <= 2`时直接输出主词，不建立偏移表，也不查询子词词典，因为不存在长度2或长度3的真子词。
- `len(w) == 3`时只枚举二元子词，跳过三元子词循环，因为三元组合就是主词本身，末尾仍会完整输出。
- `len(w) > 3`时才枚举二元子词与三元子词。

剪枝只省略必然无法命中的枚举，不改变输出顺序、词典查询规则、词元边界与重叠词结果。测试覆盖短词、长词、中英文混合、数字、标点与不同HMM开关，并与逐项枚举结果逐词比较。修改分词核心时可复用同一组样本回归，不要因为输出看起来相同就跳过比对。

## 并发入口选择

### 单条与多条文本的默认分词

默认`lcut`、`cut`、`lcut_for_search`、`cut_for_search`在长文本上自动按顶层中文文本块拆分并发，默认不显示进度条，线程数为`auto`。小文本保持串行，避免创建线程的开销。

```python
import jieba_rapid as jieba

print(jieba.lcut("长文本自动并发"))
jieba.set_parallel(True, threads="auto")
print(jieba.get_parallel_config())
print(jieba.lcut("本次调用禁用内部并发", parallel=False))
```

- `set_parallel(enabled, threads)`设置全局默认值。`enabled`必须是布尔值，`threads`支持`"auto"`或正整数。
- `lcut`、`cut`、`lcut_for_search`、`cut_for_search`新增可选参数`parallel`与`threads`。`parallel=None`沿用全局配置，`False`强制串行，`True`按线程配置执行。
- 文本中顶层文本块少于2个时无法在不改变切分边界的前提下并行，自动模式直接串行。
- 单文本自动并发的阈值为：低于393,216字节保持串行；393,216字节至1,572,864字节最多使用4个线程；1,572,864字节及以上最多使用8个线程。实际线程数还受顶层文本块数量限制。
- 显式传入正整数`threads`会跳过自动阈值，实际线程数仍受任务块数量限制。

### 批量并发接口

需要同时处理多篇文档时优先使用`cut_parallel`或别名`lcut_parallel`。接口在Rust工作线程中并行处理每个元素，返回顺序与输入一致，等价于逐篇调用`model.lcut`。

```python
import jieba_rapid as jieba

docs = ["我来到北京清华大学", "他来到了网易杭研大厦"]
print(jieba.cut_parallel(docs, threads="auto", progress=False))
print(jieba.cut_parallel(docs, model=jieba.dt, threads=4, HMM=False, progress=False))
```

- `sentences`支持列表、元组、生成器等可迭代对象，元素为`str`或`bytes`，也支持单独传入一条文本；空输入返回空列表。
- `model`支持`Tokenizer`实例、词典路径、实现`lcut`的自定义分词器或`None`。`None`使用默认分词器`dt`。
- `threads`支持`"auto"`或正整数。`auto`规则为：总字节数低于32,768时串行；32,768至1,000,000字节最多4个线程；达到1,000,000字节且任务数不少于逻辑核心数的2倍时使用至多2倍逻辑核心数，上限64；其余情况使用可用逻辑核心数。实际线程数受任务数限制。
- `progress`默认为`True`，在标准错误输出显示Rust原生进度条，刷新间隔50毫秒；传入`False`关闭。进度条不依赖第三方库。
- 默认分词器走Rust核心批量路径。自定义分词器或覆盖`cut`、`lcut`的分词器走线程池兼容路径，结果仍与逐篇调用一致。

`enable_parallel`与`disable_parallel`保留jieba旧接口。Windows平台调用`enable_parallel`会抛出`NotImplementedError`；可移植的批量并发应使用`cut_parallel`。`disable_parallel`会关闭进程池并把`cut`、`cut_for_search`恢复为默认分词器的方法。

## 本地ONNX词法分析

`enable_paddle`沿用原接口名称，实际启用内置的本地ONNX词法分析模型，不依赖PaddlePaddle。调用前需要安装可选依赖`onnxruntime`与`numpy`。缺少依赖、模型加载失败或导入异常时，函数直接返回，不改变启用状态，后续`use_paddle=True`自动回退到内置分词与词性标注引擎。

```python
import jieba_rapid as jieba
import jieba_rapid.posseg as posseg

jieba.enable_paddle()
print(jieba.lcut("张三在北京市工作", use_paddle=True))
print([(item.word, item.flag) for item in posseg.lcut("张三在北京市工作", use_paddle=True)])
```

启用成功后`jieba_rapid.check_paddle_install["is_paddle_installed"]`为`True`。模型只覆盖其词表与训练领域，未登录词、领域术语、网络用语及空白文本上不要假设与内置引擎逐词一致。需要与该模型对照时使用相同输入与相同开关，并记录版本。

## 常用参数与选择原则

| 需求 | 参数或接口 | 选择原则 |
|---|---|---|
| 歧义词与未登录词 | `HMM=True` | 默认开启。只要词典切分、关闭未登录词识别时改传`HMM=False` |
| 全模式 | `cut_all=True` | 只用于需要重叠候选的索引或词典分析，不应直接作为精确分词结果 |
| 搜索子词 | `lcut_for_search`或`tokenize(mode="search")` | 需要字符位置时用`tokenize` |
| 静默运行 | 默认日志级别为`WARNING` | 初始化不输出加载日志。需要更详细日志时用`setLogLevel` |
| 关闭默认并发 | `parallel=False`或`set_parallel(False)` | 单条小文本无需手动关闭，自动模式已按阈值串行 |
| 批量并发 | `cut_parallel` | 多篇文本入口，可传入模型、线程数与进度开关 |
| 关键词抽取 | `analyse.extract_tags` | TF-IDF，适合单篇关键词与词汇权重排序 |
| 共现与图排序 | `analyse.textrank` | TextRank，默认只保留名词、动名词、动词与地名等词性 |
| 受控词性词表 | `allowPOS` | 非空时启用词性过滤，`withFlag=True`可保留词性对象 |
| 自定义词典 | `load_userdict`或`add_word` | 运行期增删词会影响共享分词器状态，测试后清理 |
| 检索集成 | `ChineseAnalyzer` | 需要额外安装`whoosh`，未安装时`analyse.ChineseAnalyzer`不可用 |

## 兼容范围与边界

- 分词：`Tokenizer.cut`、`lcut`、`cut_for_search`、`lcut_for_search`、`tokenize`。
- 词典：`add_word`、`del_word`、`suggest_freq`、`load_userdict`、`set_dictionary`、`gen_pfdict`、`get_dict_file`、`FREQ`、`total`、`initialized`、`user_word_tag_tab`。
- 词性：`posseg.cut`、`lcut`、`POSTokenizer`、`pair`、`word_tag_tab`、`load_word_tag`、`initialize`。
- 未登录词：`finalseg.cut`、`viterbi`、`add_force_split`、`Force_Split_Words`、`load_model`与模型参数属性。
- 抽取：`analyse.extract_tags`、`textrank`、`set_idf_path`、`set_stop_words`、`TFIDF`、`TextRank`、`IDFLoader`、`KeywordExtractor`、`UndirectWeightedGraph`。没有摘要生成方法与摘要类。
- 并发：`enable_parallel`、`disable_parallel`、`cut_parallel`、`lcut_parallel`、`set_parallel`、`get_parallel_config`。
- 可选扩展：`enable_paddle`与本地ONNX词法分析、`ChineseAnalyzer`与Whoosh集成。
- 命令行：与jieba一致的参数、默认分隔符、词性模式、静默模式、标准输入输出与版本输出行为。
- 默认初始化与分词不向标准错误输出加载日志，日志器默认级别为`WARNING`。需要旧版日志时显式调用`setLogLevel(logging.DEBUG)`或启用命令行参数中的非静默模式。
- 自定义分词器覆盖`cut`或`lcut`时，默认并发的Rust批量快速路径让位于Python回退路径，结果与自定义方法一致，性能取决于自定义实现。

## 常见约束

- `tokenize`只接受`str`，不接受`bytes`；其他分词与标注函数接受UTF-8或GBK字节并按规则解码。
- `cut`与`cut_for_search`返回生成器，迭代一次后耗尽；`lcut`与`lcut_for_search`返回列表。
- `TextRank`默认只接受`("ns", "n", "vn", "v")`词性，且只保留长度至少为2的非停用词。需要保留其他词性时显式修改`allowPOS`。
- `TFIDF`与`TextRank`的停用词文件为UTF-8文本，每行一个词；`set_stop_words`向已有集合追加，不会清空旧词。
- 自定义IDF文件每行格式为`词语 数值`，以空格分隔。文件缺失会抛出异常，路径相对当前工作目录解析。
- `load_userdict`会修改共享分词器的词表与词频。测试或批处理中临时加词后应调用`del_word`恢复，强制拆分词还需要从`finalseg.Force_Split_Words`中移除。
- 修改词典后`posseg`按需同步`user_word_tag_tab`。直接修改`Tokenizer.FREQ`不会自动同步词性表。
- 默认并发修改的是单条文本内部处理方式，不改变切分边界；需要多文档并发时显式使用`cut_parallel`，不要假设默认`lcut`会把多篇列表拆成独立任务。
- 本地ONNX词法分析不会自动安装依赖，也不应把`enable_paddle`理解为安装了PaddlePaddle。

更完整的签名、返回值、并发阈值与故障处理见`references/`下文档。
