<p align="center">
  <img src="https://raw.githubusercontent.com/tao-lk/jieba-rapid/main/docs/jieba-rapid-logo.png" alt="jieba-rapid" width="720">
</p>

<h1 align="center">jieba-rapid</h1>

<p align="center">对jieba中文文本处理库进行Rust底层重构的高性能实现</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e" alt="License"></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-PyO3%20abi3-f97316?logo=rust&logoColor=white" alt="Rust"></a>
</p>

`jieba-rapid`是对jieba中文文本处理库进行Rust底层重构的高性能实现，导入名为`jieba_rapid`，接口、调用方式与默认输出与jieba 0.42.1保持完全一致。长文本上的默认分词在Rust核心内部自动并发执行，可通过全局配置或单次参数显式禁用。

项目覆盖jieba的完整公开能力，包括中文分词、全模式与搜索引擎模式、词性标注、未登录词识别、关键词与特征词抽取、自定义词典与用户词典、停用词与自定义IDF、Whoosh分词器集成、并行接口约定、默认分词内部自动并发、Rust多线程并发批量接口和命令行工具，不只是单一的分词库。

默认路径的核心分词、前缀词典、DAG与动态规划、未登录词识别、词性标注、TF-IDF与TextRank关键词抽取全部由Rust实现，Python层保留与jieba一致的接口外壳。自定义分词器时保留与jieba兼容的回退实现。项目运行时不依赖第三方Python库，使用PyO3 abi3构建，从Python3.8起兼容后续所有新版解释器。

## 目录

- [特性](#特性)
- [安装](#安装)
- [快速开始](#快速开始)
- [并发调用](#并发调用)
- [搜索引擎模式的等价剪枝](#搜索引擎模式的等价剪枝)
- [兼容范围](#兼容范围)
- [性能](#性能)
- [开发与测试](#开发与测试)

## 特性

| 层面 | 能力 |
| --- | --- |
| 模块布局 | `jieba_rapid`、`posseg`、`finalseg`、`analyse`与jieba对齐 |
| 分词模式 | 精确模式、全模式、搜索引擎模式、HMM开关、强制拆分词、并行接口约定 |
| 词性标注 | `posseg.cut`、`lcut`、`POSTokenizer`、词性词典、用户词典词性同步、未登录词词性标注 |
| 关键词抽取 | `analyse.extract_tags`、`analyse.textrank`，支持`topK`、`withWeight`、`allowPOS`、`withFlag`、`span` |
| 特征词抽取 | TF-IDF与TextRank双算法，支持自定义停用词、自定义IDF路径、词性过滤、权重输出与词性标记输出 |
| 词典能力 | 自定义词典、用户词典、词频调整、动态增删词、强制拆分、词性加载 |
| 模型与并行 | `Tokenizer`、`POSTokenizer`、`TFIDF`、`TextRank`、`enable_parallel`、`disable_parallel` |
| 默认并发 | 默认`cut`、`lcut`、`cut_for_search`、`lcut_for_search`在长文本上自动按文本块并发，输出与串行一致，默认不显示进度条，可全局或单次禁用 |
| 批量并发 | `cut_parallel`、`lcut_parallel`、传入分词模型、线程数`auto`与正整数、Rust原生进度条 |
| 输入输出 | `tokenize`字符位置输出、字节输入解码、生成器惰性求值、空串与混合文本处理 |
| 检索集成 | 提供`ChineseAnalyzer`，安装`whoosh`后可直接用于检索分词 |
| 内置资产 | 词频表、未登录词识别参数、词性表与IDF表以紧凑二进制资产随包分发 |
| 命令行 | `jieba-rapid`与`python -m jieba_rapid`保持jieba命令行参数约定 |
| 构建分发 | abi3轮子，一次构建可运行于Python3.8及以上版本 |
| 随包技能 | 内置`jieba-rapid`使用手册，导入时按版本同步到用户技能的`~/.agents/skills/jieba-rapid`目录 |

## 安装

```bash
pip install jieba-rapid
```

也可以从源码构建，需要Rust工具链：

```bash
pip install maturin
maturin build --release
pip install dist/jieba_rapid-*.whl
```

### 随包技能

包内自带`jieba-rapid`使用手册，位于`jieba_rapid/skills/jieba-rapid`目录，包含入口手册与接口、关键词抽取、并行调用、常见问题四份参考文档。执行`import jieba_rapid`时，包按当前版本把手册同步到用户主目录下的`.agents/skills/jieba-rapid`。版本号相同时跳过覆盖，包升级时逐文件更新，不删除目标目录中用户自行添加的文件。

设置环境变量`JIEBA_RAPID_NO_SKILL=1`可关闭自动同步。修改手册但未提升包版本时，可显式刷新：

```python
import jieba_rapid
jieba_rapid._skill_install.install(jieba_rapid.__version__, force=True)
```

同步失败不影响分词、词性标注、关键词抽取与命令行功能，也不改变顶层模块的公开接口。

## 快速开始

### 基础分词

```python
import jieba_rapid as jieba

print(jieba.lcut("我来到北京清华大学"))
# ['我', '来到', '北京', '清华大学']

print(jieba.lcut("我来到北京清华大学", cut_all=True))
# ['我', '来到', '北京', '清华', '清华大学', '华大', '大学']

print(jieba.lcut_for_search("我来到北京清华大学"))
# ['我', '来到', '北京', '清华', '华大', '大学', '清华大学']

print(list(jieba.tokenize("我来到北京清华大学")))
# [('我', 0, 1), ('来到', 1, 3), ('北京', 3, 5), ('清华大学', 5, 9)]

jieba.add_word("量子计算平台", 100, "nz")
print(jieba.lcut("量子计算平台很强大"))
```

### 词性标注

```python
import jieba_rapid.posseg as pseg

for word, flag in pseg.cut("我来到北京清华大学"):
    print(word, flag)

print(pseg.lcut("人工智能推动产业升级", HMM=False))
```

### 关键词与特征词抽取

`analyse`负责关键词与特征词抽取，提供TF-IDF与TextRank两条路径。

```python
import jieba_rapid.analyse as analyse

text = "人工智能推动产业升级，人工智能技术应用于医疗影像。机器学习是人工智能的重要分支。"
print(analyse.extract_tags(text, topK=5, withWeight=True))
print(analyse.extract_tags(text, topK=5, allowPOS=("n", "vn", "v", "ns"), withFlag=True))
print(analyse.textrank(text, topK=5, withWeight=True))
print(analyse.textrank(text, topK=5, allowPOS=("n", "vn", "v", "ns"), withFlag=True))
```

自定义停用词与IDF：

```python
from jieba_rapid.analyse import TFIDF, TextRank

extractor = TFIDF()
extractor.set_stop_words("stopwords.txt")
print(extractor.extract_tags(text, topK=5))

ranker = TextRank()
ranker.span = 3
print(ranker.textrank(text, topK=5, withWeight=True))
```

### 自定义词典

```python
import io
import jieba_rapid as jieba

tokenizer = jieba.Tokenizer()
tokenizer.load_userdict(io.BytesIO("量子计算 50 n\n".encode("utf-8")))
print(tokenizer.lcut("量子计算", HMM=False))
```

### 命令行

```bash
jieba-rapid input.txt
python -m jieba_rapid -d "|" -n input.txt
python -m jieba_rapid -p : input.txt
echo "我来到北京清华大学" | jieba-rapid
```

## 并发调用

### 默认分词内部并发

默认的`cut`、`lcut`、`cut_for_search`、`lcut_for_search`在Rust核心中自动按顶层文本块并发处理，结果与串行完全一致。默认开启并发且不显示进度条，线程数默认为`auto`。自动线程探测与`cut_parallel`共用同一套逻辑，综合可用处理器核心数、任务数量和总字节数配置线程数；小文本自动串行，避免线程创建开销。

```python
import jieba_rapid as jieba

docs = ["我来到北京清华大学", "他来到了网易杭研大厦"]
print(jieba.lcut("长文本自动并发"))
jieba.set_parallel(True, threads="auto")
jieba.set_parallel(False)
print(jieba.lcut("本次调用禁用内部并发", parallel=False))
print(jieba.get_parallel_config())
```

- 全局配置使用`set_parallel(enabled=True, threads="auto")`与`get_parallel_config()`；`threads`支持`"auto"`或正整数。
- 单次调用可通过`parallel=False`关闭内部并发，通过`parallel=True`强制开启；未传入时沿用全局配置。
- 文本可切出的顶层文本块少于2个时无法在不改变切分边界的前提下并行，自动模式直接串行执行。
- 单文本自动并发在总字节数低于384KB时保持串行；384KB至1.5MB最多使用4个线程；1.5MB及以上最多使用8个线程，实际线程数受顶层文本块数量限制。
- `cut_parallel`批量接口在总字节数低于32KB时保持串行；32KB至1MB最多使用4个线程；1MB及以上且任务数不少于逻辑核心数两倍时使用至多两倍逻辑核心数，上限64，其余情况使用可用逻辑核心数，实际线程数受任务数限制。
- 显式传入正整数`threads`会跳过自动阈值，按指定线程数执行，线程数仍受实际任务数限制。
- `cut_parallel`在`progress=False`且自动判定为单线程时直接在调用线程串行执行，不创建额外工作线程。

### 批量并发接口

`cut_parallel`使用Rust工作线程并行处理多篇文本，返回顺序与输入一致，结果等价于对每篇文本调用`model.lcut`。

```python
import jieba_rapid as jieba

docs = ["我来到北京清华大学", "他来到了网易杭研大厦"]
print(jieba.cut_parallel(docs, threads="auto"))
print(jieba.lcut_parallel(docs, threads=4, HMM=False, progress=False))
```

- `sentences`支持任意可迭代对象，元素为`str`或`bytes`，也支持直接传入单条文本。
- `model`可传入`Tokenizer`实例、自定义词典路径或`None`，`None`使用默认分词器。
- `threads`支持`"auto"`或正整数，`"auto"`与默认分词共用自动线程探测逻辑。
- `progress`默认为`True`，在`stderr`显示Rust原生进度条；传入`False`关闭。进度条不依赖`tqdm`。
- `cut_all`、`HMM`、`use_paddle`与单条分词接口保持一致；自定义覆盖`cut`或`lcut`的分词器走线程池兼容路径。
- 进度条、任务分发与结果收集由Rust侧完成，刷新节流为50ms，避免逐条回调Python带来的开销。在3,002,280字符、1,502篇文档的批量语料上实测，顺序调用耗时342.0ms，`cut_parallel(threads="auto", progress=False)`耗时150.0ms，提升2.28倍；开启进度条耗时144.6ms。

## 本地ONNX词法分析

`enable_paddle`沿用原接口名称，实际启用内置的本地ONNX词法分析模型，不依赖PaddlePaddle。模型文件随包分发，推理只依赖`onnxruntime`与`numpy`，未安装时自动回退到内置分词引擎。

```python
import jieba_rapid as jieba
import jieba_rapid.posseg as posseg

jieba.enable_paddle()
print(jieba.lcut("张三在北京市工作", use_paddle=True))
print([(p.word, p.flag) for p in posseg.lcut("张三在北京市工作", use_paddle=True)])
```

可通过`pip install "jieba-rapid[lac]"`安装可选推理依赖。未调用`enable_paddle`时，`use_paddle=True`与原有行为一致，自动使用内置分词与词性标注引擎。

## 搜索引擎模式的等价剪枝

搜索引擎模式`cut_for_search`与`tokenize(mode="search")`先按精确模式得到主词`w`，再按原顺序输出`w`中命中词典的2元子词和3元子词，最后输出`w`自身。

实现根据词长做等价剪枝：

- 词长不超过2时直接输出`w`，不构建偏移表，也不查询子词词典。此时不存在长度2或3的真子词，原流程的两个子词循环均不会产生结果。
- 词长等于3时只枚举2元子词，跳过3元子词循环。3元组合就是`w`自身，末尾仍会完整输出，因此不会遗漏。
- 词长大于3时才枚举2元子词与3元子词。

剪枝只省略必然不命中词典的枚举，不改变词序、词表、边界与重叠词规则，输出与逐项枚举完全一致。测试覆盖短词、长词、中英文混合、数字与标点样本，并对剪枝实现和逐项枚举结果做逐词比较。

## 兼容范围

- `Tokenizer.cut`、`lcut`、`cut_for_search`、`lcut_for_search`、`tokenize`
- `Tokenizer.add_word`、`del_word`、`suggest_freq`、`load_userdict`、`set_dictionary`
- `Tokenizer.initialize`、`check_initialized`、`get_DAG`、`calc`、`get_dict_file`、`gen_pfdict`
- `Tokenizer.FREQ`、`total`、`initialized`、`user_word_tag_tab`、`dictionary`
- `posseg.cut`、`lcut`、`POSTokenizer`、`pair`、`word_tag_tab`、`load_word_tag`
- `finalseg.cut`、`viterbi`、`add_force_split`、`Force_Split_Words`、模型参数访问
- `analyse.extract_tags`、`textrank`、`set_idf_path`、`set_stop_words`、`TFIDF`、`TextRank`、`IDFLoader`、`KeywordExtractor`、`UndirectWeightedGraph`
- `ChineseAnalyzer`为可选能力，安装`whoosh`后可用，未安装时不影响其他模块导入
- `enable_parallel`、`disable_parallel`、`enable_paddle` 与 `setLogLevel`，其中`enable_paddle`启用本地ONNX词法分析模型
- 扩展接口`cut_parallel`与`lcut_parallel`提供Rust多线程批量分词，`set_parallel`与`get_parallel_config`提供默认分词并发配置
- 默认`cut`、`lcut`、`cut_for_search`、`lcut_for_search`新增可选参数`parallel`与`threads`，未传入时沿用默认配置，既有调用方式与输出保持不变
- 字节输入按UTF-8优先、GBK回退解码，空串、标点、空白、混合中英文与数字保持jieba行为
- 初始化、切分、词频修改、词性修改、停用词与自定义IDF行为与原版一致
- 命令行参数、默认分隔符、词性模式、静默日志模式与标准输入输出行为与原版一致

## 性能

以下数据来自Windows x64实测，Python3.12，语料为3,002,280字符中文小说文本。每组测试预热后取多次运行最小值，结果包含Python列表物化开销。除特别说明外，jieba-rapid使用默认配置；默认分词在长文本上自动启用内部并发，关闭并发的串行结果与自动并发临界点见后文。

### 单次大文本调用

| 模式 | jieba-rapid | 原版jieba 0.42.1 | 加速比 |
| --- | ---: | ---: | ---: |
| 精确模式，开启HMM | 148.6ms | 11195.8ms | 75.3倍 |
| 精确模式，关闭HMM | 134.2ms | 4865.0ms | 36.3倍 |
| 全模式 | 132.9ms | 2959.5ms | 22.3倍 |
| 搜索引擎模式 | 153.1ms | 11244.3ms | 73.4倍 |
| 搜索引擎模式，关闭HMM | 135.5ms | 4943.1ms | 36.5倍 |

### 批量调用

将同一份语料切分为1,502个文档，每篇约2,000字符，顺序调用默认精确模式；预热后取2次运行最小值，结果包含逐文档分词与列表物化开销。

| 调用方式 | jieba-rapid | 原版jieba 0.42.1 | 加速比 |
| --- | ---: | ---: | ---: |
| 顺序批量调用 | 331.4ms | 10887.2ms | 32.9倍 |

### 并发调用

线程池测试使用同一份1,502文档批量语料，预热后取2次运行最小值。jieba-rapid在Rust核心分词阶段释放GIL，线程池能够并行执行核心计算；原版jieba全程受GIL约束，增加线程不会提升吞吐。下表同时给出同并发度下相对原版jieba 0.42.1的加速比，以及jieba-rapid相对自身顺序调用的吞吐提升。

| 线程数 | jieba-rapid | 原版jieba 0.42.1 | 同并发加速比 | 相对顺序调用 |
| --- | ---: | ---: | ---: | ---: |
| 2 | 198.0ms | 11442.3ms | 57.8倍 | 1.67倍 |
| 4 | 172.6ms | 11223.5ms | 65.0倍 | 1.92倍 |
| 8 | 173.2ms | 11406.9ms | 65.9倍 | 1.91倍 |

进程池测试使用4份语料副本，共12,009,120字符、6,008个文档，任务分块大小32；统计时间不含进程池创建与预热，返回值为各文档词数。

| 进程数 | jieba-rapid | 原版jieba 0.42.1 | 同并发加速比 |
| --- | ---: | ---: | ---: |
| 4 | 514.9ms | 14259.0ms | 27.7倍 |
| 8 | 352.9ms | 9799.7ms | 27.8倍 |

实际耗时与加速比会随硬件、语料长度、并发方式和输出词数变化。

### 默认分词自动并发临界点

测试语料由90,106字符中文文本重复扩展至目标字节数，预热后交替测量15次取最小值；串行模式通过`parallel=False`指定。自动模式在低于384KB时保持串行；384KB至1.5MB最多使用4个线程；1.5MB及以上最多使用8个线程，语料增大后稳定获得并发收益。

| 文本字节数 | 串行 | 自动并发 | 加速比 |
| ---: | ---: | ---: | ---: |
| 12,780 | 0.22ms | 0.22ms | 1.00倍 |
| 25,559 | 0.24ms | 0.24ms | 1.00倍 |
| 53,249 | 0.61ms | 0.58ms | 1.05倍 |
| 212,999 | 2.37ms | 2.32ms | 1.02倍 |
| 638,998 | 6.80ms | 5.96ms | 1.14倍 |
| 2,130,000 | 22.67ms | 17.52ms | 1.29倍 |
| 6,390,000 | 67.07ms | 49.53ms | 1.35倍 |

### 少于线程数的批量调用

每篇文档取自语料的不同片段，约8,520字节，共1篇至8篇，少于12个逻辑核心；`cut_parallel(threads="auto", progress=False)`与逐篇`lcut`顺序调用交替测量21次取最小值。1篇至3篇处于串行或临界区，自动模式不慢于顺序调用；任务数达到4篇后稳定获得并发收益。

| 文档数 | 顺序调用 | 自动并发 | 加速比 |
| ---: | ---: | ---: | ---: |
| 1 | 0.24ms | 0.22ms | 1.09倍 |
| 2 | 0.29ms | 0.25ms | 1.16倍 |
| 3 | 0.47ms | 0.41ms | 1.15倍 |
| 4 | 0.66ms | 0.49ms | 1.35倍 |
| 6 | 1.00ms | 0.72ms | 1.39倍 |
| 8 | 1.35ms | 0.88ms | 1.53倍 |

## 开发与测试

```bash
maturin develop --release
pytest -q
```

Rust单元测试与格式检查：

```bash
cargo test
cargo fmt --check
```

当前87项自动化测试全部通过，覆盖范围如下：

| 测试范围 | 覆盖内容 |
| --- | --- |
| 基础分词 | 精确模式、全模式、搜索引擎模式、HMM开关、强制拆分、`cut_all`、空串与混合文本 |
| 分词边界 | `tokenize`字符位置、字节输入UTF-8与GBK解码、生成器惰性求值、短词剪枝等价性 |
| 词性标注 | `posseg.cut`与`lcut`、`POSTokenizer`、自定义词典、用户词典词性同步、字节输入 |
| 未登录词识别 | `finalseg.cut`、`viterbi`、模型参数访问、强制拆分、中文与英文数字混合 |
| 关键词与特征词抽取 | TF-IDF与TextRank固定期望值、`topK`、`withWeight`、`allowPOS`、`withFlag`、`span`、空串与字节输入 |
| 抽取扩展能力 | 自定义停用词、自定义IDF、自定义分词器回退、全局停用词同步、缺失文件报错 |
| 词典与模型接口 | `Tokenizer`初始化、`gen_pfdict`、自定义词典、用户词典边界格式、动态增删词、接口导出 |
| 检索与扩展 | `ChineseAnalyzer`可选依赖、本地ONNX词法分析开关与结果、日志级别、并行接口清理 |
| 默认并发 | 默认分词自动并发与串行结果一致、全模式与HMM组合、搜索引擎模式、全局开关、单次`parallel`与`threads`、字节输入、用户词典与强制拆分、默认`stderr`无进度输出、参数校验 |
| 批量并发 | `cut_parallel`与`lcut_parallel`、分词模型传入、线程数`auto`与整数校验、字节与生成器输入、顺序一致性、用户词典与强制拆分、原生进度条开关与`stderr`输出 |
| 命令行与发布 | CLI参数、默认分隔符、词性模式、静默模式、标准输入、版本号输出 |
| 随包技能 | 技能文件布局与元数据、首次同步、同版本跳过、强制刷新、版本变化覆盖、保留用户附件、环境变量关闭、导入自动同步 |

---

<p align="center">jieba-rapid · 洛卡 · MIT License</p>
