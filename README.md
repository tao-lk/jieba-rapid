<p align="center">
  <img src="https://raw.githubusercontent.com/tao-lk/jiaba-rapid/main/docs/logo.png" alt="jiaba-rapid" width="720">
</p>

<h1 align="center">jiaba-rapid</h1>

<p align="center">对jieba中文分词库进行Rust底层重构的高性能实现</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e" alt="License"></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-PyO3%20abi3-f97316?logo=rust&logoColor=white" alt="Rust"></a>
</p>

`jiaba-rapid`是对jieba中文分词库进行Rust底层重构的高性能实现，导入名为`jiaba_rapid`，接口、调用方式、默认行为与jieba 0.42.1保持完全一致。

核心分词、前缀词典、DAG与动态规划、未登录词识别、词性标注、关键词提取全部由Rust实现，Python层只保留与jieba一致的接口外壳。项目不依赖运行时第三方Python包，使用PyO3 abi3构建，从Python3.8起支持后续所有新版解释器。

- 作者：洛卡
- 许可证：MIT
- 项目主页：<https://github.com/tao-lk/jiaba-rapid>

## 目录

- [特性](#特性)
- [安装](#安装)
- [快速开始](#快速开始)
- [兼容范围](#兼容范围)
- [性能](#性能)
- [开发与测试](#开发与测试)

## 特性

| 层面 | 能力 |
| --- | --- |
| 模块布局 | `jiaba_rapid`、`posseg`、`finalseg`、`analyse`与jieba对齐 |
| 分词模式 | 精确模式、全模式、搜索引擎模式、HMM开关、强制拆分词、并行接口约定 |
| 模型接口 | `Tokenizer`、`POSTokenizer`、`TFIDF`、`TextRank` 以及全部模块级快捷函数 |
| 词典能力 | 自定义词典、用户词典、词频调整、词性标注、停用词、自定义IDF |
| 输入输出 | `tokenize` 字符位置输出、字节输入解码、生成器惰性求值 |
| 内置资产 | 词频表、HMM参数、词性表与IDF表以紧凑二进制资产随包分发 |
| 命令行 | `jiaba-rapid`与`python -m jiaba_rapid`保持jieba命令行参数约定 |
| 构建分发 | abi3轮子，一次构建可运行于Python3.8及以上版本 |

## 安装

```bash
pip install jiaba-rapid
```

也可以从源码构建，需要Rust工具链：

```bash
pip install maturin
maturin build --release
pip install dist/jiaba_rapid-*.whl
```

## 快速开始

### 基础分词

```python
import jiaba_rapid as jieba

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
import jiaba_rapid.posseg as pseg

for word, flag in pseg.cut("我来到北京清华大学"):
    print(word, flag)
```

### 关键词提取

```python
import jiaba_rapid.analyse as analyse

text = "我爱北京天安门，北京欢迎你。中国科学院计算所和清华大学位于北京。"
print(analyse.extract_tags(text, topK=5, withWeight=True))
print(analyse.textrank(text, topK=5, withWeight=True))
```

### 自定义词典

```python
import io
import jiaba_rapid as jieba

tokenizer = jieba.Tokenizer()
tokenizer.load_userdict(io.BytesIO("量子计算 50 n\n".encode("utf-8")))
print(tokenizer.lcut("量子计算", HMM=False))
```

### 命令行

```bash
jiaba-rapid input.txt
python -m jiaba_rapid -d "|" -n input.txt
python -m jiaba_rapid -p : input.txt
echo "我来到北京清华大学" | jiaba-rapid
```

## 兼容范围

- `Tokenizer.cut`、`lcut`、`cut_for_search`、`lcut_for_search`、`tokenize`
- `Tokenizer.add_word`、`del_word`、`suggest_freq`、`load_userdict`、`set_dictionary`
- `Tokenizer.initialize`、`check_initialized`、`get_DAG`、`calc`、`get_dict_file`
- `Tokenizer.FREQ`、`total`、`initialized`、`user_word_tag_tab`、`dictionary`
- `posseg.cut`、`lcut`、`POSTokenizer`、`pair`、`word_tag_tab`、`load_word_tag`
- `finalseg.cut`、`viterbi`、`add_force_split`、`Force_Split_Words`
- `analyse.extract_tags`、`textrank`、`set_idf_path`、`set_stop_words`、`TFIDF`、`TextRank`
- `enable_parallel`、`disable_parallel`、`enable_paddle` 与 `setLogLevel`
- 字节输入按UTF-8优先、GBK回退解码，空串、标点、空白、混合中英文与数字保持jieba行为
- 初始化、切分、词频修改、词性修改、停用词与自定义IDF行为与原版一致

## 性能

以下数据来自Windows x64实测，Python3.12，语料为3,002,280字符中文小说文本。每个库预热后取3次运行最小值，结果包含Python列表物化开销。

### 单次大文本调用

| 模式 | jiaba-rapid | 原版jieba 0.42.1 | 加速比 |
| --- | ---: | ---: | ---: |
| 精确模式，开启HMM | 269.5ms | 9850.4ms | 36.6倍 |
| 精确模式，关闭HMM | 196.4ms | 4546.6ms | 23.1倍 |
| 全模式 | 204.4ms | 2789.0ms | 13.6倍 |
| 搜索引擎模式 | 324.7ms | 10593.9ms | 32.6倍 |
| 搜索引擎模式，关闭HMM | 249.2ms | 4926.2ms | 19.8倍 |

### 批量调用

将同一份语料切分为1,502个文档，每篇约2,000字符，顺序调用默认精确模式；预热后取2次运行最小值，结果包含逐文档分词与列表物化开销。

| 调用方式 | jiaba-rapid | 原版jieba 0.42.1 | 加速比 |
| --- | ---: | ---: | ---: |
| 顺序批量调用 | 324.5ms | 10300.4ms | 31.7倍 |

### 并发调用

线程池测试使用同一份1,502文档批量语料，预热后取2次运行最小值。jiaba-rapid在Rust核心分词阶段释放GIL，线程池能够并行执行核心计算；原版jieba全程受GIL约束，增加线程不会提升吞吐。下表同时给出同并发度下相对原版jieba 0.42.1的加速比，以及jiaba-rapid相对自身顺序调用的吞吐提升。

| 线程数 | jiaba-rapid | 原版jieba 0.42.1 | 同并发加速比 | 相对顺序调用 |
| --- | ---: | ---: | ---: | ---: |
| 2 | 172.4ms | 10168.7ms | 59.0倍 | 1.88倍 |
| 4 | 179.9ms | 10347.7ms | 57.5倍 | 1.80倍 |
| 8 | 165.4ms | 10303.1ms | 62.3倍 | 1.96倍 |

进程池测试使用4份语料副本，共12,009,120字符、6,008个文档，任务分块大小32；统计时间不含进程池创建与预热，返回值为各文档词数。

| 进程数 | jiaba-rapid | 原版jieba 0.42.1 | 同并发加速比 |
| --- | ---: | ---: | ---: |
| 4 | 415.1ms | 12579.2ms | 30.3倍 |
| 8 | 297.8ms | 8106.8ms | 27.2倍 |

实际耗时与加速比会随硬件、语料长度、并发方式和输出词数变化。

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

---

<p align="center">jiaba-rapid · 洛卡 · MIT License</p>
