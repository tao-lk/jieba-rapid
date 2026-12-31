# jiaba-rapid

jiaba-rapid 是对 jieba 中文分词库进行 Rust 底层重构的高性能实现，导入名为 `jiaba_rapid`，接口、调用方式、默认行为与 jieba 0.42.1 保持完全一致。

核心分词、前缀词典、DAG 与动态规划、未登录词识别、词性标注、关键词提取全部由 Rust 实现，Python 层只保留与 jieba 一致的接口外壳。项目不依赖运行时第三方 Python 包，使用 PyO3 abi3 构建，从 Python 3.8 起支持后续所有新版解释器。

作者：洛卡

许可证：MIT

## 特性

- 与 `jieba` 对齐的完整模块布局：`jiaba_rapid`、`posseg`、`finalseg`、`analyse`
- 支持精确模式、全模式、搜索引擎模式、HMM 开关、强制拆分词、并行接口约定
- 支持 `Tokenizer`、`POSTokenizer`、`TFIDF`、`TextRank` 以及全部模块级快捷函数
- 支持自定义词典、用户词典、词频调整、词性标注、停用词、自定义 IDF
- 支持 `tokenize` 字符位置输出、字节输入解码、生成器惰性求值
- 内置词频表、HMM 参数、词性表与 IDF 表以紧凑二进制资产随包分发
- 命令行工具 `jiaba-rapid` 与 `python -m jiaba_rapid` 保持 jieba 命令行参数约定
- abi3 轮子，一次构建可运行于 Python 3.8 及以上版本

## 安装

```bash
pip install jiaba-rapid
```

也可从源码构建，需要 Rust 工具链：

```bash
pip install maturin
maturin build --release
pip install dist/jiaba_rapid-*.whl
```

## 快速开始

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

词性标注：

```python
import jiaba_rapid.posseg as pseg

for word, flag in pseg.cut("我来到北京清华大学"):
    print(word, flag)
```

关键词提取：

```python
import jiaba_rapid.analyse as analyse

text = "我爱北京天安门，北京欢迎你。中国科学院计算所和清华大学位于北京。"
print(analyse.extract_tags(text, topK=5, withWeight=True))
print(analyse.textrank(text, topK=5, withWeight=True))
```

自定义分词器与词典：

```python
import io
import jiaba_rapid as jieba

tokenizer = jieba.Tokenizer()
tokenizer.load_userdict(io.BytesIO("量子计算 50 n\n".encode("utf-8")))
print(tokenizer.lcut("量子计算", HMM=False))
```

命令行：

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
- 字节输入按 UTF-8 优先、GBK 回退解码，空串、标点、空白、混合中英文与数字保持 jieba 行为
- 初始化、切分、词频修改、词性修改、停用词与自定义 IDF 行为与原版一致

## 性能

以下数据来自 Windows x64 本机实测，Python 3.12，语料约 30 万字符，每个库预热后取 3 次运行最小值，结果包含 Python 列表物化开销：

| 模式 | jiaba-rapid | 原版 jieba 0.42.1 | 加速比 |
| --- | --- | --- | --- |
| 精确模式，开启 HMM | 19.9 ms | 871.6 ms | 43.9 倍 |
| 精确模式，关闭 HMM | 17.2 ms | 427.6 ms | 24.8 倍 |
| 全模式 | 19.5 ms | 255.2 ms | 13.1 倍 |
| 搜索引擎模式 | 23.7 ms | 912.4 ms | 38.5 倍 |
| 搜索引擎模式，关闭 HMM | 20.1 ms | 463.4 ms | 23.1 倍 |

实际耗时与加速比会随硬件、语料长度和输出词数变化。

## 开发与测试

```bash
maturin develop --release
pytest -q
```

Rust 单元测试与格式检查：

```bash
cargo test
cargo fmt --check
```

## 版本规则

初始版本为 0.0.1，后续每次迭代只递增 0.0.1。
