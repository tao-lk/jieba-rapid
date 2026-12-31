# 关键词与特征词抽取

`jieba_rapid.analyse`提供TF-IDF与TextRank两条关键词抽取路径，并在安装`whoosh`后提供检索分词器集成。`analyse`没有独立摘要生成方法，也没有摘要类；调用方需要摘要时应基于关键词、TextRank排序或其他摘要模型自行生成。

## 模块级入口

| 名称 | 说明 |
|---|---|
| `extract_tags` | 默认`TFIDF`实例的`extract_tags`方法 |
| `tfidf` | `extract_tags`的别名 |
| `textrank` | 默认`TextRank`实例的`extract_tags`方法，即`TextRank.textrank` |
| `set_idf_path` | 修改默认TF-IDF实例的IDF文件路径 |
| `set_stop_words` | 同时向默认TF-IDF与默认TextRank实例追加停用词 |
| `default_tfidf` | 默认TF-IDF实例 |
| `default_textrank` | 默认TextRank实例 |
| `TFIDF`、`TextRank` | 可独立构造的抽取器类 |
| `KeywordExtractor` | 抽取器基类，定义停用词集合与文件读取 |
| `IDFLoader` | IDF表加载器 |
| `UndirectWeightedGraph` | TextRank使用的无向加权图 |
| `ChineseAnalyzer` | 可选Whoosh分析器，仅安装`whoosh`后可导入 |

## TF-IDF接口

```python
from jieba_rapid import analyse

text = "人工智能推动产业升级，人工智能技术应用于医疗影像。机器学习是人工智能的重要分支。"
print(analyse.extract_tags(text, topK=5))
print(analyse.extract_tags(text, topK=5, withWeight=True))
print(analyse.extract_tags(text, topK=5, allowPOS=("n", "vn", "v", "ns")))
print(analyse.extract_tags(text, topK=5, allowPOS=("n", "vn", "v", "ns"), withFlag=True))
```

签名：

```python
extract_tags(sentence, topK=20, withWeight=False, allowPOS=(), withFlag=False)
```

参数与返回：

| 参数 | 默认 | 说明 |
|---|---|---|
| `sentence` | 必填 | 支持`str`与字节；字节按UTF-8优先、GBK回退解码 |
| `topK` | `20` | 返回值数量上限；传入`None`或`0`等假值时返回全部结果 |
| `withWeight` | `False` | 为`True`时返回`(词语, 权重)`列表，否则返回词语列表 |
| `allowPOS` | `()` | 允许的词性集合；非空时启用词性分词与词性过滤 |
| `withFlag` | `False` | 只在`allowPOS`非空且为`True`时返回`posseg.pair`对象；`allowPOS`为空时不产生词性对象 |

过滤与权重规则：

1. 不带词性过滤时对整句分词，保留长度去除空白后至少为2且不在停用词表中的词。
2. 带词性过滤时先做词性标注，只保留词性在`allowPOS`中的词；`withFlag=False`时转回词字符串，`withFlag=True`时保留`pair`对象。
3. 统计每个词的词频，再乘以`idf_freq.get(word, median_idf)`并除以总词频得到权重。
4. 按权重从大到小排序，返回前`topK`项。权重只用于同一次调用内的排序，不是严格概率。

默认IDF表内置在Rust核心中，初始化时不读取外部文件。`TFIDF`实例同时持有默认分词器`jieba_rapid.dt`与默认词性分词器`jieba_rapid.posseg.dt`，因此通过顶层接口修改词典后，默认抽取器立即可见。

## TextRank接口

```python
from jieba_rapid import analyse

print(analyse.textrank(text, topK=5))
print(analyse.textrank(text, topK=5, withWeight=True))
print(analyse.textrank(text, topK=5, allowPOS=("n", "vn", "v", "ns"), withFlag=True))
```

签名：

```python
textrank(sentence, topK=20, withWeight=False, allowPOS=("ns", "n", "vn", "v"), withFlag=False)
```

参数与返回：

| 参数 | 默认 | 说明 |
|---|---|---|
| `sentence` | 必填 | 支持`str`与字节 |
| `topK` | `20` | 返回数量上限；假值返回全部结果 |
| `withWeight` | `False` | 为`True`时返回`(词语, 权重)`列表 |
| `allowPOS` | `("ns", "n", "vn", "v")` | 参与构图与排序的词性集合 |
| `withFlag` | `False` | 只在`allowPOS`非空且为`True`时返回`posseg.pair`对象 |

TextRank默认流程：

1. 使用词性分词器切分句子，只保留`allowPOS`指定词性、长度至少为2、非停用词的节点。
2. 在同一个窗口`span=5`内，为当前词与后续满足条件的词建立共现边，边权为共现次数。
3. 在无向加权图上迭代计算节点权重，阻尼系数`d=0.85`，迭代10轮。
4. 对节点得分做归一化后按降序排序，返回前`topK`项。

`TextRank`实例属性：

| 属性 | 默认 | 说明 |
|---|---|---|
| `tokenizer` | `jieba_rapid.posseg.dt` | 用于词性分词的分词器 |
| `postokenizer` | 与`tokenizer`相同 | 词性分词器别名 |
| `stop_words` | `KeywordExtractor.STOP_WORDS`副本 | 停用词集合 |
| `pos_filt` | `frozenset(("ns", "n", "vn", "v"))` | 当前允许词性集合，调用`textrank`时更新 |
| `span` | `5` | 共现窗口跨度 |

`pairfilter(wp)`判断一个`pair`对象是否满足词性、长度与非停用词条件。自定义抽取流程可以直接复用该方法。

## 停用词与自定义IDF

```python
from jieba_rapid.analyse import TFIDF, TextRank

extractor = TFIDF()
extractor.set_stop_words("stopwords.txt")
extractor.set_idf_path("custom_idf.txt")
print(extractor.extract_tags(text, topK=5))
```

`set_stop_words(stop_words_path)`规则：

- 路径相对当前工作目录解析，文件必须存在，否则抛出`Exception`。
- 文件按UTF-8读取，每行一个词；空行也会作为空字符串加入集合。
- 向已有`stop_words`追加，不清空默认停用词，也不清空之前追加的词。
- 默认停用词包含英文常见虚词，不包含中文停用词。中文停用词需要调用方提供。

`set_idf_path(idf_path)`规则：

- 路径相对当前工作目录解析，文件必须存在，否则抛出`Exception`。
- 文件按UTF-8读取，每行由`词语 数值`组成，严格按一个空格切分并转换为浮点数。
- 缺失词条使用当前IDF表的中位数；中位数按排序后索引`len // 2`取中间值。
- 使用自定义IDF文件时，默认TF-IDF快速路径让位于Python回退实现，结果口径不变，性能可能低于内置IDF快速路径。
- 调用`set_idf_path`会重新加载IDF表并更新`idf_freq`与`median_idf`两个属性。

`IDFLoader`接口：

| 方法或属性 | 说明 |
|---|---|
| `IDFLoader(idf_path=None)` | 可传入自定义路径，未传入时不立即加载 |
| `set_new_path(new_idf_path)` | 更新路径并加载IDF表 |
| `get_idf()` | 返回`(idf_freq, median_idf)` |
| `path` | 当前IDF路径 |
| `idf_freq` | 字典或只读映射，支持按键查询 |
| `median_idf` | 中位数 |

## 抽取器的可替换性与回退

`TFIDF`与`TextRank`都把分词器保存在实例属性中，可以替换为自定义对象：

```python
extractor = TFIDF()
extractor.tokenizer = custom_tokenizer
extractor.postokenizer = custom_postokenizer
print(extractor.extract_tags(text, allowPOS=("n", "v")))
```

回退规则：

- `TFIDF`只有在默认分词器类型、默认词性分词器类型、内置IDF存储和IDF映射同时满足条件时才走Rust快速路径。替换分词器、使用自定义IDF或替换词性分词器时走Python实现。
- `TextRank`只有`tokenizer`是`jieba_rapid.posseg.POSTokenizer`且未替换成其他对象时走Rust快速路径，否则使用`UndirectWeightedGraph`构图与迭代。
- 回退实现与快速实现保持相同的过滤、构图、排序与返回类型。替换分词器时自定义对象需要提供`cut`方法；启用`allowPOS`时还需要返回带`word`和`flag`属性的对象。

## Whoosh检索集成

`analyse.analyzer`在模块导入时尝试导入`whoosh`。未安装`whoosh`时`analyse`包可以正常导入，只是没有`ChineseAnalyzer`属性；安装后可以使用：

```python
from jieba_rapid.analyse import ChineseAnalyzer

analyzer = ChineseAnalyzer()
```

`ChineseAnalyzer(stoplist=STOP_WORDS, minsize=1, stemfn=stem, cachesize=50000)`返回Whoosh分析器管道，内部使用`jieba_rapid.tokenize(text, mode="search")`产生词元，带起止字符位置。它依赖`whoosh`自带的分析器与词干接口，版本兼容性随已安装的Whoosh版本而定。

## 抽取结果检查顺序

1. 先确认输入是`str`还是字节，并记录实际解码结果。
2. 确认是否启用`allowPOS`。不启用时结果只含词语；启用并使用`withFlag=True`时才含`pair`对象。
3. 使用自定义停用词或IDF时确认文件路径与编码，并记录中位数与缺失词条策略。
4. 对比快速路径与回退实现时，使用同一分词器、同一停用词、同一IDF表与同一`allowPOS`，不要只比较前`topK`项。
5. 检查结果数量与`topK`的关系。`topK=None`或`0`会返回全部候选，不代表抽取失败。
