# 公开接口与返回结构

本文件汇总`jieba_rapid`顶层、`posseg`、`finalseg`的常用公开接口、参数默认值与行为边界。`analyse`相关接口见`analysis.md`，并发接口与线程阈值见`parallel.md`。

## 模块布局

| 模块 | 作用 |
|---|---|
| `jieba_rapid` | 默认分词器`dt`、顶层函数别名、`Tokenizer`、并行与本地ONNX开关 |
| `jieba_rapid.posseg` | 词性标注`POSTokenizer`、`pair`、默认词性分词器`dt` |
| `jieba_rapid.finalseg` | 基于HMM的未登录词识别、强制拆分词集合、模型表访问 |
| `jieba_rapid.analyse` | TF-IDF、TextRank、停用词与可选Whoosh分词器 |

顶层还导出`__version__`与`__license__`。默认日志器为`default_logger`，默认级别为`WARNING`，初始化与分词默认不输出加载日志。

## 顶层分词函数

| 函数 | 签名 | 返回与说明 |
|---|---|---|
| `cut` | `cut(sentence, cut_all=False, HMM=True, use_paddle=False, parallel=None, threads=None)` | 生成器，逐词产出字符串 |
| `lcut` | `lcut(*args, **kwargs)` | `list(cut(...))`，返回词列表 |
| `cut_for_search` | `cut_for_search(sentence, HMM=True, parallel=None, threads=None)` | 生成器，搜索引擎模式 |
| `lcut_for_search` | `lcut_for_search(*args, **kwargs)` | `list(cut_for_search(...))`，返回词列表 |
| `tokenize` | `tokenize(unicode_sentence, mode="default", HMM=True)` | 生成器，产出`(word, start, end)`三元组 |
| `get_DAG` | `get_DAG(sentence)` | 返回`{起始位置: [可达结束位置, ...]}`字典 |
| `calc` | `calc(sentence, DAG, route)` | 原地写入`route`，无返回值 |

行为要点：

- `sentence`支持`str`或字节。字节先按UTF-8解码，失败后按GBK解码并忽略无法解码的字节。`None`输入会在解码阶段抛出异常，不会被当作空串。
- `use_paddle=True`只在`enable_paddle()`成功启用且本地模型可调用时生效，否则自动使用内置分词引擎。
- `parallel=None`沿用`get_parallel_config()`中的全局开关与线程配置；`parallel=False`强制串行；`parallel=True`按线程配置并发。`threads`支持`"auto"`或正整数。
- `tokenize`严格要求`str`，传入字节抛出`ValueError`。`mode`支持`"default"`与`"search"`；搜索模式与`lcut_for_search`使用相同的子词规则与等价剪枝。
- `cut_all=True`时忽略`HMM`。全模式返回所有可能成词的结果，允许重叠。
- `lcut`、`lcut_for_search`在默认分词器且未被实例属性覆盖时走Rust快速列表路径，参数不匹配时回退到通用`list(self.cut(...))`。外部调用不需要区分两条路径。

## 词典与频率操作

| 接口 | 签名 | 说明 |
|---|---|---|
| `add_word` | `add_word(word, freq=None, tag=None)` | 添加或更新词条；`freq=None`时自动估算；`freq=0`时加入强制拆分集合 |
| `del_word` | `del_word(word)` | 等价于`add_word(word, 0)`，将词频设为0并加入强制拆分集合 |
| `suggest_freq` | `suggest_freq(segment, tune=False)` | 计算使词语合并或拆分所需的词频；`tune=True`时立即写回 |
| `load_userdict` | `load_userdict(f)` | 从路径或文件对象加载UTF-8用户词典 |
| `set_dictionary` | `set_dictionary(dictionary_path)` | 切换主词典路径并将`initialized`设为`False` |
| `initialize` | `initialize(dictionary=None)` | 加载默认词典或指定路径的词典 |
| `get_dict_file` | `get_dict_file()` | 默认词典返回`io.BytesIO`，自定义词典返回二进制文件对象 |
| `gen_pfdict` | `Tokenizer.gen_pfdict(f)` | 静态方法，读取二进制词典流，返回`(lfreq, ltotal)`并关闭流 |
| `get_FREQ` | `get_FREQ(k, d=None)` | 读取默认分词器词频，缺失返回`d` |

用户词典格式：

```text
词语 词频 词性
词语 词频
词语 词性
词语
```

实际解析使用正则`^(.+?)( [0-9]+)?( [a-z]+)?$`。词频必须是十进制整数，词性必须是英文小写字母组成的标记。空行跳过，行首UTF-8 BOM会被去除。编码不是UTF-8时抛出`ValueError`，错误信息包含文件名。

`Tokenizer`属性：

| 属性或方法 | 说明 |
|---|---|
| `dictionary` | `None`表示内置默认词典，否则是传入路径的绝对路径 |
| `initialized` | 是否已加载词典 |
| `total` | 词频总和，读写属性 |
| `FREQ` | 可变映射视图，支持`get`、`in`、`[]`、赋值、删除、迭代、`items`、`keys`、`values`、`copy` |
| `user_word_tag_tab` | 用户词与词性映射，普通字典 |
| `lock` | 实例级可重入锁 |
| `tmp_dir`、`cache_file` | 兼容属性，默认均为`None` |

`FREQ`的键必须是字符串。读取不存在的词返回`None`或抛出`KeyError`取决于调用方式；赋值会把值转为整数；删除不存在的词抛出`KeyError`。迭代返回内部词表的所有键值，包括词频为0的前缀片段。

## Tokenizer类

```python
import jieba_rapid as jieba

tokenizer = jieba.Tokenizer()
tokenizer.initialize()
print(tokenizer.lcut("我来到北京清华大学"))
print(tokenizer.get_DAG("北京"))
```

`Tokenizer(dictionary=None)`创建独立分词器。传入自定义词典路径时会保存绝对路径，首次分词时加载；传入`None`使用内置词典。`Tokenizer`支持与默认分词器相同的`cut`、`lcut`、`cut_for_search`、`lcut_for_search`、`tokenize`、`add_word`、`del_word`、`suggest_freq`、`load_userdict`、`set_dictionary`、`initialize`、`check_initialized`、`get_DAG`、`calc`、`get_dict_file`、`gen_pfdict`方法。

`Tokenizer`的`cut`新增`parallel`与`threads`参数，行为与顶层函数一致。自定义子类覆盖`cut`或`lcut`时，`lcut`快速路径不会绕过覆盖方法，批量接口也会走兼容路径。

词典初始化相关约束：

- `initialize(dictionary=None)`传入新路径时更新`dictionary`并把`initialized`重置为`False`，随后加载新词典。
- `set_dictionary(path)`只更新路径与初始化状态，不会立即加载词典；文件不存在时抛出`Exception`。
- `check_initialized()`在`initialized`为`False`时调用`initialize()`。
- 默认词典的加载不产生日志输出，也不写缓存文件。
- `get_dict_file()`返回的文件对象由调用方负责关闭。`gen_pfdict`内部会关闭传入流。

## posseg词性标注

| 接口 | 签名 | 返回与说明 |
|---|---|---|
| `posseg.cut` | `cut(sentence, HMM=True, use_paddle=False)` | 生成器，产出`pair`对象 |
| `posseg.lcut` | `lcut(sentence, HMM=True, use_paddle=False)` | 列表，产出`pair`对象 |
| `POSTokenizer` | `POSTokenizer(tokenizer=None)` | 创建词性分词器；默认复用新建`Tokenizer` |
| `POSTokenizer.cut` | `cut(sentence, HMM=True)` | 生成器，产出`pair`对象 |
| `POSTokenizer.lcut` | `lcut(*args, **kwargs)` | 列表，产出`pair`对象 |
| `POSTokenizer.word_tag_tab` | 属性 | 可读写的词性映射，修改会同步到核心词性表 |
| `POSTokenizer.load_word_tag` | `load_word_tag(f)` | 读取二进制词典流并替换词性表 |
| `POSTokenizer.initialize` | `initialize(dictionary=None)` | 同步初始化底层分词器并重新加载词性表 |
| `posseg.dt` | 默认实例 | 包装`jieba_rapid.dt`的默认词性分词器 |
| `posseg.initialize` | `initialize(dictionary=None)` | 等价于`posseg.dt.initialize` |

`pair`对象提供：

- `word`与`flag`属性。
- `str(pair)`返回`词语/词性`，`repr(pair)`返回`pair('词语', '词性')`形式。
- 可迭代解包为`(word, flag)`。
- 支持按`word`比较大小、与同类对象按`word`和`flag`判等，以及按`word`计算哈希。
- `encode(arg)`返回`词语/词性`字符串的指定编码字节。

行为要点：

- `posseg`的全局`cut`与`lcut`在`use_paddle=True`且本地ONNX模型已启用时调用本地模型；空文本返回空结果。
- `POSTokenizer`读取`cut_for_search`、`lcut_for_search`、`tokenize`属性时会抛出`NotImplementedError`。搜索子词与字符位置能力由底层`Tokenizer`提供，不属于词性分词器公开接口。
- `POSTokenizer`会把底层分词器的`user_word_tag_tab`同步到词性表；同步后底层分词器的`user_word_tag_tab`被清空，避免重复覆盖已有词性。
- `POSTokenizer.word_tag_tab`支持赋值、更新、`pop`、`popitem`、清理与`setdefault`，修改会立即影响后续词性标注。
- 当包装的分词器使用自定义词典时，`POSTokenizer`从该词典的二进制内容加载词性表；使用默认词典时加载内置词性表。
- `posseg`的模型表和`finalseg`的模型参数都按需从包内二进制资产加载，可通过模块属性访问。

## finalseg未登录词识别

| 接口或属性 | 说明 |
|---|---|
| `finalseg.cut(sentence)` | 生成器，使用HMM识别连续单字片段与英文数字片段 |
| `finalseg.viterbi(obs, states, start_p, trans_p, emit_p)` | 返回最大概率与对应状态路径 |
| `finalseg.add_force_split(word)` | 把词加入强制拆分集合 |
| `finalseg.Force_Split_Words` | 强制拆分词集合，默认空集合 |
| `finalseg.load_model()` | 返回`start_p, trans_p, emit_p`三个字典 |
| `finalseg.start_P`、`trans_P`、`emit_P` | 按需加载的HMM参数 |
| `finalseg.MIN_FLOAT` | 未登录字符的概率下界 |
| `finalseg.PrevStatus` | 状态前驱表，取值为`B`、`M`、`E`、`S` |
| `finalseg.PROB_START_P`、`PROB_TRANS_P`、`PROB_EMIT_P` | 兼容常量文件名 |

`finalseg.cut`接受`str`或字节；字节按顶层规则解码。空字符串返回空生成器。强制拆分集合由`del_word`和`add_word(word, 0)`自动维护；用户直接调用`add_force_split`时只修改集合，不会自动修改主词典。

## 日志、并行与ONNX开关

| 接口 | 说明 |
|---|---|
| `setLogLevel(log_level)` | 修改顶层`default_logger`与兼容模块日志器的级别 |
| `set_parallel(enabled=True, threads="auto")` | 设置默认分词内部并发开关与线程策略 |
| `get_parallel_config()` | 返回`{"enabled": ..., "threads": ..., "progress": False}` |
| `cut_parallel` | 批量并发分词，见`parallel.md` |
| `lcut_parallel` | `cut_parallel`的别名 |
| `enable_parallel(processnum=None)` | 旧进程池接口，非Windows平台可用 |
| `disable_parallel()` | 关闭进程池并恢复顶层`cut`与`cut_for_search`别名 |
| `enable_paddle()` | 尝试启用内置本地ONNX词法分析，成功返回`None`，失败静默返回`None` |
| `check_paddle_install` | 状态字典，键`is_paddle_installed`表示本地模型是否可用 |

`enable_paddle`只检查`onnxruntime`与`numpy`能否导入，以及内置预测模块是否可加载；不会自动安装依赖，也不会导入外部深度学习框架。`use_paddle=True`在未启用时与普通分词完全一致。

## 返回值与序列化约定

- 分词函数返回字符串列表或字符串生成器，不返回带位置的元组。需要位置时使用`tokenize`，需要词性时使用`posseg`。
- `withWeight=True`的关键词接口返回`(词语, 权重)`列表；权重是排序用的浮点数，不是严格概率，跨语料或跨分词器不可直接比较绝对值。
- 所有生成器都是惰性求值。执行过程中若修改共享词典，后续产出的词可能反映修改后的词典状态，批量测试应避免在迭代中修改共享分词器。
- 默认分词器`dt`在首次需要时自动初始化。读取`FREQ`、`total`或调用`get_DAG`前如果尚未初始化，可按需调用`check_initialized()`，也可直接调用`initialize()`。
