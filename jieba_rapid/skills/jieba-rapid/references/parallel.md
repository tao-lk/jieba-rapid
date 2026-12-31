# 并行调用、默认并发与进度条

`jieba-rapid`提供三层并发能力：默认单文本内部并发、批量接口`cut_parallel`，以及保留兼容性的进程池接口`enable_parallel`。三者都不改变分词结果，差别在调度方式、线程来源、进度显示与适用场景。

## 默认单文本内部并发

顶层`cut`、`lcut`、`cut_for_search`、`lcut_for_search`与`Tokenizer`实例方法默认带有内部并发配置：

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `PARALLEL_ENABLED` | `True` | 是否允许内部并发 |
| `PARALLEL_THREADS` | `"auto"` | 自动选择线程数或显式正整数 |
| 进度条 | 关闭 | 默认分词不向标准错误输出进度 |
| 可覆盖参数 | `parallel`、`threads` | 单次调用可覆盖全局配置 |

```python
import jieba_rapid as jieba

print(jieba.get_parallel_config())
jieba.set_parallel(True, threads="auto")
print(jieba.lcut("长文本自动并发"))
print(jieba.lcut("本次调用禁用内部并发", parallel=False))
print(jieba.lcut("指定线程数", threads=2))
```

`set_parallel(enabled=True, threads="auto")`接受布尔型`enabled`与`"auto"`或正整数的`threads`。传入`threads=None`时按`"auto"`处理。`enabled`非布尔值抛出`TypeError`，线程数非整数或小于1抛出`ValueError`，线程数为布尔值也按类型错误处理。

### 自动线程规则

默认分词先从文本中切出顶层中文文本块，再按块分配工作线程。线程数由可用逻辑核心数、任务块数与总字节数共同决定：

| 单文本总字节数 | 自动线程上限 |
|---:|---|
| 小于393,216 | 1，直接串行 |
| 393,216至1,572,863 | 可用逻辑核心数与4的较小值 |
| 1,572,864及以上 | 可用逻辑核心数与8的较小值 |

最终线程数不超过顶层文本块数量，也不低于1。字节数按UTF-8编码后的长度计算。顶层文本块少于2个时无法并行拆分，无论文本多长都串行执行。显式传入正整数`threads`会跳过上述自动阈值，但仍受文本块数量限制。

默认并发只拆分同一篇文本内的文本块并合并结果。需要并行处理多篇独立文档时使用`cut_parallel`的批量调度，而不是把列表传给`lcut`。

## 批量接口cut_parallel

```python
import jieba_rapid as jieba

docs = ["我来到北京清华大学", "他来到了网易杭研大厦"]
print(jieba.cut_parallel(docs, threads="auto", progress=False))
print(jieba.lcut_parallel(docs, model=jieba.dt, threads=4, HMM=False, progress=False))
```

签名：

```python
cut_parallel(
    sentences,
    model=None,
    threads="auto",
    cut_all=False,
    HMM=True,
    use_paddle=False,
    progress=True,
)
```

`lcut_parallel`是`cut_parallel`的别名，两者返回类型均为列表的列表，不返回生成器。

### 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `sentences` | 必填 | 可迭代对象，元素为`str`或`bytes`；也支持单独传一条`str`或`bytes` |
| `model` | `None` | `None`使用默认分词器`dt`；可以是`Tokenizer`实例、词典路径或实现`lcut`的对象 |
| `threads` | `"auto"` | `"auto"`或正整数；`None`按`"auto"`处理 |
| `cut_all` | `False` | 是否全模式，仅在默认快速路径与回退的`lcut`调用参数中传递 |
| `HMM` | `True` | 是否启用未登录词识别 |
| `use_paddle` | `False` | 是否使用本地ONNX词法分析，只有启用后有效 |
| `progress` | `True` | 是否显示Rust原生进度条，仅影响默认Rust批量快速路径 |

输入与返回约定：

- 空输入返回`[]`。
- 生成器、元组与列表按迭代顺序收集，返回结果顺序与输入顺序一致。
- 每个元素为`str`或`bytes`，字节按UTF-8优先、GBK回退解码。
- 单条文本会作为只有一个元素的批量处理，返回`[[...]]`形式的列表。
- 传入词典路径时会新建一个`Tokenizer`，初始化发生在实际分词时；传入空文本或标点文本时与普通分词一致，不强制加载词典。
- 自定义`model`只要实现`lcut`即可；传入的对象若既不是`Tokenizer`也不是路径且没有`lcut`，抛出`TypeError`。

### 自动线程规则

批量接口与默认单文本接口共用自动线程探测逻辑，但使用批量阈值：

| 批量总字节数 | 自动线程上限 |
|---:|---|
| 小于32,768 | 1，直接串行 |
| 32,768至999,999 | 可用逻辑核心数与4的较小值 |
| 1,000,000及以上，任务数至少为逻辑核心数的2倍 | 可用逻辑核心数的2倍，上限64 |
| 1,000,000及以上，任务数不足逻辑核心数的2倍 | 可用逻辑核心数 |

最终线程数不超过任务数，也不低于1。总字节数按所有输入字符串的UTF-8字节数求和。`threads`为正整数时跳过自动判断，直接按指定线程数执行，但仍不超过任务数。

### 快速路径与兼容路径

默认分词器且未覆盖`cut`、`lcut`、`use_paddle`未启用时，`cut_parallel`走Rust批量路径：

- 任务收集、线程调度、词典读取与结果合并全部在Rust核心中完成。
- 进度显示由Rust线程负责，刷新间隔为50毫秒，不依赖`tqdm`或Python回调。
- 当自动规则判定为单线程且`progress=False`时，直接在调用线程执行，不创建额外工作线程。
- 分词阶段释放Python全局解释器锁，其他Python线程可以与核心计算重叠执行。

以下情况走Python线程池兼容路径：

- `model`是自定义分词器，或`Tokenizer`实例覆盖了`cut`或`lcut`方法。
- 启用`use_paddle`且本地ONNX模型处于可用状态。
- `model`是只实现`lcut`的外部对象。

兼容路径使用`concurrent.futures.ThreadPoolExecutor`，按`threads`配置创建线程，并在每个线程中调用`model.lcut`。该路径不显示Rust进度条，`progress`参数不产生可见进度输出。默认`use_paddle=False`且使用默认分词器时始终走Rust快速路径。

### 进度条行为

```python
docs = ["第一篇小说文本", "第二篇小说文本"]
jieba.cut_parallel(docs, threads=2, progress=True)
jieba.cut_parallel(docs, threads=2, progress=False)
```

- 进度条默认开启，写入标准错误流；标准输出只包含分词结果。
- `progress=False`完全关闭进度输出，适合日志采集、管道处理与批量服务。
- 进度条由Rust原生实现，不导入第三方进度库，也没有Python层回调开销。
- 兼容路径不显示进度条。需要进度显示时应使用默认分词器与默认`Tokenizer`实例。

## 旧的进程池接口

`enable_parallel(processnum=None)`保留jieba原接口，使用`multiprocessing.Pool`并行处理按行切分后的文本，并把顶层`cut`与`cut_for_search`替换为进程池版本。行为约束：

- 仅在非Windows系统可用；Windows平台调用会抛出`NotImplementedError`。
- 只作用于默认`dt`与顶层函数，不适用于自定义`Tokenizer`实例。
- 未传入`processnum`时使用`multiprocessing.cpu_count()`。
- 进程池按换行符拆分文本，每个进程独立处理一行。
- `disable_parallel()`关闭进程池并把顶层`cut`与`cut_for_search`恢复为默认分词器的方法。

跨平台批量并发应使用`cut_parallel`。`enable_parallel`主要用于保持与旧代码的接口兼容。

## 选择建议

| 场景 | 推荐入口 | 原因 |
|---|---|---|
| 单次短文本 | `lcut(text)` | 自动阈值会保持串行，不产生线程开销 |
| 单篇长文本 | `lcut(text)`或`lcut(text, parallel=False)` | 默认自动并发；需要确定串行耗时时显式关闭 |
| 多篇独立文档 | `cut_parallel(docs, threads="auto")` | Rust批量调度，避免逐篇调用开销 |
| 需要干净日志 | `progress=False` | 进度条写入标准错误，关闭后无额外输出 |
| 自定义分词器批处理 | `cut_parallel(docs, model=custom, progress=False)` | 走兼容路径，结果与逐篇调用一致 |
| 固定线程复现 | `threads=4` | 跳过自动阈值，实际线程数受任务数限制 |
| 旧代码迁移 | `enable_parallel`与`disable_parallel` | 仅POSIX平台可用，Windows会报错 |

## 并发正确性检查

修改并发阈值、核心实现或进度条后至少验证：

1. `cut_parallel`在`cut_all`与`HMM`四种组合下与逐篇`lcut`完全一致。
2. 传入生成器、字节文本、单条文本与空列表时顺序和返回类型正确。
3. 用户词典、强制拆分词与自定义词典在并发路径与串行路径结果一致。
4. `parallel=False`、`set_parallel(False)`与正整数`threads`均按预期生效。
5. 默认分词不产生标准错误输出，`cut_parallel(progress=False)`不产生进度输出。
6. 小文本仍走串行，大文本在阈值以上获得并发收益；报告耗时同时记录线程数、输入字节数与任务数。
