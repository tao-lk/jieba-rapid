# 常见问题与诊断顺序

## 安装、导入与版本

| 现象 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: jieba_rapid` | 未安装或源码目录未加入路径 | 执行`pip install jieba-rapid`，或将仓库根目录加入`PYTHONPATH`，不要只加入包目录本身 |
| 版本号与预期不一致 | 命中旧源码、旧轮子或同一进程中的模块缓存 | 输出`jieba_rapid.__version__`、`jieba_rapid.__file__`与`sys.executable`，安装后开启新进程复验 |
| 导入时报核心扩展缺失或加载失败 | 当前平台没有匹配轮子或扩展文件损坏 | 确认平台轮子标签；Windows x64使用`cp38-abi3-win_amd64`，其他平台从源码构建 |
| 安装升级后旧进程仍用旧行为 | Python已缓存旧模块 | 关闭旧进程或开启新进程测试 |
| skill目录没有更新 | 同步逻辑按版本号跳过，或环境变量关闭了同步 | 检查`JIEBA_RAPID_NO_SKILL`，或调用`jieba_rapid._skill_install.install(jieba_rapid.__version__, force=True)` |
| 不希望自动写入用户目录 | 导入时会自动同步随包skill | 设置环境变量`JIEBA_RAPID_NO_SKILL=1`，需要时手动复制`jieba_rapid/skills/jieba-rapid` |

## 日志与启动输出

默认日志器级别为`WARNING`，词典初始化、默认分词与命令行的普通调用不输出加载日志，也不写`jieba.cache`。如果希望查看调试日志，调用：

```python
import logging
import jieba_rapid as jieba

jieba.setLogLevel(logging.DEBUG)
```

需要静默时把日志级别设为`60`，或在命令行传入`-q`。旧的`setLogLevel(60)`调用仍然有效。不要通过删除日志处理器的方式静默，因为同一进程后续重新配置日志时可能失效。

## 分词与位置

| 现象 | 原因 | 处理 |
|---|---|---|
| 返回对象是生成器，读取一次就为空 | `cut`与`cut_for_search`按原接口返回生成器 | 使用`lcut`、`lcut_for_search`或显式`list(cut(...))`，并确保只消费一次 |
| 传入字节给`tokenize`报错 | `tokenize`要求Unicode字符串 | 先解码为`str`，或改用`lcut`后按原文本自行定位 |
| UTF-8字节解码失败 | 输入不是UTF-8 | 库按UTF-8优先、GBK回退并忽略坏字节；需要严格控制编码时先自行解码 |
| 关闭HMM后分词结果改变 | 未登录词识别被关闭 | 需要保持默认行为时传`HMM=True`；需要词典精确切分时才关闭HMM |
| 搜索模式没有输出短的二字词 | 只有主词长度大于2才枚举子词 | 这是与jieba一致的规则；短词剪枝只是等价省略，不改变输出 |
| 长文本耗时波动大 | 自动并发阈值与线程数受文本块和字节数影响 | 记录输入字节数、顶层文本块与逻辑核心数，必要时显式传`threads`对照 |
| 自定义分词器性能与预期不同 | 覆盖`cut`或`lcut`后会走Python回退路径 | 确认是否真的需要覆盖方法，或直接使用`Tokenizer`与词典配置 |

## 词典与词性

| 现象 | 原因 | 处理 |
|---|---|---|
| 用户词典加载后词性没有立即出现在词性标注中 | 词性表按需同步 | 调用了`posseg.cut`或`lcut`后会自动同步`user_word_tag_tab`；直接检查词性表时先调用`makesure_userdict_loaded` |
| 直接给`FREQ`赋值后`total`不匹配 | `FREQ`赋值只修改单条词频，不调整总词频 | 需要同步总词频时用`add_word`；确需直接写`FREQ`时记录并同步维护`total` |
| `del_word`后无法恢复 | 删除会将词频设为0并加入强制拆分集合 | 重新`add_word`恢复词频，并从`finalseg.Force_Split_Words`中移除该词 |
| 自定义词典编码报错 | 词典必须是UTF-8 | 转换编码后重试；错误信息会包含文件名与行号 |
| 自定义词典行被跳过 | 空行会跳过，词性只接受小写字母 | 按`词语 词频 词性`格式准备，词频必须是整数 |
| 修改词典后词性标注仍使用旧词性 | 自定义词典更换后未重新初始化词性分词器 | 调用`POSTokenizer.initialize`或重新创建`POSTokenizer` |
| `set_dictionary`后分词仍用旧词典 | 该方法只设置路径并把`initialized`设为`False` | 后续分词会按需重新加载；也可以显式调用`initialize()` |
| `suggest_freq`调了结果不变 | 未传`tune=True`或HMM把单字重新合并 | 传`tune=True`写入词频；改用`HMM=False`排除未登录词识别影响 |
| 自定义词典时词性表与主词典不一致 | 主词典与词性表来自不同文件 | 让自定义词典包含完整词性列，或创建后单独调用`load_word_tag` |

## 关键词与特征词抽取

| 现象 | 原因 | 处理 |
|---|---|---|
| 找不到摘要生成函数 | `analyse`只公开关键词与特征词接口，没有独立摘要方法 | 使用`extract_tags`或`textrank`获取关键词，再按业务需求生成摘要 |
| `allowPOS`为空但`withFlag=True`没有返回`pair`对象 | 与jieba一致，`withFlag`只在启用词性过滤时返回词性对象 | 同时传入非空`allowPOS`，或在返回词语后自行调用`posseg` |
| `textrank`结果词性单一 | 默认只允许`ns`、`n`、`vn`、`v`且过滤单字词 | 显式调整`allowPOS`与停用词，检查结果是否符合研究问题 |
| 停用词文件设置后不生效 | 路径相对当前工作目录，文件不存在会抛出异常 | 使用绝对路径或确认工作目录，确认文件为UTF-8且每行一个词 |
| 自定义IDF后结果变化 | 缺失词使用IDF中位数，文件格式错误会加载失败 | 检查每行`词语 数值`与空格数量，记录`median_idf` |
| 自定义IDF后速度变慢 | 自定义IDF不使用内置Rust快速路径 | 需要速度时使用内置IDF；需要自定义IDF时接受Python回退路径 |
| `topK=None`返回很多结果 | `topK`为假值时返回全部候选 | 需要限制数量时传入正整数 |
| 权重被当作概率解释 | TF-IDF与TextRank权重是排序分数 | 只用于排序，不直接解释为概率 |

## 并行、批量与进度条

| 现象 | 原因 | 处理 |
|---|---|---|
| 单条文本没有加速 | 文本字节数低于自动阈值或顶层文本块不足2个 | 这是按实测设置的串行区间；需要对比时用`parallel=False`与自动模式分别计时 |
| `cut_parallel`在Windows报进程池错误 | 调用的是旧接口`enable_parallel` | 改用`cut_parallel`或`lcut_parallel` |
| `cut_parallel`默认输出进度条 | `progress`默认是`True` | 日志采集、管道与服务中传`progress=False` |
| 自定义分词器调用`cut_parallel`没有进度条 | 自定义分词器走Python线程池兼容路径 | 需要原生进度条时使用默认分词器与默认`Tokenizer` |
| 传入单条文本返回嵌套列表 | 批量接口始终返回按输入分组的列表 | 单条文本使用`lcut`，或取`cut_parallel(text)[0]` |
| `threads`传入`True`或`False`报错 | 布尔值不被接受为线程数 | 传入`"auto"`或正整数 |
| `use_paddle=True`时批量走兼容路径 | 本地ONNX模式使用逐篇调用线程池 | 需要Rust批量路径时保持`use_paddle=False` |
| 自动并发下自定义词典结果与串行不一致 | 并发路径与共享词典在测试过程中被修改 | 避免在并发任务执行期间修改共享词典；先在任务开始前完成词典加载 |

## 本地ONNX词法分析

| 现象 | 原因 | 处理 |
|---|---|---|
| 调用`enable_paddle`后`use_paddle=True`仍走内置分词 | 缺少`onnxruntime`、`numpy`或模型加载失败 | 安装`jieba-rapid[lac]`，检查`jieba_rapid.check_paddle_install["is_paddle_installed"]` |
| 以为安装了PaddlePaddle | 函数名是历史兼容名，实际使用本地ONNX模型 | 不需要安装PaddlePaddle，按可选依赖安装即可 |
| ONNX结果与内置词典结果不一致 | 模型词表、训练领域与分词规则不同 | 不要混用两种模式的对照结论；固定模式与样本后再比较 |
| 首次调用较慢 | 模型推理初始化需要时间 | 在正式计时前预热一次，并分别记录初始化耗时与稳态耗时 |
| 空文本或纯空白输入返回空列表 | 本地模型按句子切分，空白与空串没有词性片段 | 与原接口一致，调用方自行处理空结果 |

## 随包skill同步

| 现象 | 原因 | 处理 |
|---|---|---|
| 用户目录没有skill | 同步失败被吞掉，或设置了`JIEBA_RAPID_NO_SKILL` | 检查用户目录权限与环境变量，显式调用`_skill_install.install` |
| 修改skill后同版本不覆盖 | 同步判据是版本号 | 提升包版本，或调用`install(version, force=True)` |
| skill目录中自己放的附件消失 | 正常情况下只逐文件覆盖，不删除额外文件 | 确认是否使用了外部工具清理目录；同步实现不会删除目标目录中的额外文件 |
| 同步目标位置不明确 | 默认写入`~/.agents/skills/jieba-rapid` | 调用`skill_source()`查看包内源目录，调用`install(..., dest_root=目录)`指定根目录 |

## 排障顺序建议

1. 输出`jieba_rapid.__version__`、`jieba_rapid.__file__`、`sys.executable`与操作系统信息。
2. 用最小句子确认默认分词、`HMM=False`、`posseg.lcut`与`analyse.extract_tags`是否分别正常。
3. 检查是否覆盖了`Tokenizer.cut`或`lcut`，以及是否使用了自定义词典或自定义IDF。
4. 涉及并发时记录输入字节数、任务数、线程配置与`progress`参数，并用`parallel=False`做基线。
5. 涉及本地ONNX时检查可选依赖与启用状态，并与内置模式分开计时、分开核对结果。
6. 检查日志级别、环境变量`JIEBA_RAPID_NO_SKILL`与用户目录写权限。
7. 仍无法定位时构造最小复现，不要直接把生产语料或凭据写入问题记录。
