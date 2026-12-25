# 以图搜图（image_search）

> 一句话：给机器人发张图，帮你查「这是谁 / 出自哪部作品 / 谁画的 / 原图在哪 / 这是什么梗」。

| 项目 | 内容 |
|---|---|
| 插件名 | 以图搜图 |
| ID | `image_search` |
| 版本 | 2.5.0 |
| 作者 | znq19 |
| 适用框架 | KiraAI `>=2.6.1`（已在 **v3.5.2 / v3.5.3 / v3.5.4** 真实加载器实测通过） |

---

## 一、这个插件能干什么？

机器人收到图片后，普通做法是「让 AI 自己看图猜」，很容易把角色名、作品名编错。
本插件把图片发给多个识图/搜索服务，拿回**真实网页里的标题、角色、画师、作品、出处链接**，再交给主 LLM 或用户。

| 引擎 | 擅长什么 | 要 Key | 默认 |
|---|---|---|---|
| **SauceNAO** | 二次元插画：Pixiv 出处、画师、角色、作品条目 | 要（免费注册） | 开（没填自动停用） |
| **IQDB** | Danbooru / Gelbooru 等图库匹配 | 不要 | 开（只命令通道） |
| **trace.moe** | 动画截图：出自哪部番、第几集 | 不要 | 开（搜番专用） |
| **百度识图** | 中文互联网：表情包、梗图、抖音/微博/B站来源 | 不要 | 开 |
| **Yandex 识图** | 俄语区/外网索引，人物/角色补充 | 不要 | 开 |
| **DeepSeek 智搜** | `deepseek_web_search`：模型自主联网图搜 + 成文 + 引用 | 要（只计 token） | 开（没填自动停用） |
| **DeepSeek 图搜（Search API）★推荐** | `/v1/tools/search` `image_to_image`：快速结构化来源（title/url/score/摘要） | 要（0.005 元/次成功且有结果） | 开（没填自动停用） |
| **Gemini 谷歌AI搜索** | Gemini + Google Search grounding | 要（有免费额度） | 开（没填自动停用） |
| **千问图搜图（不推荐）** | 阿里云百炼图搜图，慢且按次收费 | 要 | 开（没填自动停用） |
| **Google Lens（SerpApi）** | 通用图片、实物、网页来源 | 要（100次/月免费） | 关 |

> 不填任何 Key 也能用：百度 / Yandex / IQDB / trace.moe 四个免 Key 引擎。
> **命令直达（`/搜图`、`/搜番`）默认关闭**，需在 WebUI 打开；LLM 工具默认开启。

**DeepSeek 双引擎分工（互不替代）：**
- `[DeepSeek 智搜]`：`deepseek-flash + deepseek_web_search`，模型自主联网搜索后**写成结论**并带引用；服务端搜索免费，只算 token。
- `[DeepSeek 图搜]`：Search API `POST /v1/tools/search`，只返回**真实网页来源列表**（`score / title / url / snippet / 摘要`），1 秒级；由主 LLM 或 DeepSeek 智搜成文。
- **不做任何“无搜索解读”**；两者默认都开，可各自单独关闭。

---

## 二、两种用法

### 用法 1：命令直达（0 主 LLM token）

先在 WebUI → 插件 → 以图搜图 → 「命令直达」里打开「启用搜图命令」。

```
/搜图          # 全部引擎（先发快引擎结果，慢引擎稍后补发，不丢引擎）
/搜番          # 只跑 trace.moe（动画截图）
```

命令后可直接带图，或回复一条带图消息。命令处理在后台执行，不占用 KiraAI 消息处理管线；支持 `allowed_users` 白名单。

### 用法 2：LLM 工具（自动）

插件注册两个工具：
- `search_image`：用户问「这是谁 / 什么角色 / 原图 / 画师 / 出处 / 来源」时必须调用（工具描述与提示词会要求）。
- `search_anime`：动画截图问出处/第几集时调用（trace.moe）。

支持 QQ 图片与 **Sticker（动画表情/表情包）**；工具结果由主 LLM 阅读并回答。
工具通道总预算默认 45 秒（会按框架 `tool_call_timeout - 5` 自动收紧）；超时按引擎逐个中止并返回已有结果，不会卡死。

---

## 三、安装

1. 把插件文件夹放到 `KiraAI/data/plugins/image_search/`（包含 `main.py`、`manifest.json`、`schema.json`、`requirements.txt`、`README.md`）。
2. 重启 KiraAI 或在 WebUI 重载插件；依赖 `httpx`、`Pillow`（框架已带）。
3. 打开 **WebUI → 插件 → 以图搜图** 配置。

---

## 四、配置要点

### 基础

| 配置 | 默认 | 说明 |
|---|---|---|
| `max_results` | 5 | 每个引擎返回/展示条数 |
| `timeout` | 20 | 单个引擎 HTTP 超时（秒） |
| `tool_search_budget` | 45 | 工具通道总预算（含取图与所有引擎，自动钳到框架超时内） |
| `fast_engines_first` | **关** | 默认所有引擎都跑、不丢来源；开启后工具通道在强命中时跳过 Yandex/千问/IQDB 等慢引擎 |
| `cache_days` | **0** | 默认不缓存（不读不写不算 md5）；填 >0 才开启安全正缓存（见下） |
| `enable_min_sim` / `min_similarity` | 开 / 40 | 只作用于 SauceNAO/IQDB/trace.moe 的相似度阈值；不影响 Search API 原始 score |

### DeepSeek 智搜（web_search 联网成文）

| 配置 | 默认 | 说明 |
|---|---|---|
| `enable_deepseek` | 开 | `deepseek-flash + deepseek_web_search` 成文通道 |
| `deepseek_key` | 空 | platform.deepseek.com 创建 |
| `deepseek_model` | `deepseek-flash` | 官方填 `deepseek-flash` |
| `deepseek_base_url` | `https://api.deepseek.com` | 兼容第三方 OpenAI 端点（`/v1`、完整 `/chat/completions` 均可） |
| `deepseek_extra_headers` / `deepseek_extra_body` | `{}` | 第三方端点额外参数 |
| `deepseek_timeout` | 60 | 工具通道自动钳到 50 秒 |
| `deepseek_in_tool` | 开 | 工具通道也跑 DeepSeek 智搜 |
| `deepseek_require_search` | 关 | 仅 DeepSeek 智搜：未触发服务端图搜时是否丢弃；默认保留并标注「未使用在线搜图，仅供参考」 |

### DeepSeek 图搜（Search API）

| 配置 | 默认 | 说明 |
|---|---|---|
| `deepseek_search_enabled` | 开 | 启用 Search API `image_to_image` |
| `deepseek_search_base_url` | `https://api.deepseek.com` | 独立 Base URL，自动补 `/v1/tools/search` |
| `deepseek_search_top_n` | **5** | 展示给主 LLM 的条数（1–10）；实际请求 `count = max(10, top_n*2)`（同价多取候选；`count` 不影响计费） |
| `deepseek_search_timeout` | 20 | 总预算（含 1 次 408/429/5xx 重试） |
| `deepseek_search_in_tool` | 开 | 工具通道也跑 |

- 请求：`POST /v1/tools/search`，`type=image_to_image`，`image.base64`（纯 Base64），`need_content=false`（不返回网页正文，仍保留 `snippet` 与 600–800 字 `summary`）。
- 输出：`[DeepSeek 图搜] N条（score 0-3）:`，**全部列出 top_n 条**，不按分数分类、不写“置信/强相关/优质”等判断；原始 `score` 供参考。
- 计费（官方 2026-12 页面）：**Search API（文本与图片搜索）每 1,000 次成功请求 5 元 = 0.005 元/次**；只有 HTTP 200 且 `results` 非空才计费；失败、无结果、超时不计费；QPS 100。**模型调用触发的服务端搜索自 2026-11-18 起免费，只算 token**。

### 百度识图

- `same` 卡片：显示 `来源: 「标题」 — website URL` + `摘要`。
- `simipic` 卡片：百度 API 本身不返回标题/摘要；`baidu_fetch_titles`（默认开）会并发抓 `fromUrl` 页面 `<title>`（3 秒超时、最多 5 条、过滤通用错误页），有标题显示 `「页面标题」 — URL`，抓不到只显示 URL。
- 不再只显示域名，不再输出重复的“域名 + URL”组合。

### SauceNAO

- 结果按 `similarity` 降序排序后再取 `max_results`；`saucenao_merge_versions` 聚合同作品版本。
- **无 `ext_urls` 的条目照常展示**（标题/画师/作品/章节等有效信息），只是不写“无外链”；有 `ext_urls` 的条目附 URL（最多 3 个，` | ` 分隔）。
- `data.source` 以 `条目:` 展示，仅当不重复包含在标题里时追加。
- 无“中置信/低置信”文案。

### 其它

- **千问图搜图**：`qwen_timeout` 默认 180，命令通道慢引擎补发；工具通道默认不跑（`enable_qwen_in_tool` 可开）。
- **Google Lens**：`enable_serpapi` 默认关。
- **命令转发**：`send_forward` 默认开（仅 QQ 系）、`forward_timeout` 默认 60 秒、`forward_timeout_fallback` 默认开：转发超时（可能已送达）不再换 action/fmt 重试，默认发一次纯文本兜底；关闭后超时不再补发。
- **配置项总数**：58 项（schema 自动生成）。

---

## 五、输出格式（给主 LLM 的 `search_image` 结果）

- 头部：`以图搜图结果（真实网页；score 0-3 为搜索相关性分数；以下仅为线索，请结合多引擎与来源判断）：`
- `[DeepSeek 智搜]`：模型成文（≤420 字）+ 最多 1 条不与图搜重复的来源；未触发搜索时提示。
- `[DeepSeek 图搜]`：`N条（score 0-3）` 全列 top_n；前 2 条附摘要；URL 去 `utm_*` 跟踪参数。
- `[百度识图]`、`[Yandex]`、`[Gemini谷歌AI搜索]`、`[千问图搜图]`、`[Google Lens]`、`[trace.moe]`、`[SauceNAO]`、`[IQDB]`：全部带真实 URL 内联。
- 尾部：`以上仅为搜索线索，请结合来源内容与多引擎交叉判断；不确定就直说，不要编造。`
- 不出现 `x置信 / 无外链 / 没有强相关结果 / 优质` 等措辞；不把引擎状态行塞给主 LLM（仍写日志）。

---

## 六、缓存与性能

- **默认 `cache_days=0`**：不读/不写缓存文件、不使用缓存、不做负缓存（宁可多付一次搜索，也不缓存可能错误的结果）。
- 手动开启 `cache_days>0` 时：
  - 只缓存“本轮实际尝试的引擎全部成功、无异常”的完整结果；部分失败不写；
  - 缓存键 = md5 + 引擎集合/通道 + 配置指纹（版本、引擎开关、模型、条数、阈值等）；改配置自动失效；
  - 条目严格校验（版本/ts/结构），坏条目/历史缓存忽略；
  - `asyncio.to_thread` + 临时文件 + `os.replace` 原子写；
  - URL 图有 10 分钟 URL→md5 LRU，命中缓存时 0 下载。
- **取图**：统一单次取图（URL 直连一次/回退 `to_path`），本地算 md5；修复此前开缓存时 URL 双下载；大小上限 32 MiB；魔数校验 JPEG/PNG/GIF/WebP/BMP。
- **压缩**：JPEG/PNG 小图保持原样不重编码；需缩放/>2MB/WebP/GIF/BMP 时转 JPEG（q88，1024 长边，GIF 取首帧）；三个视觉引擎共享一次变体，`asyncio.to_thread` 不阻塞事件循环。
- **并发**：所有引擎并行；每引擎 `wait_for` 硬超时 + 工具全局 deadline；命令后台任务受信号量限制（4 并发）、done callback 自清理、`terminate` 取消回收。
- **安全**：`file_path` 允许任意目录（支持用户自定义/挂载路径），但必须是真实图片（JPEG/PNG/GIF/WebP/BMP 魔数校验）且 ≤32 MiB；自定义 `--data` 目录会正确映射；非图片/超限文件拒绝，防止本地配置文件/密钥外传。

---

## 七、常见问题

**Q：为什么 SauceNAO 有的条目没有链接？**
A：SauceNAO 的 H-Misc（nhentai/E-Hentai）等索引不返回 `ext_urls`；条目仍保留（含标题/画师/作品名），所以照常展示，只是不写“无外链”。有 `ext_urls` 的 MangaDex/Pixiv/FAKKU/Madokami 等会给链接。

**Q：百度相似图为什么没有标题？**
A：百度 `simipic` 接口本身只返回 `fromUrl/thumbUrl/objUrl`，没有标题或摘要；开启 `baidu_fetch_titles` 会抓来源页 `<title>`，抓不到只显示 URL。百度返回 `same` 卡片时直接用其标题+摘要。

**Q：DeepSeek 图搜和智搜选哪个？**
A：默认两个都开：智搜负责搜索后成文（web_search 通道，搜索免费只算 token），图搜负责更快/更多的结构化来源（Search API，0.005 元/次成功且有结果）。互不替代。图3那种没有公开索引的漫画页两者都可能找不到；此时会如实说不确定，不硬编。

**Q：会不会缓存错误结果？**
A：默认不缓存；开启后也不缓存部分失败/异常结果，不做负缓存；配置变化自动失效；坏缓存自动忽略。

**Q：老用户升级后，Search API 会自动开吗？配置在哪改？**
A：会自动补齐并默认开启：`deepseek_search_enabled=true`（独立于 `enable_deepseek`，该开关只控制 DeepSeek 智搜）、`deepseek_search_in_tool=true`、`deepseek_search_top_n=5`、`deepseek_search_base_url=https://api.deepseek.com`、`deepseek_search_timeout=20`。WebUI 的 DeepSeek 配置组里都能看到并修改（已有配置文件缺这些键时，KiraAI 加载插件会自动补默认值并写回，不覆盖已有值）；不想用 Search API 关掉 `deepseek_search_enabled` 即可；若只不想在工具通道跑，可关 `deepseek_search_in_tool`（注意它与 `deepseek_in_tool` 独立，升级后建议按需确认）。`need_content` 固定为 `false`（只取 snippet/摘要，省流量/Token），不是隐藏配置。

**Q：为什么命令结果分两条消息？**
A：`/搜图` 先发快引擎结果，慢引擎（Yandex/千问/IQDB）在后台补发；不会丢引擎、不阻塞其它消息。设置 `fast_engines_first` 可让工具通道在强命中时跳过慢引擎（默认关）。

**Q：转发超时会重复发吗？**
A：超时视为“可能已送达”，不再换 action/fmt 重试（此前最多 4 次 + 降级文本）；默认发一次纯文本兜底以避免吞消息。把 `forward_timeout_fallback` 关掉可彻底避免超时重发。

**Q：怎么设置第三方 DeepSeek 兼容端点？**
A：DeepSeek 智搜用 `deepseek_base_url`（支持 `.../v1` 或完整 `/chat/completions`）+ `deepseek_model` + 额外头/体。第三方通常不支持 Search API，请关闭 `deepseek_search_enabled` 或单独配置 `deepseek_search_base_url`。

---

## 八、给开发者的补充说明

- 框架能力：`@on.im_message(Priority.HIGH)`（命令直达，后台化）、`@on.llm_request()`（仅在实际存在对应工具时注入静态提示，`tools` Prompt 设 `persist=False`）、`@register.tool`（`search_image` / `search_anime`）、`ctx.send_message_chain`（老核心回退 `ctx.message_processor.send_message_chain`）、`ctx.get_plugin_data_dir()`。
- 支持 KiraAI v3.5.2 / v3.5.3 / v3.5.4 真实 `PluginManager` 加载与重载；manifest `core_version: >=2.6.1`。
- 测试：`KIRA_FW=/path/to/KiraAI python3 tests/test_forward_timeout.py`、`KIRA_FW=/path/to/KiraAI python3 tests/test_v250_audit.py`（离线回归：schema、格式、SauceNAO 排序、Search API 请求、Sticker、路径安全、缓存、命令后台、inject、压缩）。
- 真实 API 实测（2026-12-26）：DeepSeek Search API `image_to_image`、DeepSeek 智搜、SauceNAO（含无 ext_urls 行为）、百度（simipic 标题抓取）、Yandex 均通过；图2《异环》安魂曲表情包命中，图3 无可靠出处并如实返回线索。

---

## 九、更新日志

<details>
<summary>v2.5.0（2026-12-26）</summary>

- 新增 **DeepSeek 图搜（Search API）**：`POST /v1/tools/search` `image_to_image`，1s 级结构化来源（score/title/url/snippet/摘要），`deepseek_search_top_n` 默认 5，`need_content=false`，独立 Base URL、超时、工具通道开关；408/429/5xx 重试 1 次。
- 命名：`deepseek_web_search` 输出块为 `[DeepSeek 智搜]`，Search API 为 `[DeepSeek 图搜]`；不做无搜索解读。
- 输出格式重构：去掉 `x置信/无外链/没有强相关结果/优质` 等措辞，只保留原始分数/百分比 + “仅为线索”；去掉 LLM 输出里的引擎状态行；URL 全内联并去 `utm_*`；SauceNAO 的 `source` 以 `条目:` 仅在不重复时展示。
- SauceNAO：按 similarity 降序排序后再截取（修复高相似带链接结果被截掉的 bug）；无 `ext_urls` 条目保留，不再写“无外链”；URL 最多 3 个。
- 百度识图：相似图输出完整 URL；新增 `baidu_fetch_titles`（默认开）best-effort 抓页面标题；`same` 保留标题+摘要。
- 性能：命令通道后台化（不占 `ON_IM_MESSAGE` 信号量）+ 两阶段补发（快/慢，不丢引擎）；工具全局 deadline + 每引擎 `wait_for`；单次取图（修复 URL 双下载）；压缩只缩不放、一次共享、to_thread。
- 缓存：`cache_days=0` 默认不读不写；去掉负缓存；开启后只缓存全成功结果 + 配置指纹 + 版本 + 原子写 + 坏条目容错 + URL→md5 LRU。
- 安全：`file_path` 允许任意目录（支持自定义/挂载路径），但必须是真实图片（JPEG/PNG/GIF/WebP/BMP 魔数）且 ≤32MiB，拒绝非图片/超限文件；自定义 `--data` 路径修正。
- 兼容：Sticker/Image 支持；`ctx.send_message_chain` 优先，老核心回退；`inject` 按工具存在性注入且 `tools` Prompt `persist=False` 防重复；命令事件立即 discard/stop。
- 转发：超时不再换 action/fmt 重试；`forward_timeout_fallback` 默认开（纯文本兜底）。
- 测试：重写 `tests/test_forward_timeout.py`，新增 `tests/test_v250_audit.py`；在 KiraAI v3.5.2/3.5.3/3.5.4 真实加载器通过。

</details>

<details>
<summary>v2.4.2（2026-11-23）</summary>

- 合并转发新增 `forward_timeout`（默认 60 秒，0=框架默认），兼容老核心 `send_action` 无 timeout。
</details>

<details>
<summary>v2.4.1（2026-11-14）</summary>

- 工具描述更新；DeepSeek 提示词通用化；SauceNAO 同作品聚合；引擎字段补全（trace.moe 时间点/中文名、SauceNAO 章节、百度摘要等）。
</details>

<details>
<summary>v2.4.0（2026-11-14）</summary>

- 首个按 KiraAI v3.1.2 完整审计的版本；新增 DeepSeek 官方图搜（web_search）、IQDB 工具通道开关、全平台发送、老配置迁移、缓存修复。
</details>

---

## 十、致谢 / 引擎来源

搜索能力由以下公开服务提供：SauceNAO、IQDB、trace.moe、百度识图、Yandex Images、Google Gemini、阿里云百炼（千问）、DeepSeek（智搜 + Search API）、SerpApi（Google Lens）、litterbox 图床。
各服务的使用条款、免费额度与收费规则以其官网为准；本插件只是调用方，不托管任何图片内容。
