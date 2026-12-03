# NCQL 桥梁问答系统 — 长期约定

## 用户硬性要求

- **一定要考虑到用户问到的任何问题。** 用户每提出一个问法或指出一个错误答案，必须先原样复现，定位解析/口径/SQL 的原因，修复后做全量回归，并重启网页服务；不能直接说“不支持”或给一个看似合理的默认结果。
- 回答中不要展示 `project_code='NCQL'` 或“在记录中，”这类前缀；但 SQL 里必须始终保留该限定。
- 无关问题统一回复：`我还在学习中，请不要问与本项目无关的问题。` 但不带“桥”字的本项目统计问法（如“正常数量有多少个”）必须放行。
- 无法理解的**相关**问题要给澄清提示（如“请告诉我是哪座桥”“请说明想统计什么”），不要静默返回全部记录或错误数字。

## 业务口径（不可混用）

- 异常 / 不正常 = `fields ? 'insarImage'`（InSAR 形变异常），当前 1637 座。
- 正常 / 无异常 = 没有 `insarImage`，当前 314 座。
- 有问题 / 隐患 / 病害 / 危险 / 风险 / 缺陷 / 损毁 / 不合格 = `fields.hiddenLevel >= 1`，当前 14 座。
- 没有问题 / 无隐患 / 合格 / 已修复 / 无病害 = `hiddenLevel < 1`，当前 1937 座。
- 已核查 = `review IN (1,2)`，1951 座；未核查 = `review` 为 NULL 或不在 1/2，0 座。
- 坐标字段是 `center`（PostGIS geometry），用 `ST_AsText(center)` 转成“经度/纬度”。
- 管理人员/负责人以 `public.important_target.fields->>'管护联络人'` 为准（另有 `联络电话`），`quick_reporting.fields->>'managerName'` 只作兜底。两表按 `quick_reporting.fields->>'bridgeCode' = important_target.fields->>'桥梁编号'` 一对一关联，NCQL 均为 1951 条。“某人管理/负责/管护哪些桥梁”必须按人名精确过滤；查不到的人返回 0，不能退化为全量列表。当前凌新辉 8 座、黄讯 6 座、肖秋明 4 座。
- important_target 还是静态属性的权威来源：村/乡镇/县市区/地理位置、建设年份、整治方案/进度/预算、隐患程度、结构材料/类型、交通系统桥梁、是否废弃、问题描述。详情优先展示这些字段。但异常/隐患/核查/区县/数量等统计口径仍只按 quick_reporting 计算，未被 important_target 改变。
- 属性筛选：隐患等级、处置方案、建成年代、创建年份都从 `fields` JSON 或 `created_at` 精确过滤。
- **区县归属以编号前缀为准**：`code` 第 3 段前两位是区县缩写（SF=石峰区、HT=荷塘区、TY=天元区、LS=芦淞区、LK=渌口区、LL=醴陵市、YL=炎陵县、CL=茶陵县、YX=攸县）。部分记录 address 被错填（如 3 条 SF 前缀填成雨花区/荷塘区），所以地区筛选必须“地址 LIKE 区县% OR code LIKE '%-前缀%'”。石峰区正确数量 16（按地址只有 13）。映射由 `train` 从数据多数投票生成到索引 `city_prefixes`。

## 架构决定（2026-12-02）

- **规则优先 + 本地 Ollama 模型兜底 + 参数化 SQL 执行层**；不改向量检索/RAG。
- 用户最初选“保持现状”，后改主意要求升级；确认策略为“LLM 兜底”，接口为“本地 Ollama”。
- 理由：用户关心精确统计数字（1637/14/314/0），数字仍全部由 SQL 计算；模型只把中文翻译成结构化条件（JSON），不接触数据库、不生成 SQL，输出经白名单校验后才转成查询条件。
- **兜底触发范围刻意收窄**（2026-12-02 实测后定）：仅 ① 规则走了错别字模糊匹配、② 规则判为范围外但可能是项目新问法 两种情况。普通 list / count / group / need_bridge / need_topic 都不兜底——实测模型会把“异常有哪些”误判无关、“问题有哪些”改错口径、“最近10座异常桥梁”丢失条数限制。规则已精确锁定桥名时禁止模型覆盖。
- 环境：Ollama 0.40.19（winget 装，`--source winget`），模型 `qwen2.5:3b`（1.9GB）；服务 127.0.0.1:11434，开机自启。本机 GPU 为 GTX 1660 SUPER 6GB，7B q4 是显存天花板。
- `python main.py train` 只重建桥名/编号/区域/区县前缀索引，不是模型训练，无需反复运行。

## 大模型接入（2026-12-03 起）

- **配置文件在 `config/llm.yaml`**，改 `active` 一行即可切换服务商（`ollama-local` / `vllm-intranet` / `deepseek` / `none`），不必改代码。
- `provider` 支持 `ollama` 原生协议与 `openai` 兼容协议（vLLM / LM Studio / Xinference / 云端）；`base_url` 带不带 `/v1` 都能自动补全。
- 优先级：`QA_LLM_*` 环境变量 > `config/llm.local.yaml`（已 gitignore，放真实密钥）> `config/llm.yaml` > 内置默认。密钥支持 `${QA_LLM_API_KEY}` 插值。
- 诊断命令：`python main.py config` 打印生效 profile、脱敏密钥、服务连通性。
- 模型不可用（连不上/超时/输出非法）一律静默降级回规则结果，绝不让问答失败。

## 架构路线（2026-12-03 老板确认，实施中）

- 方向：**模型只负责理解，代码负责计算**。数字永远由 SQL 算出，模型碰不到 SQL，也碰不到数值。
- 语义层用 YAML 描述「业务概念 → SQL 片段」（如 `hidden: CAST(fields->>'hiddenLevel' AS INTEGER) >= 1`），**不是**「问法 → 意图」映射。加口径只改 YAML，不改 Python。
- 正则解析冻结为**快路径**：命中就直接出结果、不进模型；未命中才进模型慢路径；模型也不确定就反问。不再往正则里加新问法。
- 换模型（3B→7B）只能提升句式理解，**不能替代语义层**——模型本身不认识 `hiddenLevel` / `insarImage` 的口径区分。
- 当前 P0 缺口（待语义层解决）：`按隐患等级统计桥梁` 答错，因为 `engine.build_query` 的 group 分支把分组字段写死成 `region_column`。

## 工作方式

- 每次改动后运行：`python main.py train`（多次确认索引一致）+ 全量中文问句回归 + `python main.py serve --port 8771` 重启。
- 页面地址：本机 `http://127.0.0.1:8771`，局域网 `http://192.168.49.213:8771`；入口 `main.py`，包 `qa_system`。
- Web 服务默认绑定 `0.0.0.0`（`--host` 可改），允许局域网设备访问；Windows 防火墙已加入站规则 `QA Web 8771`（TCP 8771，Domain/Private/Public 放行）。前端 API 用相对路径，换 IP 无需改代码。
- 数据库：`127.0.0.1:5432 / viewer_server / public.quick_reporting`，项目固定 NCQL。
