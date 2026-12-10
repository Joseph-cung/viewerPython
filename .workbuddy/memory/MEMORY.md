# NCQL 桥梁问答系统 — 项目记忆

## 硬性要求

- 新问法必须：复现 → 定位 → 修复 → 全量回归 → 重启服务；不允许回答"不支持"。
- 回答文案不展示 `project_code='NCQL'` 等内部前缀；SQL 中必须始终保留该限定。
- 听不懂的相关问题给澄清提示，不静默返回全量或错误数字。

## 业务口径（不可混用）

- 异常 = `fields ? 'insarImage'`（1637 座）；正常 = 无 insarImage（314 座）。
- 有问题 = `hiddenLevel >= 1`（真实库 14 座；本地派生库缺该字段恒为 0，回答附缺口说明）。
- 无问题 = 隐患程度 hiddenDegree=无（314 座）；已核查 = `review IN (1,2)`（1951 座）。
- 管护人/静态属性以 important_target 为准（bridgeCode 关联）；统计按 quick_reporting。
- 区县归属以编号前缀为准，不按地址（SF=石峰区…YX=攸县）。

## 当前架构（2026-12-09 Agent 版）

- 意图理解三要素：当前问题 + 完整对话历史（qa_system/memory.py，6 轮）+ schema 值域卡（schema_card.py）。模型输出结构化 JSON 计划（只选不造），经白名单校验，SQL 由确定性代码拼接；数字永远由 SQL 计算。
- 路由：规则快路径（实体锁定/机械承接/序数导航秒出）→ 追问带指代/追加/取反信号（其中/这些/非/除了）走 agent_plan（模型吃问题+历史+schema 输出合并后完整计划）→ Agent 计划 0 行触发 replan 质检重规划一次 → 无关问题才自由问答。
- Agent 接管必须有 `_needs_history` 闸门：模型判断"是否与历史相关"不可靠，放开会污染独立问题。
- 取反等值条件用 `IS DISTINCT FROM`（补集含 NULL）；模型路径地区过滤必须用 `semantics.dimension("district")` 与规则层同源。
- 值域唯一闸门：vocab.yaml（同义词）+ field_profile.json（画像卡，profile_fields.py 重新生成）；模型输出字段/值全部过白名单。
- 统一入口 `Session.resolve`（命令行与网页共用）；模型不可用静默降级规则，规则+模型都没听懂则反问。
- 回归基线：parse 82/0，--db 101/0/4（hiddenLevel 缺口跳过），check_agent 9/0。改问法先补 tests/cases.yaml。

## 本地数据库

- PostgreSQL 16.10 便携版（C:\Users\RC\pgsql，postgres/airsat_pass，5432/viewer_server）；任务计划程序 `PG_NCQL_QA` 自启，QAWeb8771 托管问答服务（8771，独立于会话）。
- 数据由 important_target.csv 派生：`python scripts/setup_db.py --auto-start`。与线上派生一致（异常 1637/314、核查 1951）。
- 不装 PostGIS，坐标存 text，代码自动兼容 geometry。

## 运维要点

- Clash TUN 代理会劫持发往内网 vLLM（192.168.1.239:4000）的 HTTP：排查兜底失效先 curl 探测再查代理。
- llm.py 新增字段块时严禁把 json_col/json_ok 定义挤到使用之后（NameError 导致兜底静默失败，前科两次）。
- 服务重启：`Stop-ScheduledTask QAWeb8771` → `Start-ScheduledTask QAWeb8771`。

## 程序层（2026-12-09 晚，复合统计 Agent 化）

- 唯一协议 = 步骤程序（qa_system/program.py）：query(标准计划JSON)/compute(AST 四则)/present(模板回填)。模型不产生数字：SQL 出数、算术代码算、模板只给话术。新统计需求不加代码，模型看算子说明自己组合步骤。
- 关键坑：①max_tokens=300 会截断程序输出（finish=length→JSON 解析失败），agent/replan/fallback 全部 max(300,900)；②程序协议要求 plan 只填用到的键省 token；③_to_plan 裸计划守卫会拒全量 count 分母——execute_program 必须传 allow_bare=True；④程序里实体（manager/区县/桥名）索引映射失败绝不能静默丢条件（李明辉→全量 1951 前科），execute_program._entity_lost 拦截报错。
- ReAct 两层（app._resolve_program）：①执行失败/实体丢失→replan 带反馈重生成一次；②成功后 reflect_program 自检（多步才跑）→不通过再重生成一次。实测抓到"比…多几座"方向反（-190）→重生成改"少 190 座"。
- agent 闸门：_needs_history 或 _COMPOSITE_RE（占比/之差/之和/多几/比…多/加起来…）。规则裸计划在无历史时也开闸（防裸查抢答复合题）。
- 已知限制：reflect 只跑一轮，负数差值话术修正不保证成功（模型随机）；parse 内部 fallback 与 app 层 agent 通道可能对裸计划双调模型（浪费一次调用，正确性不受影响）。
- 回归：parse 82/0，--db 101/0/4，check_agent 18/0（含程序层 8 项单测）。

## TOP-N/排名场景（2026-12-09 晚补充）

- 「管桥最多的两人是谁」裸查 1951 的根因：group 维度白名单没有 manager——模型思考了但菜单上没有"管护人"可选，输出被拒回退裸计划。教训：**模型答错的场景先查"它有没有能力表达"，再查"有没有被允许思考"**。
- semantics.yaml 加 manager 跨表维度（important_target 相关子查询，走 idx_imp_bridge_code 索引 0.07s）；协议加 order_dir（asc=最少的在前，默认 desc）+ TOP-N 说明。
- _COMPOSITE_RE 补 TOP-N 信号：最多|最少|前N|排名|排行|谁(管理|负责)的桥最。

## 界面去技术化（2026-12-10）

- 前端去掉：SQL 折叠块/显示按钮/toggleSql、路由标签（正则直出/大模型兜底/范围外已拒答等）、「规则优先·大模型兜底」badge、快捷按钮「测大模型」字样；欢迎语改用户视角。回答正文不再拼「（大模型理解：…）」前缀。
- route/model_used/elapsed 仍留在 API 响应里（诊断用，前端不渲染）。
- 范围外路径事实：模型在线时闲聊/无关问题全部由 chat_reply 兜底（实测天气问题被接住引导回桥梁），「拒答」只在模型离线降级时出现。保留的两个非兜底路径有正当理由：写操作拒绝（只读安全边界）、信息不足反问（need_bridge/need_topic）。

## 能力自述流式 + 快捷问法分组（2026-12-10）

- identity 意图改为大模型流式生成（llm.chat_stream：openai SSE / ollama stream 双 provider），web._send_stream chunked text/plain 推送，前端按 content-type 分流逐段渲染（首字节 0.08s）。IDENTITY_SYSTEM_PROMPT 只给能力素材不给稿子；模型不可用降级固定话术（run_query special_replies 保留）。
- 快捷问法按能力分组（.quick-title 小标题）：基础查询/统计与分布/比较与排名/多轮追问/联系人与其他，16 项覆盖简单到复合场景。
- 前端复制按钮抽 addCopyButton 共用；流式分支结构与 addMessage 一致（bubble+meta）。
- 流式响应禁止用 Transfer-Encoding: chunked——标准库 http.server 默认 HTTP/1.0，浏览器不解 chunked 帧，长度头（6/15…）漏进正文。正解：HTTP/1.0 流式语义（不带 Content-Length，写完关连接，Connection: close + close_connection=True）。
