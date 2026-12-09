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
