# NCQL 桥梁问答系统 — 项目约定

## 硬性要求

- 用户提出的任何问法必须先复现、定位原因、修复、全量回归、重启服务；不允许回答"不支持"或给默认结果。
- 回答文案不展示 `project_code='NCQL'` 等内部前缀；SQL 中必须始终保留该限定。
- 无法理解的相关问题给澄清提示，不静默返回全量或错误数字。

## 业务口径（不可混用）

- 异常 = `fields ? 'insarImage'`（InSAR 形变），1637 座；正常 = 无 insarImage，314 座。
- 有问题 = `fields.hiddenLevel >= 1`（真实库 14 座）；无问题 = `< 1`。
- 已核查 = `review IN (1,2)`，1951 座；未核查 = 0 座。
- 坐标字段 `center`：真实库为 PostGIS geometry（`ST_AsText`），本地派生库为 text `POINT(x y)`，`Roles.coordinate_is_geometry` 自动区分。
- 管护联络人/联络电话以 `important_target.fields` 为准，两表按 bridgeCode = 桥梁编号 一对一关联；人员查询按人名精确过滤，查无此人返回 0。
- important_target 是静态属性（村/乡镇/县市区/建设年份/整治方案/结构等）的权威来源；统计口径仍按 quick_reporting 计算。
- 区县归属以编号前缀为准，不按地址（SF=石峰区…YX=攸县）；筛选条件为「地址 LIKE 区县% OR code LIKE '%-前缀%'」。石峰区 16（按地址仅 13）。

## 架构

- 路由优先级：① 正则快路径（命中秒出）→ ② 大模型理解 + 查库（默认假设用户问项目数据，问什么字段答什么字段）→ ③ 确认无关才大模型自由问答 → ④ 不确定则反问。数字永远由 SQL 计算，模型不接触数据库、不生成 SQL。
- 兜底触发三类：① 错别字模糊匹配；② 规则只给出裸列表/裸计数；③ 问句带数量阈值（HAVING）或执行结果为空且未锁定实体（`Session.resolve` force 重试）。规则已锁定桥名/人员/区县/口径时模型无权改写。
- 统一入口 `Session.resolve`：命令行与网页 `/api/ask` 共用，禁止绕过（曾导致模型兜底只在命令行生效）。
- 模型参与可见：回答开头「（大模型理解：…）」+ 路由标签；接口返回 route / model_used / model_attempted / elapsed。
- 模型不可用一律静默降级回规则结果；规则和模型都没听懂 → 反问，不返回假的"没有找到"。
- 数据库连接 autocommit；`engine.execute` 失败立即回滚——否则事务 aborted 会连锁毁掉后续所有查询。
- 幻觉防护：模型输出的实体/方案值必须来自训练索引白名单；语义层（config/semantics.yaml，13 维度，mtime 热加载）只对 postgres 且表结构匹配时启用。
- 大模型配置在 `config/llm.yaml`（active 切换服务商），模型名称只存在于配置文件，代码不内置模型名；当前 active = vllm-intranet（qwen3.8-27b @ 192.168.1.239:4000）。Qwen3 需 `chat_template_kwargs.enable_thinking: false`。
- 配置优先级：`QA_LLM_*` 环境变量 > `config/llm.local.yaml`（gitignore，放密钥）> `config/llm.yaml` > 内置默认。

## 工作方式

- 改动后：`python main.py train`（重建索引，非模型训练）+ `python tests/check.py --db` 全量回归 + `python main.py serve --port 8771` 重启。
- 改问法必须先补 `tests/cases.yaml` 用例。当前基线：64 通过 / 0 失败 / 4 条 known_gap（hiddenLevel 缺口）。
- 正则层冻结为快路径，新问法优先扩模型协议词汇表，不加正则。
- Web 绑定 0.0.0.0，防火墙入站规则 `QA Web 8771`（TCP 8771）。

## 本地数据库

- PostgreSQL 16.10 便携版 `C:\Users\RC\pgsql`（postgres/airsat_pass，5432/viewer_server）；任务计划程序 `PG_NCQL_QA` 登录自启；手动 `scripts/db_start.bat` / `db_stop.bat`。
- 不装 PostGIS（缺 sqlite3.dll 导致 libproj 加载失败），坐标存 text，代码自动兼容 geometry。
- 数据由 `important_target.csv`（61395 行）派生：`python scripts/setup_db.py --auto-start` 一条命令完成。派生一致：异常 1637/314、核查 1951/0 与线上一致。
- 唯一缺口：`hiddenLevel` 不在 CSV，「有问题」恒为 0（真实库 14）。补法：导出真实库 `id, fields, review` 三列。
- 交接文档在 `docs/交接文档.md`（同事用原库：database.yaml active 切 intranet，无需装库）。
