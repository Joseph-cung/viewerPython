-- ============================================================================
-- NCQL 数据库初始化
--
-- 用法（在 psql 里执行，csv_path 由外部传入）：
--   psql -v csv_path="C:/path/to/important_target.csv" -f scripts/init_db.sql
--
-- 做三件事：
--   1. 建 important_target，从 CSV 全量导入（含其他项目，忠实还原）
--   2. 建 quick_reporting，从 important_target 派生 NCQL 的 1951 条
--   3. 建必要的索引
--
-- 重要说明（quick_reporting 是派生表）：
--   insarImage 按「隐患程度 != 无」推断，与线上 1637 / 314 一致；
--   review 按有无所推断，与线上 1951 已核查 / 0 未核查 一致；
--   hiddenLevel 在 CSV 中不存在，派生表里为空，
--   因此「有问题/隐患」口径会是 0 座（线上是 14 座）。
--   拿到 quick_reporting 的真实导出后，重新导入即可覆盖。
-- ============================================================================

\set ON_ERROR_STOP on

-- 注意：本机便携版 PostgreSQL 的 PostGIS 缺 sqlite3.dll（proj 依赖），
-- 扩展装不上，因此 center 用文本存 "POINT(x y)"。
-- 代码里 Roles.coordinate_is_geometry 会自动识别类型：
-- 真实库若是 PostGIS geometry，仍走 ST_AsText，不受影响。

-- ---- 1. important_target：先全量进暂存表（全部按文本，避免转换失败）--------
DROP TABLE IF EXISTS public.imp_staging;
CREATE TABLE public.imp_staging (
    id          text,
    code        text,
    project_code text,
    type_code   text,
    name        text,
    address     text,
    sort        text,
    center      text,
    region      text,
    level       text,
    nation      text,
    fields      text,
    created_at  text,
    created_by  text,
    modified_by text,
    modified_at text,
    enable      text
);

-- CSV 路径由 scripts/setup_db.py 替换后执行（\copy 不支持 psql 变量）
\copy public.imp_staging FROM '{{CSV_PATH}}' WITH (FORMAT csv, HEADER true, ENCODING 'UTF8')

-- ---- 2. important_target 正式表 -------------------------------------------
DROP TABLE IF EXISTS public.important_target;
CREATE TABLE public.important_target (
    id          text PRIMARY KEY,
    code        text,
    project_code text,
    type_code   text,
    name        text,
    address     text,
    sort        integer,
    center      text,
    region      text,
    level       text,
    nation      text,
    fields      jsonb,
    created_at  timestamp,
    created_by  text,
    modified_by text,
    modified_at timestamp,
    enable      boolean
);

INSERT INTO public.important_target
SELECT
    id,
    code,
    project_code,
    type_code,
    name,
    address,
    NULLIF(sort, '')::integer,
    CASE
        -- CSV 里是 "POINT(x y) | 4326" 或 "POINT Z(x y z) | 4326"，去掉 SRID 后缀
        WHEN center LIKE 'POINT%' THEN split_part(center, ' | ', 1)
        ELSE NULL
    END,
    region,
    level,
    nation,
    NULLIF(fields, '')::jsonb,
    -- created_at 在 CSV 里有两种格式：ISO（2026-11-24 17:55:11）和
    -- 英式（19/11/2026 11:47:45.766523），必须分开解析，否则整批导入失败
    CASE
        WHEN created_at ~ '^\d{4}-\d{2}-\d{2}' THEN created_at::timestamp
        WHEN created_at ~ '^\d{1,2}/\d{1,2}/\d{4}' THEN
            (to_timestamp(created_at, 'DD/MM/YYYY HH24:MI:SS.US') AT TIME ZONE 'Asia/Shanghai')
        ELSE NULL
    END,
    created_by,
    modified_by,
    CASE
        WHEN modified_at ~ '^\d{4}-\d{2}-\d{2}' THEN modified_at::timestamp
        WHEN modified_at ~ '^\d{1,2}/\d{1,2}/\d{4}' THEN
            (to_timestamp(modified_at, 'DD/MM/YYYY HH24:MI:SS.US') AT TIME ZONE 'Asia/Shanghai')
        ELSE NULL
    END,
    CASE WHEN lower(COALESCE(enable, '')) IN ('true', 't', '1') THEN true ELSE false END
FROM public.imp_staging
WHERE id IS NOT NULL AND id <> '';

DROP TABLE public.imp_staging;

-- ---- 3. quick_reporting：从 important_target 派生 NCQL 记录 ----------------
DROP TABLE IF EXISTS public.quick_reporting;
CREATE TABLE public.quick_reporting (
    id          text PRIMARY KEY,
    report_code text,
    title       text,
    project_code text,
    address     text,
    center      text,
    status      text,
    level       text,
    type        text,
    region      text,
    review      integer,
    fields      jsonb,
    created_at  timestamp
);

INSERT INTO public.quick_reporting
SELECT
    i.id,
    i.code,
    i.name || ' 农桥核查',
    i.project_code,
    i.address,
    i.center,
    -- status 留空：真实库里是常量 '2'，但派生数据没有业务含义。
    -- 更关键的是，只要这一列存在，detect_roles 会把它误选为「问题标记列」，
    -- 导致「有问题」口径变成全表命中。留空后条件恒不成立，口径回到 0。
    NULL,
    NULL,
    NULL,
    NULL,
    CASE WHEN COALESCE(i.fields->>'隐患程度', '无') IN ('严重缺损', '中等缺损', '轻微缺损')
         THEN 2 ELSE 1 END,
    jsonb_build_object(
        'bridgeCode', COALESCE(i.fields->>'桥梁编号', i.code),
        'bridgeName', COALESCE(i.fields->>'桥梁名称', i.name),
        -- 以下属性原本只在 important_target 里，派生时并入 fields，
        -- 这样分组统计不需要 join 六万行的表，也就没有性能问题
        'remedyPlan', NULLIF(i.fields->>'整治方案', ''),
        'remedyProgress', NULLIF(i.fields->>'整治进度', ''),
        'buildYear', NULLIF(regexp_replace(COALESCE(i.fields->>'建设年份', ''), '[^0-9]', '', 'g'), ''),
        'structureType', NULLIF(i.fields->>'结构类型', ''),
        'material', NULLIF(i.fields->>'结构材料', ''),
        'hiddenDegree', NULLIF(i.fields->>'隐患程度', ''),
        'trafficSystem', NULLIF(i.fields->>'交通系统桥梁', ''),
        'abandoned', NULLIF(i.fields->>'是否废弃', ''),
        'problemDesc', NULLIF(i.fields->>'问题描述', '')
    ) || CASE
        WHEN COALESCE(i.fields->>'隐患程度', '无') IN ('严重缺损', '中等缺损', '轻微缺损')
        THEN jsonb_build_object('insarImage', 'insar-' || i.id)
        ELSE '{}'::jsonb
    END,
    i.created_at
FROM public.important_target i
WHERE i.project_code = 'NCQL';

-- ---- 4. 索引 --------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_imp_project_code ON public.important_target (project_code);
CREATE INDEX IF NOT EXISTS idx_imp_bridge_code ON public.important_target ((fields->>'桥梁编号'));
CREATE INDEX IF NOT EXISTS idx_qr_project_code ON public.quick_reporting (project_code);
CREATE INDEX IF NOT EXISTS idx_qr_bridge_code ON public.quick_reporting ((fields->>'bridgeCode'));
CREATE INDEX IF NOT EXISTS idx_qr_fields ON public.quick_reporting USING gin (fields);

-- ---- 5. 校验 --------------------------------------------------------------
\echo '--- 导入结果 ---'
SELECT 'important_target' AS 表, count(*) AS 行数 FROM public.important_target
UNION ALL
SELECT 'quick_reporting', count(*) FROM public.quick_reporting;

SELECT
    count(*) FILTER (WHERE fields ? 'insarImage') AS 异常,
    count(*) FILTER (WHERE NOT (fields ? 'insarImage')) AS 正常,
    count(*) FILTER (WHERE review IN (1, 2)) AS 已核查,
    count(*) FILTER (WHERE review IS NULL OR review NOT IN (1, 2)) AS 未核查
FROM public.quick_reporting WHERE project_code = 'NCQL';
