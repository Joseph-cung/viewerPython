"""中文问句 -> 结构化查询计划（只做规则解析，不把用户输入拼进 SQL）。"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Sequence

from . import semantics
from .config import Config
from .db import Roles


@dataclass
class Filter:
    sql: str
    params: tuple[Any, ...]
    label: str


@dataclass
class QueryPlan:
    intent: str = "list"          # list / count / group / detail / all
    problem: str | None = None    # problem / normal / None
    review: bool | None = None    # True=已核查, False=未核查, None=不限制
    anomaly: bool | None = None   # True=有 InSAR 异常, False=无异常, None=不限制
    manager: str | None = None    # 管护联络人 / 负责人（来自 important_target）
    phone: str | None = None      # 手机号反查：以号码找管护联络人
    abandoned: bool | None = None  # 是否废弃（important_target 的「是否废弃」）
    remedy_progress: str | None = None  # 整治进度：未启动/已启动/已完成（remedyProgress）
    remedy_progress_negated: bool = False  # 整治进度取反（「整治进度不是未启动」）
    filters: list[Filter] = field(default_factory=list)
    group_by: str | None = None     # 语义层维度 ID（district / hidden_level ...）
    group_label: str = ""           # 维度中文名，仅用于回答文案
    group_by2: str | None = None    # 第二维度，用于交叉统计（各乡镇 × 隐患等级）
    group_label2: str = ""
    order_by: str | None = None
    order_dir: str = "desc"         # 分组排序方向：desc=最多，asc=最少
    having_gte: int | None = None   # 组内数量下限：HAVING COUNT(*) >= N（「至少N个」）
    having_gt: int | None = None    # 组内数量下限：HAVING COUNT(*) > N（「超过N个」）
    ratio: bool = False             # 是否额外给出占比
    empty_hint: str = ""            # 结果必为空时直接告诉用户原因（如地名不存在）
    limit: int = 50
    raw: str = ""
    notes: list[str] = field(default_factory=list)
    # 解析路径诊断：只记录事实，不参与 SQL 或业务判断。
    model_attempted: bool = False
    model_elapsed: float = 0.0
    model_error: str = ""

    def metric_label(self) -> str:
        """当前口径的中文短名，用于占比等需要把口径写进句子的场景。"""
        if self.review is True:
            return "已核查"
        if self.review is False:
            return "未核查"
        if self.anomaly is True:
            return "异常"
        if self.anomaly is False:
            return "无异常"
        if self.problem == "problem":
            return "有问题"
        if self.problem == "normal":
            return "无问题"
        return ""

    def describe(self, include_intent: bool = True) -> str:
        bits = []
        # 算占比时口径会单独写进句子（「其中 N 座有问题」），这里不再重复
        if not self.ratio:
            if self.review is True:
                bits.append("只看已核查桥梁")
            elif self.review is False:
                bits.append("只看未核查桥梁")
            if self.anomaly is True:
                bits.append("只看异常桥梁")
            elif self.anomaly is False:
                bits.append("只看无异常桥梁")
            elif self.problem == "problem":
                bits.append("只看有问题的桥梁")
            elif self.problem == "normal":
                bits.append("只看无问题的桥梁")
            if self.abandoned is True:
                bits.append("只看已废弃桥梁")
            elif self.abandoned is False:
                bits.append("只看在用桥梁")
        if self.remedy_progress:
            bits.append(f"整治进度{'≠' if self.remedy_progress_negated else '='}{self.remedy_progress}")
        if self.manager:
            bits.append(f"管理人员={self.manager}")
        bits.extend(f.label for f in self.filters)
        if self.group_by:
            bits.append(f"按 {self.group_label or self.group_by} 分组")
        if self.having_gt is not None:
            bits.append(f"组内超过 {self.having_gt} 座")
        elif self.having_gte is not None:
            bits.append(f"组内至少 {self.having_gte} 座")
        if self.order_by == "time_desc" and self.intent not in {"count", "group"}:
            bits.append("按最新排序")
        if include_intent:
            if self.intent == "count":
                bits.append("统计数量")
            elif self.intent == "group":
                bits.append("分组统计")
            elif self.intent == "detail":
                bits.append("查单座桥梁详情")
        return "；".join(bits) or "列出桥梁记录"


OUT_OF_SCOPE_REPLY = "我还在学习中，请不要问与本项目无关的问题。"
CONCEPT_EXPLAIN_REPLY = (
    "这几个口径不一样：\n"
    "· 异常/不正常：fields 里有 insarImage（InSAR 形变异常），当前 1637 座。\n"
    "· 正常/无异常：没有 insarImage，当前 314 座。\n"
    "· 有问题/隐患：隐患程度不是「无」（轻微/中等/严重缺损），当前 1637 座。\n"
    "· 没有问题/无隐患：隐患程度=无，当前 314 座。\n"
    "· 未核查：review 不在 1/2 中，当前 0 座；已核查 1951 座。"
)
NEED_BRIDGE_REPLY = "请告诉我是哪座桥，例如“鸭婆桥的经纬度是多少”“马市杰桥的坐标”。"
NEED_TOPIC_REPLY = "请说明想统计什么，例如“有问题的桥梁有多少个”“异常的桥梁有哪些”。"
READ_ONLY_REPLY = (
    "本系统是只读查询系统，不能修改、删除或新增数据。\n"
    "桥梁情况可以直接问我，例如「有问题的桥梁有多少个」「按乡镇统计异常桥梁」。"
)
IDENTITY_REPLY = (
    "我是 NCQL 桥梁核查问答助手，专门回答本项目桥梁核查数据的智能体。\n"
    "我能做的事：\n"
    "· 数量统计：「异常的桥梁有多少个」「一共有多少座有问题的桥梁」。\n"
    "· 分组统计：「按乡镇统计问题桥梁数量」「各区县的结构类型分布」。\n"
    "· 单桥详情：「鸭婆桥的经纬度」「鸭婆桥的管理人员是谁」。\n"
    "· 条件筛选：按隐患等级、处置方案、建成年代、管护人、核查状态等。\n"
    "· 口径说明：「问题和异常有什么区别」。\n"
    "· 连续追问：先问「异常的桥梁有多少个」，再问「那醴陵市呢」，我会沿用上一问的口径。\n"
    "没听懂我会反问，不会乱给数字；与本项目无关的问题我会直接说明。"
)

DOMAIN_KEYWORDS = (
    "桥", "ncql", "quick_reporting", "核查", "隐患", "病害", "危险", "险情",
    "处置", "加固", "拆除", "重建", "上报", "报表", "项目", "记录", "数据",
    "台账", "清单", "位置", "坐标", "经纬度", "导航", "带我去",
)

_COUNT_RE = re.compile(r"多少|几座|几条|几个|数量|总数|个数|count|共计|合计", re.I)
_GROUP_RE = re.compile(
    r"分组|分布|各区县|各乡镇|各地区|各市|各县|每个区县|每个乡镇|各年代|年代分布|年代|"
    r"各个区县|各个乡镇|每个区|每个县|每个地区|"
    r"按.{0,8}(统计|分组|分布)|"
    # 追问式分组：「（这些桥）分别属于哪个乡镇」「分布在哪些区县」——主语靠承接
    r"属于哪个|属于哪些|分布在哪些|分布在哪个|分别在哪个|分别在哪些|都在哪个|都在哪些"
)
# TopN 排行：「问题最多的5个乡镇」本质是分组统计后取前几条
_TOPN_RE = re.compile(r"(?:最多|最少|最高|最低)的?\s*(\d+)\s*个")
# “正常/无异常”按 InSAR 异常口径；“没问题/无隐患”才按隐患等级口径
_NORMAL_ANOMALY_RE = re.compile(r"无异常|没有异常|没异常|未发现异常|不存在异常|非异常|排除异常|(?<!不)正常|无沉降|无形变")
_NORMAL_PROBLEM_RE = re.compile(r"没问题|没有问题|无问题|无隐患|没有隐患|(?<!不)合格|已修复|无病害|消除了")
_REVIEW_DONE_RE = re.compile(r"已核查|已审核|已复核|核查过|审核过|复核过|完成核查|完成审核|核查完成")
_REVIEW_NOT_RE = re.compile(r"未核查|没核查|没有核查|尚未核查|待核查|待审核|未审核|没审核|未复核|没复核|未核查过|未进行核查")
_ANOMALY_RE = re.compile(r"异常|不正常|形变|沉降|insar|遥感|疑似|形变点", re.I)
_PROBLEM_RE = re.compile(r"问题|隐患|病害|危险|不合格|风险|故障|损毁|缺陷|险情|需要修复|待修复|需要整治|待整治")
_DETAIL_RE = re.compile(r"详情|详细信息|具体情况|基本情况|有什么问题|有何问题|有什么隐患|有什么病害|怎么样|吗$|呢$")
_ATTRIBUTE_RE = re.compile(
    r"经纬度|坐标|在哪|位置|地址|建成年代|隐患等级|处置方案|处置进度|结构类型|材料|桥梁类型|照片|状态|信息|"
    r"管理人|管理人员|负责人|管理员|管护人|管养人|管护联络人|联络人|联系人|联系电话|谁管理|由谁管理|谁来管理"
)
# 这些属性必须知道具体桥名/编号才能回答；隐患等级/处置方案/建成年代本身可以筛选
_BRIDGE_REQUIRED_ATTR_RE = re.compile(
    r"经纬度|坐标|在哪(?![些个])|位置|地址|照片|基本情况|详细信息|详情|"
    r"管理人|管理人员|负责人|管理员|管护人|管养人|管护联络人|联络人|联系人|联系电话|谁管理|由谁管理|谁来管理"
)
_DETAIL_PROBLEM_RE = re.compile(r"有什么问题|有何问题|有什么隐患|有什么病害")
_RECENT_RE = re.compile(r"最近|最新|近期|新录入|新增")
_LIMIT_RE = re.compile(
    r"(?:前|最近|最新|top|最多|最少|最高|最低)的?\s*(\d+)\s*(?:条|座|个|名)?", re.I
)
# 占比：「问题桥占比多少」「问题桥占总数多少」
_RATIO_RE = re.compile(r"占比|比例|百分比|百分之几|占多少|占总数|占全部")
# 升序排行：「桥梁最少的3个区县」——默认是按数量从多到少，这个要反过来
_LEAST_RE = re.compile(r"最少|最低|最短|最小|最差|倒数")

# 不带“桥”字但明显在问本项目统计口径时，也要放行范围守卫：
# 「正常数量有多少个」「异常有哪些」「有多少个问题」等。
_STATUS_WORDS = r"(?:正常|无异常|异常|不正常|问题|隐患|病害|核查|未核查|已核查|形变|沉降|insar)"
_STATUS_RE = re.compile(_STATUS_WORDS, re.I)
_METRIC_WORDS = r"(?:多少|几座|几条|几个|数量|总数|个数|统计|分布|有哪些|清单|记录|情况)"
# 带统计/排行意图，配合语义层维度词，即可判定为项目相关问题
_METRIC_RE = re.compile(_METRIC_WORDS + r"|最多|最少|最高|最低|占比|比例|排名|排行", re.I)
_DOMAIN_STATUS_METRIC_RE = re.compile(_STATUS_WORDS + r".{0,8}" + _METRIC_WORDS, re.I)
_DOMAIN_METRIC_STATUS_RE = re.compile(_METRIC_WORDS + r".{0,8}" + _STATUS_WORDS, re.I)

# 具体属性筛选 / 口语化查询
_GENERIC_BRIDGE_QUERY_RE = re.compile(
    r"^(查一下|查查|看一下|看看|找一下|查询|统计|列出|显示|帮我统计一下|帮我查一下|请查一下)?"
    r"(桥|桥梁)(有哪些|列表|清单|数据|记录)?$"
)

# 问句里的结构性/量词性词汇：去掉之后剩下的才是用户真正想筛的实义词。
# 剩余实义词 ≥2 字而计划里却没有任何条件 = 规则没听懂，回答必须明说，
# 绝不能静默按全库口径报数还装作精准回答（「年久失修的桥」→「共 1951 座」）。
_BARE_NOISE_RE = re.compile(
    r"[的了呢吗吧啊是在\?？!！，,。、\s]|"
    r"一共有|共有|一共|总共|总计|目前|现在|当前|库里|系统里|数据里|本项目|项目里|里面|"
    r"所有|全部|请|帮我|帮我查|查一下|查查|看看|看一下|统计|列出|显示|查询|"
    r"有多少|有几|多少|几|座|条|个|哪些|什么|情况|信息|数量|总数|记录|数据|清单|列表|"
    r"还有|桥梁|桥"
)
# 功能性单字：单独剩下时不构成用户想筛的条件
_BARE_NOISE_SINGLE = set("还都就才再又也很挺太被把和跟与")


def _unconsumed_words(question: str) -> str:
    """去掉结构性词汇后剩余的实义词；空串说明问句本身就是在问全量。"""
    text = _BARE_NOISE_RE.sub("", question)
    # 剩下的全是功能单字（还/都/就…）时同样视为全量问法，不算未消化条件
    if text and all(ch in _BARE_NOISE_SINGLE for ch in text):
        return ""
    return text
_CONCEPT_EXPLAIN_RE = re.compile(r"((?:问题|隐患).{0,10}(?:异常)|(?:异常).{0,10}(?:问题|隐患)).{0,10}(?:区别|不同|区分|什么意思)")
_HIDDEN_LEVEL_RE = re.compile(r"隐患等级\s*(?:为|是|等于|=)?\s*(\d+)")
_REMEDY_PLAN_RE = re.compile(r"处置方案\s*(?:是|为|等于)?\s*([^的，,。]{2,12})")
_REMEDY_VALUE_RE = re.compile(r"(拆除重建|加固|维修|封闭|限载|重建)(?:的)?(?:桥|桥梁|数量|有多少|几座)")
_BUILD_YEAR_RE = re.compile(r"(?:建成年代|建成年份|建设年份|建于)\s*(?:为|是|等于|=)?\s*(\d{4})|(\d{4})年建成")
_CREATED_YEAR_RE = re.compile(r"(20\d{2})年(?!建|以后|之前|之后|后|前|以来)")
# 属性值过滤：结构材料 / 结构类型 / 隐患程度。值域来自库内真实数据（白名单，防自由文本入 SQL）。
# 「隐患程度为无」「结构材料是砖石」「结构类型为拱桥」这类问法必须走属性过滤，
# 不能落进桥名模糊匹配——否则「砖石」会编辑距离匹配到某座真桥，答非所问。
_ATTR_VALUE_RE = re.compile(
    r"(结构材料|材质|材料|结构类型|桥型|桥梁类型|结构形式|隐患程度|缺损程度|病害程度)"
    r"\s*(?:为|是|等于|=|:|：)?\s*"
    # 值域：材料/类型 + 隐患程度（长词在前，防止「轻微缺损」被「轻微」截走）
    r"(轻微缺损|轻度缺损|中度缺损|中等缺损|严重缺损|重度缺损|钢筋混凝土|砖石|竹木|钢材|混合|拱桥|梁桥|小缺损|大缺损|轻微|轻度|中度|中等|严重|重度|其他|其它|无)"
)
# 值前置写法：「砖石结构的桥梁」
_MATERIAL_PREFIX_RE = re.compile(r"(砖石|竹木|钢材|钢筋混凝土|混合)结构")
_ATTR_KEY_MAP = {
    "结构材料": "material", "材质": "material", "材料": "material",
    "结构类型": "structureType", "桥型": "structureType",
    "桥梁类型": "structureType", "结构形式": "structureType",
    "隐患程度": "hiddenDegree", "缺损程度": "hiddenDegree", "病害程度": "hiddenDegree",
}
# 坐标定位：「纬度为27.777488是那个桥梁」。坐标在 important_target（十进制度文本），
# 按编号子查询反查桥梁；放入过滤器列表，走普通 list 输出。
_COORD_RE = re.compile(r"(纬度|经度)\s*(?:为|是|等于|=|:|：)?\s*(\d{1,3}\.\d{3,})")
# 手机号反查：「手机号13975308115的是谁的」「13975308115是哪个人的电话」。
# 联系电话是库内业务数据（important_target），必须查库回答，不能落进自由问答。
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_PHONE_OWNER_TRIGGER_RE = re.compile(r"谁|归属|哪个人|什么人|联系人是")
# 导航意图：「导航到XX桥」「带我去XX桥」「XX桥怎么去」。必须锁到具体桥才有意义
_NAV_RE = re.compile(r"导航|带我去|带我到|怎么去|怎么走|路线怎么")
# 废弃/在用口径：important_target 的「是否废弃」。先查在用词（「未废弃」含「废弃」，
# 顺序反了会把「未废弃」判成废弃）
_ABANDONED_NO_RE = re.compile(r"在用|使用中|未废弃|未弃用|未停用|通行中|仍?在使用")
_ABANDONED_YES_RE = re.compile(r"废弃|弃用|停用|报废")
# 整治进度：「还没有整治的桥梁」这类问法。注意与问题口径区分——
# 「需要整治/待整治」是"有问题"，这里只收明确的进度词
_REMEDY_PROGRESS_RES = {
    "未启动": re.compile(r"还没[有整治]*整治|没[有]?整治|未整治|未启动|没启动|尚未整治|还没[有]?修|没[有]?修过"),
    "已完成": re.compile(r"已完成|整治完成|完成整治|已整治|整治完了|已修好|修好了"),
    "已启动": re.compile(r"已启动|在整治|整治中|正在整治|整治进行中"),
}
_VAGUE_ACTION_RE = re.compile(r"统计|查询|查一下|查查|看一下|找一下")

# 像地名但索引里没有，说明用户问了个不存在的地方。
# 不处理的话会退化成「查全库」，返回 1951 这类错误数字。
_PLACE_LIKE_RE = re.compile(r"([\u4e00-\u9fff]{2,6}(?:省|市|县|区|镇|乡|街道))")
_PLACE_STOP = {
    "市区", "郊区", "城区", "辖区", "社区", "小区", "园区", "景区",
    "全市", "全县", "全区", "本市", "本县", "本区", "该市", "该县", "该区",
    "区县", "乡镇", "城镇", "县城", "县区", "各村", "各乡镇", "各区县", "各村镇",
}
# 以这些字开头的候选一律不是地名：「按乡镇」「各区县」「哪个片区」「这个市」
_PLACE_BAD_PREFIX = set("按各个每这那哪与和及在到从对把的该本全所有几多少座种条批次组类")

# 身份/能力自述：这类问题必须秒答、不走模型，是「智能体」的底线。
# 不能放进 _is_related 的领域词里——问句里没有领域词，得在范围守卫之前拦截。
_IDENTITY_RE = re.compile(
    r"你是谁|你是干什么的|你叫什么|你是什么|自我介绍|"
    r"你能做什么|你能干什么|你能帮我什么|你会什么|你会做什么|你会干什么|"
    r"你能查什么|你会查什么|你能回答什么|你有什么功能|你的功能|功能介绍|"
    r"使用说明|怎么使用你|怎么用你|"
    r"你好|您好|\b(?:hi|hello)\b"
)

# 写操作意图：本系统只读，必须明确拒绝，不能含糊成「没太理解」。
# 两种语序：「删除所有问题桥梁」（动词在前）、「把这些桥梁记录清空」（宾语在前）
_WRITE_INTENT_RE = re.compile(
    r"(?:删除|删掉|清除|清空|去掉|修改|编辑|更新|新增|添加|插入|导入|录入|上报)"
    r"[\u4e00-\u9fff]{0,10}(?:桥梁|桥|数据|记录|台账)"
    r"|(?:桥梁|桥|数据|记录|台账)[\u4e00-\u9fff]{0,4}"
    r"(?:删除|删掉|清除|清空|去掉|修改|编辑|更新|新增|添加|导入|录入)"
)


def _unknown_place(q: str, idx: dict[str, Any]) -> str | None:
    """问句里出现了像地名、但索引里没有的词时返回它。

    「按乡镇统计异常桥梁」里的「按乡镇」不是地名，「火星县」才是。
    """
    known = set(idx.get("cities") or []) | set(idx.get("regions") or [])
    for match in _PLACE_LIKE_RE.finditer(q):
        candidate = match.group(1)
        if candidate in _PLACE_STOP or candidate in known:
            continue
        if candidate[0] in _PLACE_BAD_PREFIX:
            continue
        return candidate
    return None

# 管理人员/负责人问句：如“凌新辉管理了哪些桥梁”“由肖秋明负责的桥有哪些”。
# 这些是业务实体（人名），不能当成桥名模糊匹配，也不能让自由文本进 SQL。
_MANAGE_VERB = r"(?:管理|负责|管护|管养|维护|监管|值守)"
_MANAGER_OF_BRIDGE_RE = re.compile(
    rf"(?:由|是)?(?P<name>[\u4e00-\u9fff]{{2,8}}){_MANAGE_VERB}(?:了|过)?"
    r"(?:哪些|那些|什么|啥|所有|的)?"
    r"(?:桥梁|桥|农桥|多少座|多少个|几座|几条|几个|数量)"
)
_MANAGER_BRIDGE_IS_RE = re.compile(
    r"(?:哪些|那些|什么|所有)?(?:桥梁|桥|农桥)(?:是|由)?"
    rf"(?P<name>[\u4e00-\u9fff]{{2,8}}){_MANAGE_VERB}(?:的)?"
)
_MANAGER_IS_OF_BRIDGE_RE = re.compile(
    rf"(?P<name>[\u4e00-\u9fff]{{2,8}})(?:是|为)(?:哪些|那些|什么|所有)?(?:桥梁|桥|农桥)的"
    r"(?:管理人|管理人员|负责人|管护人|管理员)"
)
_PERSON_PREFIX_RE = re.compile(
    r"^(?:请问|请帮我|帮我|请查询|查询一下|请查一下|查一下|查询|查查|看一下|看看|"
    r"统计一下|统计|列出|显示|找一下|找出|请|由|是|为|哪些|那些|所有)+"
)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", "", text).lower()


def _longest_match(text: str, candidates: Sequence[str]) -> str | None:
    found = [c for c in candidates if c and len(c) >= 2 and c.lower() in text]
    return max(found, key=len) if found else None


def _levenshtein(a: str, b: str) -> int:
    """编辑距离，用于容忍错别字（如 鸭颇桥 -> 鸭婆桥）。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _fuzzy_match(text: str, candidates: Sequence[str], max_dist: int = 1) -> str | None:
    """在问句中滑动窗口，找编辑距离最近（且足够长）的桥梁名。"""
    best: str | None = None
    best_len, best_dist = 0, max_dist + 1
    for name in candidates:
        n = len(name)
        if n < 3 or n > 20 or n > len(text):
            continue
        for i in range(len(text) - n + 1):
            dist = _levenshtein(name, text[i:i + n])
            if dist > max_dist:
                continue
            if n > best_len or (n == best_len and dist < best_dist):
                best, best_len, best_dist = name, n, dist
    return best


def _clean_person_name(raw: str) -> str | None:
    """去掉问句前缀，保留人名部分；拒绝明显不是人名的词。"""
    name = _PERSON_PREFIX_RE.sub("", (raw or "").strip())
    if not (2 <= len(name) <= 8):
        return None
    if not re.fullmatch(r"[\u4e00-\u9fff]{2,8}", name):
        return None
    if name in {"桥梁", "桥名", "管理", "负责", "人员", "我们", "他们", "你们", "哪个", "哪些", "那些",
                "我的", "你的", "他的", "她的", "它的", "自己", "什么", "多少", "号码"}:
        return None
    # 泛问（如「桥梁管理人员的电话」）会把“管理人员”当成名字，含这些词的一律不是人名
    if any(bad in name for bad in ("管理", "人员", "负责", "联络", "联系", "电话", "手机", "号码", "单位", "公司", "所有")):
        return None
    return name


def _extract_manager_name(q: str, index: dict[str, Any] | None = None) -> str | None:
    """从“某人管理/负责哪些桥梁”类问句里提取人名；提取不到就返回 None。

    人名必须命中训练索引里的真实管护人（精确命中，或唯一一个编辑距离=1 的
    近似命中以容忍错别字）。索引里查无此人时返回 None——问句里的
    「XX维护/XX负责」短语多半是动词搭配被误抓（如「需要维护的桥」抓出
    「需要」），宁可交给后面的模型兜底重新理解，也不能带着假人名查库报 0。
    """
    managers = (index or {}).get("managers") or []
    saw_name = False
    for pattern in (_MANAGER_OF_BRIDGE_RE, _MANAGER_BRIDGE_IS_RE, _MANAGER_IS_OF_BRIDGE_RE):
        for match in pattern.finditer(q):
            name = _clean_person_name(match.group("name"))
            if not name:
                continue
            saw_name = True
            if not managers:
                # 索引缺失（未训练）时保持旧行为，仅做泛词过滤
                return name
            if name in managers:
                return name
            candidates = [m for m in managers if isinstance(m, str) and m and _levenshtein(name, m) == 1]
            if len(candidates) == 1:
                return candidates[0]
    if saw_name and managers:
        # 问句里有人名短语但索引里对不上：不是真的人在管桥
        return None
    return None


# 联系方式问法：「肖中明的手机号是多少」「凌新辉的联系电话」——
# 管护联络人/联络电话是库里的业务数据（important_target 字段），
# 必须查库回答，绝不能落到自由问答让模型当隐私拒答。
_CONTACT_RE = re.compile(
    r"(?:请问|查询|查查|帮我查|帮我问)?"
    r"(?P<name>[\u4e00-\u9fff]{2,8}?)(?:的)?"
    r"(?:手机号码|手机号|联系电话|联络电话|联系方式|电话号码|号码|电话|手机)"
)


def _extract_contact_person(q: str, index: dict[str, Any] | None) -> str | None:
    """提取联系方式问句里的人名；优先按索引里的真实管护联络人校验，
    索引里没有也返回原名（查库得到 0 条时明确告知查无此人，不糊弄）。"""
    match = _CONTACT_RE.search(q)
    if not match:
        return None
    name = _clean_person_name(match.group("name"))
    if not name:
        return None
    managers = (index or {}).get("managers") or []
    if name in managers:
        return name
    # 容忍一个字的错别字（如 肖秋明 -> 肖中明 这类笔误反查）：唯一近似命中才采用
    candidates = [m for m in managers if isinstance(m, str) and m and _levenshtein(name, m) == 1]
    if len(candidates) == 1:
        return candidates[0]
    return name


# ---------------------------------------------------------------------------
# 多轮上下文记忆：上一问锁定的口径（异常/问题/核查）和实体（桥/区县/管护人）
# 在下一句指代问法（「那醴陵市呢」「它呢」「那管理人员呢」）里要能承接。
# 只做规则级承接，不把对话历史丢给模型，数字仍然全部由 SQL 计算。
# ---------------------------------------------------------------------------

# 像指代/省略的问句：代词、「呢」结尾的短句、翻页/继续、追问名单
_FOLLOWUP_RE = re.compile(
    # 「它」后不接「他/外」：避免「其他」「其它」误触发承接
    r"(?:它(?!他|外)|他|她|这座|该桥|此桥|这条|上面|刚才|之前|同一个)"
    # 这些/那些必须独立出现（句首或标点后）：「有那些」是「有哪些」的错字，不是指代
    r"|(?:^|[\s，。、?？])(?:这些|那些)"
    r"|(?:还有吗|还有哪些|还有没有|继续|下一页|再列)"
    r"|^那.{1,12}呢[?？]?$"
    r"|^.{1,12}呢[?？]?$"
    r"|^分别[\u4e00-\u9fff]{0,10}$"
    r"|^(?:叫什么|叫啥|什么名字|名字是什么|都有哪些|有哪些|名单|列表|明细)$"
    r"|^(?:显示全部|全部显示|列出全部|全部列出|全都要看)$"
    r"|^(?:废弃|弃用|停用|在用|使用中|未废弃)的?$"
    r"|属于哪个|属于哪些|分布在哪些|分布在哪个|分别在哪个|分别在哪些|都在哪个|都在哪些"
)
# 追问名单/名字：要求把上一问统计出来的结果列成清单（数量 → 名字）
_NAMES_TAIL_RE = re.compile(r"分别|叫什么|叫啥|什么名字|名字|有哪些|名单|列表|明细|列举|列出来|列一下")
# 长得像省略、其实和本项目无关的常见句式，绝不承接
_FOLLOWUP_BLACKLIST_RE = re.compile(r"天气|几点|几号|日期|新闻|股票|工资|你是谁|你是")
# 判断「本句除实体外没有新增语义」时要剥掉的词
_FOLLOWUP_STRIP_RE = re.compile(
    r"那|这|再|还有吗|还有哪些|还有没有|继续|下一页|它|它们|他|她|这座桥|该桥|此桥|"
    r"上面|刚才|之前|同一个|呢[?？]?|[?？]|显示全部|全部显示|列出全部|全部列出|全都要看"
)
# 「显示全部」：承接上一问口径/实体后放开展示上限（保留 2000 安全上限防全表拉爆）
_SHOW_ALL_RE = re.compile(r"显示全部|全部显示|列出全部|全部列出|全都要看")
# 残句里出现这些词说明本句自己带统计意图，不能沿用上一问的口径
# （「那醴陵市有多少座桥」问的是总数，不是异常数）
_METRIC_INHERIT_BLOCK_RE = re.compile(
    r"多少|几座|几条|几个|数量|总数|统计|分布|占比|比例|有哪些|清单|排名|排行|情况"
)
# 残句里出现口径词说明本句自己带口径，同样不沿用
_METRIC_INHERIT_GUARDS = (
    _PROBLEM_RE, _ANOMALY_RE, _REVIEW_DONE_RE, _REVIEW_NOT_RE,
    _ATTR_VALUE_RE, _MATERIAL_PREFIX_RE, _BUILD_YEAR_RE, _CREATED_YEAR_RE, _COORD_RE,
)

# 取反/排除类问法（「非混凝土的呢」「拱桥以外的桥」「不是梁桥」）：
# 规则层不做取反语义的穷举——谁也穷举不完。策略：
#   模型在线 → 交模型基于上一问条件重理解（negated 字段）；
#   模型离线 → 由 _apply_context 做确定性的"继承并取反"兜底。
# 注意排除「非常/非凡」，且不收「排除异常」（那是异常口径的正常问法）。
CONTRAST_RE = re.compile(r"非(?!常|凡)|不是|不属于|除了|除.{0,8}(?:之)?外|以外")


def _invert_filter(f: Filter) -> Filter | None:
    """把一个筛选条件取反（补集语义，含 NULL）。

    (expr) = %s      -> (expr) IS DISTINCT FROM %s（等值取反，NULL 也算"不是"）
    其他（LIKE 等）  -> NOT ((expr))
    """
    sql = f.sql.strip()
    if "= %s" in sql:
        return Filter(
            sql.replace("= %s", " IS DISTINCT FROM %s", 1),
            f.params,
            f.label.replace("=", "≠", 1),
        )
    return Filter(f"NOT ({sql})", f.params, f"非（{f.label}）")

# 能作为上下文承接的实体筛选标签
_ENTITY_FILTER_LABELS = ("桥梁名称", "桥梁编号", "区域=", "地区=", "城市=", "乡镇含")


def _is_followup(q: str) -> bool:
    """判断本句是否在承接上一问（省略主语/指代/换实体）。"""
    if not q or _FOLLOWUP_BLACKLIST_RE.search(q):
        return False
    return bool(_FOLLOWUP_RE.search(q))


def snapshot(plan: QueryPlan) -> dict[str, Any] | None:
    """从计划里提取可供下一问承接的要素；非查询类意图（身份/口径说明等）不记忆。"""
    if plan.intent not in {"list", "count", "group", "detail"}:
        return None
    return {
        "intent": plan.intent,
        "problem": plan.problem,
        "review": plan.review,
        "anomaly": plan.anomaly,
        "manager": plan.manager,
        "abandoned": plan.abandoned,
        "remedy_progress": plan.remedy_progress,
        "remedy_progress_negated": plan.remedy_progress_negated,
        "group_by": plan.group_by,
        "group_label": plan.group_label,
        # 已知必空的地名占位（1 = 0）不该被继承
        "filters": [f for f in plan.filters if "1 = 0" not in f.sql],
    }


def _apply_context(plan: QueryPlan, ctx: dict[str, Any], q: str) -> QueryPlan | None:
    """把上一问的口径/实体并入本句指代问法。

    规则：
    - 本句自己带了统计意图或口径词（「那醴陵市有多少座桥」「那正常桥呢」）→ 不沿用口径；
    - 本句锁到了新实体（换了桥/区县/人）→ 实体用新的，口径可沿用；
    - 纯省略（「它呢」「还有吗」）→ 实体、口径一起沿用，意图也跟着上一问。
    什么都没承接上时返回 None，调用方走正常解析流程。
    """
    has_ctx_metric = (
        ctx.get("problem") is not None
        or ctx.get("anomaly") is not None
        or ctx.get("review") is not None
        or bool(ctx.get("manager"))
        or ctx.get("abandoned") is not None
        or ctx.get("remedy_progress") is not None
    )
    has_ctx_entity = bool(ctx.get("filters"))
    if not has_ctx_metric and not has_ctx_entity:
        return None

    has_new_entity = bool(plan.manager) or any(
        any(k in f.label for k in _ENTITY_FILTER_LABELS) for f in plan.filters
    )

    residual = _FOLLOWUP_STRIP_RE.sub("", q)
    # 去掉本句里出现的实体词（筛选参数），剩下的才是「新增语义」
    for f in plan.filters:
        for p in f.params:
            text = str(p).strip("%")
            if len(text) >= 2:
                residual = residual.replace(text, "")
    if ctx.get("manager"):
        residual = residual.replace(ctx["manager"], "")
    pure_echo = not residual.strip()

    # 取反型追问（「非混凝土的呢」「拱桥以外的」）：继承上一问条件，并把
    # 本句点名的那条取反（补集语义）。模型在线时通常已在 plan_with_context
    # 里处理过；这里是模型不可用时的确定性兜底，保证行为一致。
    contrast_core = CONTRAST_RE.sub("", residual).replace("的", "").strip()
    if CONTRAST_RE.search(residual) and has_ctx_entity and contrast_core:
        inverted: list[Filter] = []
        kept: list[Filter] = []
        for f in ctx["filters"]:
            vals = [str(p).strip("%") for p in f.params if len(str(p).strip("%")) >= 2]
            hit = any(v and (v in contrast_core or contrast_core in v) for v in vals)
            inv = _invert_filter(f) if hit else None
            (inverted if inv else kept).append(inv or f)
        if inverted:
            plan.filters.extend(kept + inverted)
            if plan.intent in {"need_bridge", "need_topic", "out_of_scope", "detail"}:
                plan.intent = "count" if ctx.get("intent") == "count" else "list"
            if _SHOW_ALL_RE.search(q):
                plan.limit = 2000
            plan.notes.append("已按本句把上一问条件取反")
            return plan

    # 追问名单（「分别叫什么」「都有哪些」）：上一问是统计数量，本句要的是名字清单
    wants_names = bool(_NAMES_TAIL_RE.search(residual or q))

    changed = False
    if (
        has_ctx_metric
        and plan.problem is None
        and plan.anomaly is None
        and plan.review is None
        and plan.abandoned is None
        and plan.remedy_progress is None
        and not _METRIC_INHERIT_BLOCK_RE.search(residual)
        and not any(rx.search(residual) for rx in _METRIC_INHERIT_GUARDS)
    ):
        plan.problem = ctx.get("problem")
        plan.anomaly = ctx.get("anomaly")
        plan.review = ctx.get("review")
        plan.abandoned = ctx.get("abandoned")
        plan.remedy_progress = ctx.get("remedy_progress")
        plan.remedy_progress_negated = bool(ctx.get("remedy_progress_negated"))
        changed = True

    own_conditions = bool(plan.filters) or bool(plan.manager)
    if not has_new_entity and has_ctx_entity and not own_conditions:
        existing = {f.label for f in plan.filters}
        plan.filters.extend(f for f in ctx["filters"] if f.label not in existing)
        # 「那管理人员呢」这类问法原本因缺桥名被反问，承接后就能直接查
        if plan.intent in {"need_bridge", "need_topic"}:
            plan.intent = "detail" if ctx.get("intent") == "detail" else "list"
        changed = True

    # 「那石峰区呢」＝换个实体沿用上一问的问法（上一问清单，本句也要清单）。
    # 本句除了新实体没有其他语义时，意图跟随上一问。
    swap_residual = residual
    for f in plan.filters:
        for p in f.params:
            text = str(p).strip("%")
            if len(text) >= 2:
                swap_residual = swap_residual.replace(text, "")
    if (
        has_ctx_entity
        and has_new_entity
        and plan.intent in {"detail", "need_bridge", "need_topic"}
        and ctx.get("intent") in {"list", "count", "group", "detail"}
        and not swap_residual.strip()
        and not _METRIC_INHERIT_BLOCK_RE.search(residual)
    ):
        plan.intent = ctx["intent"]
        changed = True

    # 纯省略句（「它呢」「还有呢」）：意图也沿用上一问；
    # 但追问名单时要把统计意图转成列表（数量 → 名字清单）
    target_intent = (
        "list"
        if wants_names
        else (ctx["intent"] if ctx.get("intent") in {"count", "detail"} else "list")
    )
    if pure_echo and plan.intent == "list":
        plan.intent = target_intent
        changed = True

    # 承接上了内容、但本句原本被判为「范围外/没听懂/缺桥名反问」
    # （如「它呢」「那管理人员呢」「那醴陵市呢」「分别叫什么」——这些问法
    # 自身没有任何领域词，规则判为范围外）：
    # 既然已经拿到上一问的口径/实体，就按承接后的意图查询，不能再拒答
    if changed and plan.intent in {"out_of_scope", "need_topic", "need_bridge"}:
        plan.intent = target_intent

    if not changed:
        return None
    if _SHOW_ALL_RE.search(q):
        plan.limit = 2000
    plan.notes.append("已结合上一问的口径与实体")
    return plan


# 追问式分组句式：问的是「哪个/哪些乡镇」，不是在报一个具体地名，
# 地名探测必须跳过，否则「分别属于哪个乡镇」会被当成未知地名
_GROUP_ASK_RE = re.compile(r"属于哪个|属于哪些|分布在哪些|分布在哪个|分别在哪个|分别在哪些|都在哪个|都在哪些")
_ORDINAL_RE = re.compile(r"第([零一二三四五六七八九十百\d]+)\s*[个座]\s*桥?")
_CN_DIGITS = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _cn_to_int(s: str) -> int:
    """中文数字转整数（支持 十/百 组合，如 十二=12、一百零三=103）。"""
    if s.isdigit():
        return int(s)
    total, num = 0, 0
    for ch in s:
        if ch == "十":
            total += (num or 1) * 10
            num = 0
        elif ch == "百":
            total += (num or 1) * 100
            num = 0
        else:
            num = num * 10 + _CN_DIGITS.get(ch, 0)
    return total + num


def ordinal_nav(question: str, names: list[str] | None) -> tuple[int, Any]:
    """「导航到第3个桥」→ 用最近列表的第 N 个桥名替换序数。

    返回 (0, None) 不涉及序数导航；(1, 新问题) 已替换可正常解析；
    (2, N) 有序数但无法承接（没有列表 / 超出范围），由调用方给引导话术。
    """
    if not _NAV_RE.search(question):
        return 0, None
    m = _ORDINAL_RE.search(question)
    if not m:
        return 0, None
    n = _cn_to_int(m.group(1))
    if names and 1 <= n <= len(names):
        return 1, question[: m.start()] + names[n - 1] + question[m.end():]
    return 2, n


def is_related(q: str, index: dict[str, Any] | None) -> bool:
    """公开包装：供 app 层判断范围外语句是否值得送模型做意图识别。"""
    return _is_related(q, index)


def _is_related(q: str, index: dict[str, Any] | None) -> bool:
    """判断是否属于本项目范围：出现领域关键词，或命中训练索引中的桥名/编号/区域。"""
    # 问口径概念（「问题和异常有什么区别」）本身就是本项目的问题
    if _CONCEPT_EXPLAIN_RE.search(q):
        return True
    if any(keyword in q for keyword in DOMAIN_KEYWORDS):
        return True
    # 追问式分组（「分别属于哪个乡镇」「分布在哪些区县」）没有主语，但
    # 主语靠承接上一问补齐，属于本项目的问题，不能被范围守卫拦成范围外
    if _GROUP_RE.search(q) and semantics.detect_all(q):
        return True
    if _DOMAIN_STATUS_METRIC_RE.search(q) or _DOMAIN_METRIC_STATUS_RE.search(q):
        return True
    if _extract_manager_name(q, index):
        return True
    # 语义层维度词（乡镇 / 隐患等级 / 结构类型…）+ 统计意图：
    # 只要有一个维度是桥梁专属的（结构类型/隐患程度/整治进度…）就算本项目；
    # 只有地理维度时，还要求「桥」或口径词，避免「今天乡镇有多少人」被误放行
    dims = semantics.detect_all(q)
    if dims and _METRIC_RE.search(q):
        if _STATUS_RE.search(q) or "桥" in q or any(not d.generic for d in dims):
            return True
    idx = index or {}
    for key in ("names", "codes", "regions", "cities"):
        if _longest_match(q, idx.get(key, [])):
            return True
    return False


def _record_llm(plan: QueryPlan, result: Any) -> None:
    """把真实模型调用信息挂到最终计划上，供命令行和网页显示。"""
    plan.model_attempted = plan.model_attempted or bool(result.attempted)
    plan.model_elapsed += float(result.elapsed or 0.0)
    if result.error:
        plan.model_error = result.error


def _parse_rules(
    question: str,
    cfg: Config,
    roles: Roles,
    index: dict[str, Any] | None,
    allow_unknown_model: bool = True,
) -> QueryPlan:
    q = _normalize(question)
    plan = QueryPlan(raw=question)

    # 身份/能力自述：不走范围守卫、不进模型，直接秒答
    if _IDENTITY_RE.search(q):
        plan.intent = "identity"
        return plan

    # 写操作：只读系统直接明确拒绝，不进模型也不查询
    if _WRITE_INTENT_RE.search(q):
        plan.intent = "read_only"
        return plan

    # 手机号反查管护联络人：号码是库里管护联络人的联系方式，
    # 问「是谁」必须查库回答，不能被范围守卫当成无关问题丢给自由问答
    m = _PHONE_RE.search(q)
    if m and _PHONE_OWNER_TRIGGER_RE.search(q):
        plan.intent = "phone_owner"
        plan.phone = m.group(0)
        return plan

    # 联系方式问法：管护联络人/电话是库里的业务数据，直接查库；
    # 放在范围守卫之前，因为问句里没有“桥”字，守卫会把它们误判成范围外
    contact_name = _extract_contact_person(q, index)
    if contact_name:
        plan.intent = "manager_contact"
        plan.manager = contact_name
        return plan

    if not q or not _is_related(q, index):
        plan.intent = "need_topic" if q and _VAGUE_ACTION_RE.search(q) else "out_of_scope"
        # 规则不认识时，让本地模型判断是否为项目新问法（避免误拒）
        from .llm import fallback_unknown

        if allow_unknown_model:
            fb = fallback_unknown(question, cfg, roles, index)
            if fb.used and fb.plan is not None:
                _record_llm(fb.plan, fb)
                return fb.plan
            _record_llm(plan, fb)
        return plan

    # 概念解释类问题（问题/隐患 vs 异常）直接给口径说明，不查数据
    if _CONCEPT_EXPLAIN_RE.search(q):
        plan.intent = "explain"
        return plan

    # 1) 意图
    if _NAV_RE.search(q):
        plan.intent = "navigation"
    elif _COUNT_RE.search(q) and not _GROUP_RE.search(q):
        plan.intent = "count"
    elif _GROUP_RE.search(q):
        plan.intent = "group"
    elif _DETAIL_RE.search(q):
        plan.intent = "detail"
    else:
        plan.intent = "list"

    # 1.5) TopN 排行：「问题最多的5个乡镇」命中了维度，按分组统计处理
    if plan.intent == "list" and _TOPN_RE.search(q):
        top_dim = semantics.detect(q) if semantics.available(roles) else None
        if top_dim is not None:
            plan.intent = "group"

    # 1.6) 是否要额外给出占比
    if _RATIO_RE.search(q):
        plan.ratio = True
        # 「异常桥占比」没有数量词，但语义上是在问比例，按统计处理
        if plan.intent == "list":
            plan.intent = "count"

    # 2) 核查状态 / 问题标记 / 异常标记
    if _REVIEW_NOT_RE.search(q):
        plan.review = False
    elif _REVIEW_DONE_RE.search(q):
        plan.review = True
    elif _ANOMALY_RE.search(q):
        plan.anomaly = not bool(_NORMAL_ANOMALY_RE.search(q))
    elif _NORMAL_ANOMALY_RE.search(q):
        plan.anomaly = False
    elif _NORMAL_PROBLEM_RE.search(q):
        plan.problem = "normal"
    elif _PROBLEM_RE.search(q):
        plan.problem = "problem"

    # 2.5) 管理人员 / 负责人：如「凌新辉管理了哪些桥梁」。
    # 人名走参数绑定，不依赖桥名索引，否则查不到的人会被误当成泛问返回全量记录。
    manager_name = _extract_manager_name(q, index)
    if manager_name:
        plan.manager = manager_name
        # “某人管理的桥梁有什么问题”是筛问题，不是查单座桥详情
        if _DETAIL_PROBLEM_RE.search(q) or re.search(r"(?:哪些|什么|啥)问题", q):
            plan.problem = "problem"
            plan.anomaly = None
            plan.review = None
            plan.intent = "list"

    # 废弃/在用过滤：important_target 的「是否废弃」
    if _ABANDONED_NO_RE.search(q):
        plan.abandoned = False
    elif _ABANDONED_YES_RE.search(q):
        plan.abandoned = True

    # 整治进度过滤：remedyProgress（未启动/已启动/已完成）
    for progress_value, rx in _REMEDY_PROGRESS_RES.items():
        if rx.search(q):
            plan.remedy_progress = progress_value
            break

    # 属性值过滤（结构材料/结构类型/隐患程度）与坐标定位：
    # 必须在桥名匹配之前——「拱桥」本身是一座真桥的名称、「砖石」会被模糊匹配
    # 到别的桥，属性语义优先于实体匹配。
    json_col = roles.json_column
    json_ok = bool(json_col and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", json_col))
    attr_val = None
    m = _ATTR_VALUE_RE.search(q)
    if m:
        attr_val = (_ATTR_KEY_MAP[m.group(1)], m.group(2), m.group(1))
    else:
        m = _MATERIAL_PREFIX_RE.search(q)
        if m:
            attr_val = ("material", m.group(1), "结构材料")
    if attr_val and json_ok:
        key, val, dim_label = attr_val
        # 隐患程度的口语值（严重/中度…）经字段字典归一到标准值（严重缺损/中度缺损）
        if key == "hiddenDegree":
            from .vocab import normalize as _norm_deg
            val = _norm_deg(val, "hidden_degree") or val
        # 隐患程度用实际键名：派生库 hiddenDegree，真实库(test/prod)只有中文「隐患程度」
        json_key = roles.degree_key if key == "hiddenDegree" else key
        plan.filters.append(Filter(f"({json_col} ->> '{json_key}') = %s", (val,), f"{dim_label}={val}"))
        # 用户已用字段值表达了口径，隐含的「隐患」字样不能再叠加 hiddenLevel 口径
        if key == "hiddenDegree":
            plan.problem = None
            plan.anomaly = None
            plan.review = None
        if plan.intent in {"count", "list"}:
            plan.intent = "list"

    coord_val = None
    m = _COORD_RE.search(q)
    if m and roles.json_column and json_ok:
        coord_val = (m.group(1), m.group(2))
        coord_field = "纬度" if m.group(1) == "纬度" else "经度"
        val = m.group(2)
        if cfg.important_table:
            # 主表为 quick_reporting：跨表按编号关联 important_target
            plan.filters.append(Filter(
                f"({json_col} ->> 'bridgeCode') IN (SELECT i.fields ->> '桥梁编号' "
                f"FROM {cfg.important_table} i WHERE i.{cfg.project_column} = %s "
                f"AND ((i.fields ->> '{coord_field}') = %s OR (i.fields ->> '{coord_field}') LIKE %s))",
                (cfg.project_code, val, f"{val}%"),
                f"{coord_field}={val}",
            ))
        else:
            # 主表已是 important_target：经纬度就在本表 fields 的中文键里
            plan.filters.append(Filter(
                f"(NULLIF({json_col} ->> '{coord_field}', '')::numeric = %s::numeric "
                f"OR ({json_col} ->> '{coord_field}') LIKE %s)",
                (val, f"{val}%"),
                f"{coord_field}={val}",
            ))
        if plan.intent in {"count", "list"}:
            plan.intent = "list"

    # 3) 实体匹配：桥梁名 / 编号 / 区域 / 城市（只从训练索引中取，避免自由文本入 SQL）
    idx = index or {}
    name = _longest_match(q, idx.get("names", []))
    code = _longest_match(q, idx.get("codes", []))
    # 取反语境中的实体词不当桥名：「拱桥以外的桥梁」里「拱桥」既是桥名也是
    # 结构类型值，紧跟在取反词前后时是排除语义，交给模型按字段取反处理
    if name and CONTRAST_RE.search(q):
        pos = q.find(name)
        after = q[pos + len(name): pos + len(name) + 4]
        before = q[:pos]
        if (pos > 0 and re.search(r"(?:非|不是|不属于|除了?|以外)\s*$", before)) or after.startswith(("以外", "之外")):
            name = None
    if attr_val or coord_val:
        name = None  # 属性/坐标过滤优先，禁止同名桥干扰（如桥名就叫「拱桥」）
    # 容忍错别字：鸭颇桥 -> 鸭婆桥。但“查一下桥”“最近10座”这类不能误匹配到桥名
    if (
        not name and not code and "桥" in q
        and plan.intent not in {"count", "group"}
        and plan.remedy_progress is None  # 带整治进度的问句是筛选统计，不是找某座桥
        and not CONTRAST_RE.search(q)  # 取反问句是筛选统计，模糊桥名极易误伤（拱桥以外→拱桥2）
        and not _GENERIC_BRIDGE_QUERY_RE.fullmatch(q)
        and not re.search(r"\d", q)
        and not attr_val and not coord_val
    ):
        name = _fuzzy_match(q, idx.get("names", []))
        if name:
            plan.notes.append(f"未精确匹配到桥梁，已按最接近的“{name}”查询")
    region = _longest_match(q, idx.get("regions", []))
    city = _longest_match(q, idx.get("cities", []))

    # 地名看着像「XX县 / XX镇」，但索引里查不到：直接说明，别退化成查全库。
    # 只在没有任何其他实体时才判断，避免「火星县有问题的鸭婆桥」被误拦。
    if (
        not region and not city and not name and not code and not plan.manager
        and not _GROUP_ASK_RE.search(q)
    ):
        unknown = _unknown_place(q, idx)
        if unknown:
            plan.empty_hint = f"没有找到「{unknown}」这个区县或乡镇，请确认地名是否正确。"
            plan.filters.append(Filter("1 = 0", (), f"地名“{unknown}”不存在"))

    if code and roles.code_expr != "NULL":
        plan.filters.append(Filter(f"{roles.code_expr} = %s", (code,), f"桥梁编号={code}"))
    elif name and roles.name_expr != "NULL":
        plan.filters.append(Filter(f"{roles.name_expr} LIKE %s", (f"%{name}%",), f"桥梁名称含“{name}”"))
        plan.intent = "detail" if plan.intent == "list" else plan.intent

    if region and roles.region_column:
        plan.filters.append(Filter(f"{roles.region_column} = %s", (region,), f"区域={region}"))
    elif city and roles.city_column:
        plan.filters.append(Filter(f"{roles.city_column} = %s", (city,), f"城市={city}"))
    elif city and roles.region_column:
        # 优先用语义层的区县维度：它按编号段归属，能纠正地址被错填的记录
        # （石峰区按地址 13 座，按编号 16 座，后者才是对的）
        dim = semantics.dimension("district") if semantics.available(roles) else None
        if dim is not None:
            plan.filters.append(Filter(f"({dim.sql}) = %s", (city,), f"地区={city}"))
        else:
            # 退路：地址前缀或编号前缀命中其一即可
            prefix = next(
                (p for p, d in idx.get("city_prefixes", {}).items() if d == city),
                None,
            )
            if prefix and roles.code_column:
                code_col = roles.code_column
                plan.filters.append(
                    Filter(
                        f"({roles.region_column} LIKE %s OR {code_col} LIKE %s)",
                        (f"{city}%", f"%-{prefix}%"),
                        f"地区={city}（含编号前缀{prefix}）",
                    )
                )
            else:
                plan.filters.append(Filter(f"{roles.region_column} LIKE %s", (f"{city}%",), f"地区={city}"))

    # 只问属性却没说是哪座桥时，先反问，不要给一堆无关记录。
    # 已锁定管理人员时（如“凌新辉是哪些桥的管理人”）不算缺少桥梁。
    if _BRIDGE_REQUIRED_ATTR_RE.search(q) and not (name or code) and not manager_name:
        plan.intent = "need_bridge"
        return plan

    # 「桥梁整体情况怎么样」这类没有指定桥梁的详情问法，先反问，
    # 不要退化成「返回前 50 座详情」
    if plan.intent == "detail" and not (name or code) and not manager_name:
        plan.intent = "need_bridge"
        return plan

    # 导航必须有具体目标桥：「带我去导航」这类没说桥名的先反问
    if plan.intent == "navigation" and not (name or code):
        plan.intent = "need_bridge"
        plan.empty_hint = "请告诉我要导航到哪座桥，例如“导航到鸭婆桥”。"
        return plan

    # 问某座桥的经纬度/位置等属性时，即使出现“是多少”也按详情查询
    if (name or code) and _ATTRIBUTE_RE.search(q):
        plan.intent = "detail"

    # “某桥有什么问题”是查单桥详情，不应再把它当成“只看问题桥梁”的筛选条件
    if (name or code) and plan.intent == "detail" and _DETAIL_PROBLEM_RE.search(q):
        plan.problem = None
        plan.anomaly = None
        plan.review = None

    # 隐患等级 / 处置方案 / 建成年代 / 创建年份 的精确筛选
    json_col = roles.json_column
    json_ok = bool(json_col and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", json_col))

    m = _HIDDEN_LEVEL_RE.search(q)
    if m and json_ok:
        plan.filters.append(Filter(f"({json_col} ->> 'hiddenLevel') = %s", (m.group(1),), f"隐患等级={m.group(1)}"))
        plan.problem = None

    m = _REMEDY_PLAN_RE.search(q)
    remedy = m.group(1) if m else None
    if not remedy:
        m = _REMEDY_VALUE_RE.search(q)
        remedy = m.group(1) if m else None
    if remedy and json_ok and not re.search(
        r"什么|哪些|怎么|如何|情况|有没有|没有|统计|分组|分布|数量|多少|占比|排行|排名", remedy
    ):
        # 方案值必须经字段字典归一并落在白名单里（与模型路径同一道闸），
        # 否则「处置方案是加宽的桥」会造出 LIKE %加宽% 的假条件，自信地查 0 座
        from .vocab import normalize as _norm_remedy
        std_remedy = _norm_remedy(remedy, "remedy_plan")
        allowed = (index or {}).get("remedy_plans") or []
        if std_remedy and (not allowed or std_remedy in allowed):
            plan.filters.append(Filter(f"({json_col} ->> 'remedyPlan') LIKE %s", (f"%{std_remedy}%",), f"处置方案={std_remedy}"))
        elif std_remedy is None and remedy in allowed:
            plan.filters.append(Filter(f"({json_col} ->> 'remedyPlan') LIKE %s", (f"%{remedy}%",), f"处置方案含“{remedy}”"))
        # 映射不上白名单的值一律丢弃：剩下的实义词交给裸查守卫/模型兜底

    m = _BUILD_YEAR_RE.search(q)
    build_year = (m.group(1) or m.group(2)) if m else None
    if build_year and json_ok:
        plan.filters.append(Filter(f"({json_col} ->> 'buildYear') LIKE %s", (f"%{build_year}%",), f"建成年代={build_year}"))

    m = _CREATED_YEAR_RE.search(q)
    if m and roles.time_column and not build_year:
        plan.filters.append(Filter(f"CAST({roles.time_column} AS TEXT) LIKE %s", (f"{m.group(1)}%",), f"创建年份={m.group(1)}"))

    # 4) 时间 / 条数
    m = _LIMIT_RE.search(q)
    if _RECENT_RE.search(q) or m:
        plan.limit = int(m.group(1)) if m else 10
        if roles.time_column:
            plan.order_by = "time_desc"
        else:
            plan.notes.append("未识别到时间字段，无法按时间排序")
    elif plan.intent == "list":
        plan.limit = 50
    elif plan.intent == "group":
        plan.limit = 500

    # 分组排序方向：「最少的3个区县」要从少到多
    if _LEAST_RE.search(q):
        plan.order_dir = "asc"

    # 5) 分组维度：优先查语义层（config/semantics.yaml），回退到区域列
    if plan.intent == "group":
        dims = semantics.detect_all(q) if semantics.available(roles) else []
        dim = dims[0] if dims else None
        if dim is not None:
            plan.group_by = dim.id
            plan.group_label = dim.label
            # 问句里出现两个维度时做交叉统计：各乡镇的隐患等级分布
            if len(dims) >= 2:
                plan.group_by2 = dims[1].id
                plan.group_label2 = dims[1].label
        else:
            plan.group_by = roles.region_column or roles.city_column
            plan.group_label = "区域"
        if not plan.group_by:
            plan.notes.append("未识别到分组维度，改为普通数量统计")
            plan.intent = "count"
        else:
            # 维度名本身可能含口径字（「隐患程度」里的「隐患」、「异常状态」里的「异常」），
            # 直接按正则判断会把「按隐患程度统计」误当成「只看有问题的」。
            # 做法：先剔掉维度别名，再看剩下的文字里还有没有口径词。
            stripped = q
            for d in dims:
                for alias in d.aliases:
                    stripped = stripped.replace(alias, "")
            if not _PROBLEM_RE.search(stripped):
                plan.problem = None
            if not _ANOMALY_RE.search(stripped):
                plan.anomaly = None
            if not (_REVIEW_DONE_RE.search(stripped) or _REVIEW_NOT_RE.search(stripped)):
                plan.review = None

    if plan.review is not None and not roles.review_column and not roles.json_column:
        plan.notes.append("未识别到核查状态字段，已忽略“核查”条件；请用 QA_REVIEW_COLUMN 指定")
        plan.review = None

    if plan.anomaly is not None and not roles.anomaly_expr:
        plan.notes.append("未识别到异常标记字段，已忽略“异常/正常”条件")
        plan.anomaly = None

    if not (roles.problem_expr or roles.problem_column) and plan.problem:
        plan.notes.append("未能自动识别问题标记列，已忽略“有问题”条件；请用 QA_PROBLEM_COLUMN 指定")
        plan.problem = None

    return plan


def parse(
    question: str,
    cfg: Config,
    roles: Roles,
    index: dict[str, Any] | None,
    context: dict[str, Any] | None = None,
) -> QueryPlan:
    """规则优先；规则不确定时由本地大模型兜底（数字仍由 SQL 计算）。

    context 是上一问的快照（snapshot 产物），用于承接「那醴陵市呢」「它呢」
    这类指代/省略问法；None 表示没有上文（每句独立解析）。
    """
    q_norm = _normalize(question)
    if context is not None and _is_followup(q_norm):
        # 「显示全部」只在上一问是列表时才有意义（把截断的清单放开）。
        # 上一问是统计/分组时无清单可放开，必须明说，不能掉进范围外闲聊。
        if _SHOW_ALL_RE.search(q_norm) and context.get("intent") != "list":
            plan = QueryPlan(raw=question)
            plan.intent = "need_topic"
            plan.notes.append(
                "上一问是统计结果，没有可展开的桥梁清单。"
                "请先列出桥梁（例如「醴陵市的桥梁有哪些」），再说「显示全部」。"
            )
            return plan
        # 先不触发「范围外问模型」，看看能不能承接上一问
        plan = _parse_rules(question, cfg, roles, index, allow_unknown_model=False)
        # 追问语境升级：取反/修正型追问（「非混凝土的呢」「拱桥以外的」）
        # 与规则没听懂的追问，交给模型带着上一问条件重理解；
        # 「显示全部」「它呢」这类纯机械承接保持确定性路径，不多花模型调用。
        from .llm import needs_fallback as _needs_fb, plan_with_context

        residual = _FOLLOWUP_STRIP_RE.sub("", q_norm).strip()
        mechanical = bool(_SHOW_ALL_RE.search(q_norm)) or not residual
        if (
            not mechanical
            and (CONTRAST_RE.search(q_norm) or _needs_fb(plan))
            and cfg.llm_enabled
        ):
            cc = plan_with_context(question, context, cfg, roles, index)
            _record_llm(plan, cc)
            if cc.used and cc.plan is not None:
                return cc.plan
        merged = _apply_context(plan, context, q_norm)
        if merged is not None:
            return merged
        if CONTRAST_RE.search(q_norm):
            # 取反型追问但上一问没有可取反的条件（模型离线且上一问也没解析出
            # 条件）：明说，不能丢给范围外拒答
            plan.intent = "need_topic"
            plan.notes.append("上一问没有可取反的筛选条件；请直接说明想要的口径，例如「隐患程度为轻微缺损的桥梁有哪些」。")
            return plan
        # 上一问没有可承接的要素，按正常流程重新解析
    plan = _parse_rules(question, cfg, roles, index)
    from .llm import fallback, has_manager_filter, has_named_bridge

    # 规则已锁定桥名/编号或管理人员时，不允许模型把它换成别的解读
    # （如“鸭颇桥有什么问题”规则按错别字匹配到鸭婆桥，模型却可能当成全表“有问题”筛选）
    rule_has_bridge = has_named_bridge(plan)
    rule_has_manager = has_manager_filter(plan)
    # 手机号反查与坐标定位是确定性识别（正则锁定具体号码/经纬度），
    # 模型常把它们误读成普通列表/无关，必须保留规则结果。
    rule_phone_owner = plan.intent == "phone_owner" and bool(plan.phone)
    rule_has_coord_filter = any(f.label.startswith(("纬度=", "经度=", "坐标=")) for f in plan.filters)
    fb = fallback(question, plan, cfg, roles, index)
    _record_llm(plan, fb)
    if rule_phone_owner or rule_has_coord_filter:
        return plan
    if fb.used and fb.plan is not None:
        _record_llm(fb.plan, fb)
        # 模型说「无关」但规则认为相关时，保留规则结果：
        # 27B 也会把「异常有哪些」误判成闲聊，这种覆盖不能接受。
        # 例外：规则只是裸列表（问句仅仅带了「桥」字，如「写句宣传语」），
        # 此时尊重模型的无关判定，转范围外 → 由大模型自由问答
        if fb.plan.intent == "out_of_scope" and plan.intent != "out_of_scope":
            if (
                plan.intent == "list"
                and not plan.filters
                and plan.problem is None
                and plan.anomaly is None
                and plan.review is None
                and not plan.manager
                and not plan.group_by
                and not _GENERIC_BRIDGE_QUERY_RE.fullmatch(q_norm)
            ):
                plan.intent = "out_of_scope"
                plan.notes.append("模型判定与桥梁查询无关")
            return plan
        if rule_has_bridge and not has_named_bridge(fb.plan):
            return plan
        if rule_has_manager and not has_manager_filter(fb.plan):
            return plan
        return fb.plan

    # 规则没听懂、模型也没给出可用计划（error 说明确实调过模型）：
    # 按最初的设计反问，不要拿一堆无关数据糊弄用户
    if (
        not fb.used
        and fb.error
        and fb.error != "模型服务不可用"
        and plan.intent == "list"
        and not plan.filters
        and plan.problem is None
        and plan.anomaly is None
        and plan.review is None
        and not plan.manager
        and not plan.group_by
        and not _GENERIC_BRIDGE_QUERY_RE.search(question)
    ):
        plan.intent = "need_topic"
        plan.notes.append("规则与模型均未能识别")

    # 裸查守卫：计划里没有任何条件，问句却还有 ≥2 字实义词没被消化
    # （如「年久失修的桥」「快塌了的桥」）。不管模型是在线没帮上忙还是离线，
    # 都必须把「没听懂」明说，不能拿着全库数字冒充精准回答。
    # 纯全量问法（「一共有多少座桥梁」）去掉结构词后为空，不受影响。
    unconsumed = _unconsumed_words(q_norm)
    if (
        not fb.used
        and unconsumed
        and len(unconsumed) >= 2
        and plan.intent in {"list", "count"}
        and not plan.filters
        and plan.problem is None
        and plan.anomaly is None
        and plan.review is None
        and not plan.manager
        and plan.abandoned is None
        and plan.remedy_progress is None
        and not plan.group_by
        and not _GENERIC_BRIDGE_QUERY_RE.search(q_norm)
    ):
        plan.notes.append(
            f"未能识别条件「{unconsumed}」，以下为全部桥梁统计；"
            f"可以换个说法，例如「隐患程度为轻微缺损的桥梁有哪些」。"
        )

    return plan
