"""NCQL 桥梁问答系统入口。

用法示例：
    python main.py                                  # 默认：启动网页问答（端口 8771），Ctrl+C 关闭
    python main.py serve --port 9000                # 指定端口启动网页问答
    python main.py demo "查出来有问题的桥梁有哪些"   # 离线演示，无需数据库
    python main.py schema                           # 查看表结构与识别到的字段角色
    python main.py train                            # 读取 NCQL 数据建立检索索引
    python main.py ask "醴陵市有多少问题桥梁" -v      # 数据库问答并显示 SQL
    python main.py chat                             # 进入命令行交互（问答）
"""

from qa_system.app import main

if __name__ == "__main__":
    raise SystemExit(main())
