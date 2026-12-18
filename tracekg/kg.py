# -*- coding: utf-8 -*-
"""
kg.py —— 人工智能学术知识图谱（实体 / 关系 / 三元组）

图谱结构（11 种关系，均为有向边，正反关系成对显式存储）：
    论文 --作者--> 作者         作者 --撰写--> 论文
    作者 --所属机构--> 机构      机构 --成员--> 作者
    机构 --所在城市--> 城市      城市 --位于国家--> 国家
    论文 --研究主题--> 主题      主题 --主题论文--> 论文
    论文 --发表于--> 会议        会议 --收录论文--> 论文
    论文 --引用--> 论文

设计约束（保证多跳问答题的答案唯一）：
  1) 同一篇论文的所有作者属于同一机构；
  2) 每个作者只属于一个机构、只研究一个主主题；
  3) 机构 -> 城市 -> 国家 为函数链；
  因此 “论文->机构(2跳) / 作者->城市(2跳) / 机构->国家(2跳) /
         论文->城市(3跳) / 作者->国家(3跳) / 论文->国家(4跳)” 的答案都是唯一的。
"""
import json
import random
import os
from collections import defaultdict

SEED = 20261109

# ---------------------------- 原始实体表 ----------------------------
COUNTRIES = ["中国", "美国", "英国"]

CITY_COUNTRY = {
    "北京": "中国", "上海": "中国", "杭州": "中国", "深圳": "中国",
    "南京": "中国", "武汉": "中国", "合肥": "中国", "广州": "中国",
    "波士顿": "美国", "西雅图": "美国", "旧金山": "美国", "匹兹堡": "美国",
    "纽约": "美国", "洛杉矶": "美国",
    "剑桥": "英国", "伦敦": "英国", "牛津": "英国", "爱丁堡": "英国",
}

ORGS = {
    "清华大学": "北京", "北京大学": "北京", "中科院自动化所": "北京",
    "微软亚洲研究院": "北京", "北京航空航天大学": "北京", "中国人民大学": "北京",
    "上海交通大学": "上海", "复旦大学": "上海", "同济大学": "上海",
    "浙江大学": "杭州", "之江实验室": "杭州",
    "南京大学": "南京", "东南大学": "南京",
    "深圳大学": "深圳", "华为诺亚方舟实验室": "深圳",
    "武汉大学": "武汉", "华中科技大学": "武汉",
    "中国科学技术大学": "合肥",
    "中山大学": "广州",
    "麻省理工学院": "波士顿", "哈佛大学": "波士顿",
    "卡内基梅隆大学": "匹兹堡",
    "斯坦福大学": "旧金山", "加州大学伯克利分校": "旧金山",
    "华盛顿大学": "西雅图",
    "谷歌研究院": "纽约", "哥伦比亚大学": "纽约",
    "加州大学洛杉矶分校": "洛杉矶",
    "牛津大学": "牛津", "剑桥大学": "剑桥",
    "帝国理工学院": "伦敦", "伦敦大学学院": "伦敦",
    "爱丁堡大学": "爱丁堡",
}

TOPICS = ["大语言模型", "知识图谱", "图神经网络", "强化学习", "计算机视觉",
          "语音识别", "推荐系统", "因果推断", "多模态学习", "联邦学习"]

VENUES = ["NeurIPS", "ICML", "ICLR", "ACL", "CVPR", "KDD", "AAAI", "IJCAI",
          "EMNLP", "SIGIR", "WWW", "ICDM"]

SURNAMES = ["张", "王", "李", "赵", "陈", "刘", "杨", "黄", "周", "吴",
            "徐", "孙", "马", "朱", "胡", "郭", "何", "高", "林", "罗",
            "郑", "梁", "谢", "宋", "唐", "许", "韩", "冯", "邓", "曹"]
GIVEN = ["伟", "芳", "娜", "敏", "静", "磊", "洋", "勇", "艳", "杰",
         "涛", "明", "超", "秀英", "霞", "平", "刚", "桂英", "文", "辉",
         "建华", "晨", "宇", "浩", "雪", "琳", "鑫", "璐", "凯", "婷"]

PAPER_TEMPLATES = [
    "基于{t}的{Sub}方法研究",
    "{t}驱动的{Sub}框架",
    "面向{Sub}的{t}模型",
    "融合{t}的{Sub}系统设计与实现",
    "{Sub}中的{t}关键技术",
    "一种改进的{t}算法及其在{Sub}中的应用",
]
SUBFIELDS = ["知识推理", "语义匹配", "路径搜索", "表征学习", "实体对齐",
             "问答系统", "推荐决策", "序列建模", "多模态融合", "分布式训练"]


def build_kg(seed=SEED):
    """确定性随机生成图谱：同 seed 结果完全一致。"""
    rng = random.Random(seed)
    triples = []
    types = {}

    def add(h, h_type, r, t, t_type):
        triples.append((h, r, t))
        types[h] = h_type
        types[t] = t_type

    # 国家 / 城市 / 机构
    for c in COUNTRIES:
        types[c] = "国家"
    for city, country in CITY_COUNTRY.items():
        add(city, "城市", "位于国家", country, "国家")
    for org, city in ORGS.items():
        add(org, "机构", "所在城市", city, "城市")

    # 作者：每个机构 2~3 人，每人一个主主题
    authors, author_org, author_topic = [], {}, {}
    for org in ORGS:
        for _ in range(rng.choice([2, 3, 3, 4])):
            while True:
                name = rng.choice(SURNAMES) + rng.choice(GIVEN)
                if name not in types:
                    break
            authors.append(name)
            author_org[name] = org
            author_topic[name] = rng.choice(TOPICS)
            types[name] = "作者"
            add(name, "作者", "所属机构", org, "机构")
            add(org, "机构", "成员", name, "作者")

    # 论文：每篇 1~3 位同机构作者，1 会议，1~2 主题
    papers, paper_org, paper_topic = [], {}, {}
    by_org = defaultdict(list)
    for a in authors:
        by_org[author_org[a]].append(a)

    for i in range(200):
        org = rng.choice(list(ORGS))
        pool = by_org[org]
        n_auth = min(len(pool), rng.choice([1, 2, 3, 3]))
        chosen = rng.sample(pool, n_auth)
        topic = author_topic[chosen[0]]
        title = f"{rng.choice(PAPER_TEMPLATES).format(t=topic, Sub=rng.choice(SUBFIELDS))}（No.{i + 1:02d}）"
        papers.append(title)
        paper_org[title] = org
        paper_topic[title] = topic
        types[title] = "论文"
        for a in chosen:
            add(title, "论文", "作者", a, "作者")
            add(a, "作者", "撰写", title, "论文")
        add(title, "论文", "研究主题", topic, "主题")
        add(topic, "主题", "主题论文", title, "论文")
        venue = rng.choice(VENUES)
        add(title, "论文", "发表于", venue, "会议")
        add(venue, "会议", "收录论文", title, "论文")

    # 引用：只从后发表的论文指向先发表的论文
    for i, p in enumerate(papers):
        if i == 0:
            continue
        for _ in range(rng.choice([0, 1, 2, 2])):
            target = papers[rng.randrange(0, i)]
            if target != p:
                add(p, "论文", "引用", target, "论文")

    # 去重（保持顺序）
    seen, uniq = set(), []
    for tri in triples:
        if tri not in seen:
            seen.add(tri)
            uniq.append(tri)
    return uniq, types


ORGS_POOL = list(ORGS)


class Graph:
    """邻接表 + 反向邻接表 + (头,关系) 索引"""

    def __init__(self, triples, types):
        self.triples = list(triples)
        self.types = dict(types)
        self.adj = defaultdict(list)      # 头 -> [(关系, 尾)]
        self.radj = defaultdict(list)     # 尾 -> [(关系, 头)]
        self.idx = defaultdict(set)       # (头, 关系) -> {尾}
        for h, r, t in self.triples:
            self.adj[h].append((r, t))
            self.radj[t].append((r, h))
            self.idx[(h, r)].add(t)

    def out_edges(self, node):
        return self.adj.get(node, [])

    def type_of(self, node):
        return self.types.get(node, "未知")

    def entities(self):
        return list(self.types.keys())

    def degree(self, node):
        return len(self.adj.get(node, []))

    def neighbors(self, node, relation):
        return sorted(self.idx.get((node, relation), set()))

    def stats(self):
        rels = defaultdict(int)
        for _, r, _ in self.triples:
            rels[r] += 1
        tcount = defaultdict(int)
        for t in self.types.values():
            tcount[t] += 1
        return {
            "实体数": len(self.types),
            "关系类型数": len(rels),
            "三元组数": len(self.triples),
            "实体类型分布": dict(tcount),
            "关系分布": dict(rels),
        }


def save(kg_path, types_path, triples, types):
    with open(kg_path, "w", encoding="utf-8") as f:
        json.dump(triples, f, ensure_ascii=False, indent=1)
    with open(types_path, "w", encoding="utf-8") as f:
        json.dump(types, f, ensure_ascii=False, indent=1)


def load(kg_path, types_path):
    with open(kg_path, encoding="utf-8") as f:
        triples = [tuple(x) for x in json.load(f)]
    with open(types_path, encoding="utf-8") as f:
        types = json.load(f)
    return Graph(triples, types)


def get_graph(data_dir=None):
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    kg_path = os.path.join(data_dir, "kg_triples.json")
    ty_path = os.path.join(data_dir, "kg_types.json")
    if os.path.exists(kg_path) and os.path.exists(ty_path):
        return load(kg_path, ty_path)
    triples, types = build_kg()
    os.makedirs(data_dir, exist_ok=True)
    save(kg_path, ty_path, triples, types)
    return Graph(triples, types)


if __name__ == "__main__":
    g = get_graph()
    st = g.stats()
    print("知识图谱规模：", st["实体数"], "实体 /", st["关系类型数"], "关系 /", st["三元组数"], "三元组")
    print("实体类型：", st["实体类型分布"])
    print("关系分布：", st["关系分布"])
