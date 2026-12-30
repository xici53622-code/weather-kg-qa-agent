import json
from collections import Counter, defaultdict
from dataclasses import dataclass

from .config import ONTOLOGY_PATH, CORPUS_PATH, DATA_DIR


@dataclass(frozen=True)
class Triple:
    head: str
    relation: str
    tail: str


class KnowledgeGraph:
    def __init__(self, ontology_path=ONTOLOGY_PATH, corpus_path=CORPUS_PATH,
                 include_real_corpus=True):
        with open(ontology_path, encoding="utf-8") as f:
            self.ontology = json.load(f)
        with open(corpus_path, encoding="utf-8") as f:
            self.corpus = json.load(f)
        real_path = DATA_DIR / "real_corpus.json"
        if include_real_corpus and real_path.exists():
            with open(real_path, encoding="utf-8") as f:
                self.corpus["docs"].extend(json.load(f)["docs"])

        self.entities = {e["name"]: e for e in self.ontology["entities"]}
        self.entity_by_id = {e["id"]: e["name"] for e in self.ontology["entities"]}
        self.triples = [
            Triple(r["head"], r["relation"], r["tail"])
            for r in self.ontology["relations"]
        ]
        self.test_edges = [
            Triple(r["head"], r["relation"], r["tail"])
            for r in self.ontology.get("eval_split", {}).get("test_edges", [])
        ]
        self.docs = {d["id"]: d for d in self.corpus["docs"]}

        self.out = defaultdict(list)
        self.inc = defaultdict(list)
        for t in self.triples:
            self.out[t.head].append(t)
            self.inc[t.tail].append(t)

    def stats(self):
        type_dist = Counter(e["type"] for e in self.entities.values())
        rel_dist = Counter(t.relation for t in self.triples)
        n = len(self.entities)
        return {
            "entity_count": n,
            "entity_types": dict(type_dist),
            "relation_count": len(self.triples),
            "relation_types": dict(rel_dist),
            "doc_count": len(self.docs),
            "test_edge_count": len(self.test_edges),
            "triples_per_entity": round(len(self.triples) / n, 2) if n else 0,
        }

    def vocab(self):
        words = set(self.entities)
        words.update(t.relation for t in self.triples)
        words.update(["天气", "预警", "形成", "影响", "监测", "导致", "原因", "过程", "条件", "危害", "如何", "什么"])
        real_path = DATA_DIR / "real_corpus.json"
        if real_path.exists():
            with open(real_path, encoding="utf-8") as f:
                for d in json.load(f)["docs"]:
                    words.update(d.get("entities", []))
        # 二级键按字典序，消除 Python 哈希随机化导致的跨进程分词/评测抖动
        return sorted(words, key=lambda w: (-len(w), w))

    def query(self, entity, relation=None):
        hits = [t for t in self.out.get(entity, []) if relation is None or t.relation == relation]
        hits += [t for t in self.inc.get(entity, []) if relation is None or t.relation == relation]
        return hits

    def neighbors(self, entity, depth=1):
        seen = {entity}
        frontier = [entity]
        for _ in range(depth):
            nxt = []
            for node in frontier:
                for t in self.out.get(node, []):
                    if t.tail not in seen:
                        seen.add(t.tail)
                        nxt.append(t.tail)
                for t in self.inc.get(node, []):
                    if t.head not in seen:
                        seen.add(t.head)
                        nxt.append(t.head)
            frontier = nxt
        return sorted(seen - {entity})

    def triples_as_text(self):
        return [f"{t.head} {t.relation} {t.tail}" for t in self.triples]

    def entity_descriptions(self):
        return [f"{e['name']} {e['type']} {e['desc']}" for e in self.entities.values()]

    def doc_texts(self):
        return [f"{d['title']} {d['content']}" for d in self.docs.values()]
