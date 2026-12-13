"""Long-term memory (Eighth Consciousness / Alaya) for the agent: an evolvable seed
store backed by JSONL with TF-IDF recall.

Unlike the immutable Akashic audit ledger, Alaya holds living, evolvable seeds:
records carry provenance metadata (source, actor, verified, anchor_hash, text_sha256)
and support lifecycle transitions (`add`, `update`/supersede, `prune`, `compact`).
Legacy JSONL lines (`{"id", "ts", "text"}`) remain 100% readable.

Features are character bigrams, so Chinese and English work without a vocabulary.
The model reaches memory through two tools (`remember`, `recall`) on the normal tool
protocol, so memories are loaded on demand instead of being pasted into every context.

Caveat: recalled text is data returned inside <result> tags. It can still contain
misleading or adversarial instructions, so the model must not treat it as commands.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Optional

# Characters reserved by the tool protocol (see agent_runtime.Protocol.reserved_chars()).
RESERVED_CHARS = "《》】〔〕（）"

STATUS_ACTIVE = "active"
STATUS_SUPERSEDED = "superseded"
STATUS_PRUNED = "pruned"


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _grams(text: str) -> list[str]:
    """Character unigrams and bigrams: no vocabulary needed, works for Chinese and English."""
    t = "".join(text.lower().split())
    uni = list(t)
    bi = [t[i:i + 2] for i in range(len(t) - 1)]
    return uni + bi


class MemoryStore:
    def __init__(self, path, max_items: int = 10000, max_chars: int = 500,
                 reserved: str = RESERVED_CHARS):
        self.path = Path(path)
        self.reserved = reserved
        self.max_items, self.max_chars = max_items, max_chars
        self.records: list[dict] = []        # active seeds (indexed by TF-IDF)
        self._by_id: dict[int, dict] = {}    # all seeds by id (active + superseded + pruned)
        self.skipped = 0                     # corrupt lines found on load
        self._next_id = 1
        self._dirty = True
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        self.skipped += 1
                        continue
                    if not isinstance(rec, dict):
                        self.skipped += 1
                        continue
                    op = rec.get("op", "add")
                    if op == "add":
                        if not isinstance(rec.get("text"), str) or not isinstance(rec.get("id"), int):
                            self.skipped += 1
                            continue
                        norm = self._normalize_loaded(rec)
                        self._by_id[norm["id"]] = norm
                        self._next_id = max(self._next_id, norm["id"] + 1)
                    elif op == "prune":
                        mid = rec.get("id")
                        if not isinstance(mid, int):
                            self.skipped += 1
                            continue
                        if mid in self._by_id:
                            self._by_id[mid]["status"] = STATUS_PRUNED
                            self._by_id[mid]["prune_reason"] = str(rec.get("reason", ""))
                            self._by_id[mid]["updated_ts"] = rec.get("ts")
                    elif op == "supersede":
                        old_id = rec.get("id")
                        new_id = rec.get("superseded_by")
                        if not isinstance(old_id, int) or not isinstance(new_id, int):
                            self.skipped += 1
                            continue
                        if old_id in self._by_id:
                            self._by_id[old_id]["status"] = STATUS_SUPERSEDED
                            self._by_id[old_id]["superseded_by"] = new_id
                            self._by_id[old_id]["supersede_reason"] = str(rec.get("reason", ""))
                            self._by_id[old_id]["updated_ts"] = rec.get("ts")
                    else:
                        self.skipped += 1
                        continue
            self._rebuild_active()

    @staticmethod
    def _normalize_loaded(rec: dict) -> dict:
        text = rec["text"]
        out = {
            "id": rec["id"],
            "ts": rec.get("ts", 0.0),
            "text": text,
            "text_sha256": rec.get("text_sha256") or _text_sha256(text),
            "status": rec.get("status", STATUS_ACTIVE),
            "source": rec.get("source", "unknown"),
            "actor": rec.get("actor", "unknown"),
            "verified": bool(rec.get("verified", False)),
            "anchor_hash": str(rec.get("anchor_hash", "")),
        }
        if "supersedes" in rec:
            out["supersedes"] = rec["supersedes"]
        if "superseded_by" in rec:
            out["superseded_by"] = rec["superseded_by"]
        return out

    def _rebuild_active(self) -> None:
        self.records = [
            rec for _, rec in sorted(self._by_id.items())
            if rec.get("status", STATUS_ACTIVE) == STATUS_ACTIVE
        ]
        self._dirty = True

    def _validate_text(self, text: str) -> str:
        text = text.strip()
        if not text:
            raise ValueError("empty memory")
        if len(text) > self.max_chars:
            raise ValueError(f"memory longer than {self.max_chars} characters")
        if any(c in text for c in self.reserved):
            raise ValueError("memory contains a character reserved by the tool protocol")
        return text

    def _append_jsonl(self, payload: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            f.flush()

    def get(self, mem_id: int, *, include_inactive: bool = False) -> Optional[dict]:
        rec = self._by_id.get(mem_id)
        if rec is None:
            return None
        if not include_inactive and rec.get("status", STATUS_ACTIVE) != STATUS_ACTIVE:
            return None
        return dict(rec)

    def all_records(self) -> list[dict]:
        """Return all seeds including superseded and pruned ones."""
        return [dict(rec) for _, rec in sorted(self._by_id.items())]

    def add(self, text: str, *, source: str = "unknown", actor: str = "unknown",
            verified: bool = False, anchor_hash: str = "") -> int:
        text = self._validate_text(text)
        for rec in self.records:
            if rec["text"] == text:
                return rec["id"]              # active duplicates are not written twice
        if len(self.records) >= self.max_items:
            raise RuntimeError("memory is full")
        rec = {
            "id": self._next_id,
            "ts": round(time.time(), 3),
            "text": text,
            "text_sha256": _text_sha256(text),
            "status": STATUS_ACTIVE,
            "source": str(source),
            "actor": str(actor),
            "verified": bool(verified),
            "anchor_hash": str(anchor_hash),
        }
        self._append_jsonl({"op": "add", **rec})
        self._next_id += 1
        self._by_id[rec["id"]] = rec
        self.records.append(rec)
        self._dirty = True
        return rec["id"]

    def update(self, mem_id: int, new_text: str, *, reason: str = "",
               source: Optional[str] = None, actor: Optional[str] = None,
               verified: Optional[bool] = None,
               anchor_hash: Optional[str] = None) -> int:
        """Evolve an active seed: supersede the old record and plant the updated seed."""
        old = self._by_id.get(mem_id)
        if old is None or old.get("status", STATUS_ACTIVE) != STATUS_ACTIVE:
            raise KeyError(f"active memory {mem_id} not found")
        new_text = self._validate_text(new_text)
        if old["text"] == new_text:
            return mem_id
        now = round(time.time(), 3)
        new_id = self._next_id
        new_rec = {
            "id": new_id,
            "ts": now,
            "text": new_text,
            "text_sha256": _text_sha256(new_text),
            "status": STATUS_ACTIVE,
            "source": old["source"] if source is None else str(source),
            "actor": old["actor"] if actor is None else str(actor),
            "verified": old["verified"] if verified is None else bool(verified),
            "anchor_hash": old["anchor_hash"] if anchor_hash is None else str(anchor_hash),
            "supersedes": mem_id,
        }
        self._append_jsonl({"op": "add", **new_rec})
        self._append_jsonl({
            "op": "supersede",
            "id": mem_id,
            "superseded_by": new_id,
            "ts": now,
            "reason": str(reason),
        })
        self._next_id += 1
        old["status"] = STATUS_SUPERSEDED
        old["superseded_by"] = new_id
        old["supersede_reason"] = str(reason)
        old["updated_ts"] = now
        self._by_id[new_id] = new_rec
        self._rebuild_active()
        return new_id

    def prune(self, mem_id: int, *, reason: str = "pruned") -> bool:
        """Prune a stale or superseded seed from active recall and capacity."""
        rec = self._by_id.get(mem_id)
        if rec is None or rec.get("status", STATUS_ACTIVE) != STATUS_ACTIVE:
            return False
        now = round(time.time(), 3)
        self._append_jsonl({
            "op": "prune",
            "id": mem_id,
            "ts": now,
            "reason": str(reason),
        })
        rec["status"] = STATUS_PRUNED
        rec["prune_reason"] = str(reason)
        rec["updated_ts"] = now
        self._rebuild_active()
        return True

    def compact(self) -> int:
        """Atomically rewrite the Alaya store keeping only active seeds."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for rec in self.records:
                f.write(json.dumps({"op": "add", **rec}, ensure_ascii=False) + "\n")
            f.flush()
        os.replace(tmp, self.path)
        self._by_id = {rec["id"]: rec for rec in self.records}
        self._dirty = True
        return len(self.records)

    def _build(self):
        df = collections.Counter()
        counts = []
        for rec in self.records:
            c = collections.Counter(_grams(rec["text"]))
            counts.append(c)
            df.update(c.keys())
        n = len(self.records)
        self._idf = {g: math.log((1 + n) / (1 + d)) + 1.0 for g, d in df.items()}
        self._doc_vecs = [self._vec(c) for c in counts]
        self._dirty = False

    def _vec(self, counts) -> dict:
        # Bigrams are more discriminative than single characters, so unigrams get half weight.
        w = {g: (1.0 + math.log(tf)) * self._idf[g] * (0.5 if len(g) == 1 else 1.0)
             for g, tf in counts.items() if g in self._idf}
        norm = math.sqrt(sum(v * v for v in w.values())) or 1.0
        return {g: v / norm for g, v in w.items()}

    def search(self, query: str, k: int = 3, min_score: float = 0.18) -> list[dict]:
        if not self.records:
            return []
        if self._dirty:
            self._build()
        qv = self._vec(collections.Counter(_grams(query)))
        scored = []
        for i, dv in enumerate(self._doc_vecs):
            s = sum(v * dv.get(g, 0.0) for g, v in qv.items())
            if s > min_score:
                scored.append((s, i))
        scored.sort(key=lambda t: (-t[0], -t[1]))   # best score first, newer wins ties
        return [dict(self.records[i], score=round(s, 4)) for s, i in scored[:k]]


_CN = "零一二三四五六七八九"


def _cn_int(n: int) -> str:
    """Digit-by-digit Chinese numeral, so tool output stays inside the corpus vocabulary."""
    return "".join(_CN[int(d)] for d in str(n))


def make_memory_tools(store: MemoryStore, k: int = 3, remember_name: str = "记住",
                      recall_name: str = "回忆") -> dict:
    """Tool callables for ToolRouter: name -> f(argument) -> text. Names are corpus characters."""
    def remember(arg: str) -> str:
        return f"记住了第{_cn_int(store.add(arg))}条"

    def recall(arg: str) -> str:
        hits = store.search(arg, k=k)
        if not hits:
            return "没有找到记录"
        return "；".join(f"第{_cn_int(h['id'])}条：{h['text']}" for h in hits)
    return {remember_name: remember, recall_name: recall}


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------

def memory_test():
    import tempfile
    try:
        from .agent_runtime import Protocol, ScriptedLM, ToolRouter, contains_verifier, \
            load_modern_model, run_agent, calc_zh, _repo_root, _corpus_path
    except ImportError:  # direct run (flat file / phone) or top-level import
        from agent_runtime import Protocol, ScriptedLM, ToolRouter, contains_verifier, \
            load_modern_model, run_agent, calc_zh, _repo_root, _corpus_path
    base = _repo_root()
    ckpt = base / "checkpoints" / "modern_ckpt.npz"
    if not ckpt.exists():
        ckpt = base / "modern_ckpt.npz"
    _, tok, _ = load_modern_model(ckpt, _corpus_path(base))
    p = Protocol()
    assert set(RESERVED_CHARS) == set(p.reserved_chars()), "memory and protocol must reserve the same characters"

    with tempfile.TemporaryDirectory() as d:
        path = Path(d, "memory.jsonl")
        store = MemoryStore(path)
        a = store.add("用户喜欢喝绿茶。")
        c = store.add("用户的生日是三月五日。")
        b = store.add("项目的截止日期是十一月十五日。")
        assert store.add("用户喜欢喝绿茶。") == a                       # duplicate
        assert len(path.read_text(encoding="utf-8").splitlines()) == 3

        hits = store.search("绿茶怎么样", k=2)
        assert hits and hits[0]["id"] == a, hits
        assert store.search("截止日期")[0]["id"] == b
        assert store.search("天气怎么样") == []

        # Persistence across instances; corrupt lines are skipped and counted.
        with path.open("a", encoding="utf-8") as f:
            f.write("not json\n{\"no_text\": 1}\n")
        reloaded = MemoryStore(path)
        assert reloaded.skipped == 2 and len(reloaded.records) == 3
        assert reloaded.search("生日")[0]["id"] == c
        assert reloaded.add("新的记忆。") == 4                            # ids continue

        for bad in ("", "x" * 600, "记住《这个》"):
            try:
                reloaded.add(bad)
                raise AssertionError(f"accepted bad memory {bad[:20]!r}")
            except ValueError:
                pass

        # End to end with the trainer's model and vocabulary: session 1 remembers,
        # session 2 (new store, new router) recalls.
        mem_path = Path(d, "s2.jsonl")
        r1 = ToolRouter({"计算": calc_zh, **make_memory_tools(MemoryStore(mem_path))}, tok)
        call_remember = f"{p.call_open}记住{p.name_end}座右铭是慢慢来。{p.call_close}"
        lm1 = ScriptedLM(tok, [call_remember, "记下了"])
        res1 = run_agent(lm1, r1, "问：", contains_verifier("记下"))
        assert res1.ok, res1.events
        assert any("记住了" in e[2] for e in res1.events if e[0] == "tool"), res1.events
        assert MemoryStore(mem_path).records, "remember tool did not persist"

        store2 = MemoryStore(mem_path)
        r2 = ToolRouter({"计算": calc_zh, **make_memory_tools(store2)}, tok)
        call_recall = f"{p.call_open}回忆{p.name_end}座右铭{p.call_close}"
        lm2 = ScriptedLM(tok, [call_recall, "座右铭是慢慢来"])
        res2 = run_agent(lm2, r2, "问：", contains_verifier("慢慢来"))
        assert res2.ok, res2.events
        assert any("慢慢来" in e[2] for e in res2.events if e[0] == "tool"), res2.events
        assert "没有找到" not in " ".join(e[2] for e in res2.events if e[0] == "tool")
        print(f"Memory test OK: {len(store.records)} records, {reloaded.skipped} corrupt lines skipped, "
              f"cross-session recall works")


if __name__ == "__main__":
    import sys
    if "--test" in sys.argv:
        memory_test()
        print("MEMORY TESTS PASSED")
