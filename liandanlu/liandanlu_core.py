#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
炼丹炉 · 一键训练小模型（原型 v0）
====================================
普通人用法：
  1) 有文本文件：  python3 liandanlu.py --text 我的文章.txt --fire small
  2) 直接粘贴：    python3 liandanlu.py          （粘贴文字，单独一行输入 END 结束）
  3) 炼完试吃：    python3 liandanlu.py --load liandan_out/dan.npz --prompt "子曰"

只需要 Python3 + numpy，不用显卡，自己电脑 CPU 就能跑。
炉子自动做：切分段落、去重、留一成做验证（不参与训练，专看有没有真学会）、
按火候预设训练、打印 loss 和生成样例、导出模型（dan.npz）+ 丹方记录。

模型说明（老实话）：字符级小神经网络（上下文窗口 + 隐藏层），几十万到几百万参数。
它学的是你喂的文字的用词和句式味道，不是知识问答；料越集中、越干净，味道越像。
"""
import argparse, hashlib, json, math, os, sys, time
from collections import Counter

import numpy as np

FIRES = {
    #          上下文  字向量  隐藏层  步数  批大小  学习率
    "small":  dict(ctx=16, dim=64,  hid=512,  steps=800,  batch=64, lr=3e-3, label="小火（几分钟，尝个味）"),
    "medium": dict(ctx=24, dim=96,  hid=768,  steps=1500, batch=64, lr=2e-3, label="中火（十几分钟，味道成形）"),
    "large":  dict(ctx=24, dim=96,  hid=1024, steps=2500, batch=64, lr=1.5e-3, label="大火（半小时上下，慢炖）"),
}
FIRE_ALIAS = {"小火": "small", "中火": "medium", "大火": "large",
              "small": "small", "medium": "medium", "large": "large"}
UNK = "�"
MAX_VOCAB = 4000


# ---------------- 备料：切分 / 去重 / 留验证 ----------------
def prepare(raw: str, seed: int):
    paras = [p.strip() for p in raw.replace("\r\n", "\n").split("\n\n")]
    paras = [p for p in paras if len(p) >= 2]
    if len(paras) < 10:  # 没有空行分段就按行切
        paras = [p.strip() for p in raw.splitlines() if len(p.strip()) >= 2]
    seen, uniq, dup = set(), [], 0
    for p in paras:
        key = " ".join(p.split())
        if key in seen:
            dup += 1
        else:
            seen.add(key); uniq.append(p)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    if len(uniq) >= 10:
        n_val = max(1, len(uniq) // 10)
        val = [uniq[i] for i in order[:n_val]]
        train = [uniq[i] for i in order[n_val:]]
    else:  # 料太少：按字切，最后 10% 做验证
        text = "\n\n".join(uniq)
        cut = int(len(text) * 0.9)
        train, val = [text[:cut]], [text[cut:]]
    stats = dict(paras_in=len(paras), paras_dup_removed=dup,
                 paras_train=len(train), paras_val=len(val))
    return "\n\n".join(train), "\n\n".join(val), stats


def build_vocab(text: str):
    cnt = Counter(text)
    chars = [c for c, _ in cnt.most_common(MAX_VOCAB - 1)]
    vocab = [UNK] + chars
    return vocab, {c: i for i, c in enumerate(vocab)}


def encode(text, stoi):
    return np.array([stoi.get(c, 0) for c in text], dtype=np.int32)


# ---------------- 炉体：字符级小神经网络（纯 numpy） ----------------
class Furnace:
    def __init__(self, vocab_size, cfg, seed=7):
        rng = np.random.default_rng(seed)
        self.cfg = cfg
        V, D, H, C = vocab_size, cfg["dim"], cfg["hid"], cfg["ctx"]
        s = lambda *sh: (rng.standard_normal(sh) * 0.05).astype(np.float32)
        self.p = {
            "E":  s(V, D),
            "W1": (rng.standard_normal((C * D, H)) * math.sqrt(2.0 / (C * D))).astype(np.float32),
            "b1": np.zeros(H, dtype=np.float32),
            # 输出层与字向量共享（tied）：先投回字向量维度再与字表比对，
            # 省掉隐藏层×字表的大矩阵，CPU 快数倍，参数也小
            "Wp": (rng.standard_normal((H, D)) * math.sqrt(2.0 / H)).astype(np.float32),
            "b2": np.zeros(V, dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    @property
    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    def _forward(self, X):
        p = self.p
        emb = p["E"][X].reshape(len(X), -1)
        h = np.tanh(emb @ p["W1"] + p["b1"])
        proj = h @ p["Wp"]
        logits = proj @ p["E"].T + p["b2"]
        return emb, h, proj, logits

    @staticmethod
    def _loss(logits, Y):
        z = logits - logits.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return float(-logp[np.arange(len(Y)), Y].mean()), np.exp(logp)

    def train_step(self, X, Y, lr):
        emb, h, proj, logits = self._forward(X)
        loss, probs = self._loss(logits, Y)
        B = len(Y)
        dlogits = probs
        dlogits[np.arange(B), Y] -= 1.0
        dlogits /= B
        grads = {}
        grads["b2"] = dlogits.sum(axis=0)
        dproj = dlogits @ self.p["E"]
        grads["Wp"] = h.T @ dproj
        dh = (dproj @ self.p["Wp"].T) * (1.0 - h * h)
        grads["W1"] = emb.T @ dh
        grads["b1"] = dh.sum(axis=0)
        demb = (dh @ self.p["W1"].T).reshape(X.shape + (-1,))
        grads["E"] = dlogits.T @ proj
        np.add.at(grads["E"], X, demb)
        # Adam
        self.t += 1
        for k in self.p:
            g = grads[k].astype(np.float32)
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        return loss

    def eval_loss(self, data, batch=256, max_batches=20):
        C = self.cfg["ctx"]
        if len(data) <= C + 1:
            return float("nan")
        starts = np.linspace(0, len(data) - C - 1, min(max_batches * batch, len(data) - C - 1)).astype(int)
        losses = []
        for i in range(0, len(starts), batch):
            idx = starts[i:i + batch]
            X = np.stack([data[j:j + C] for j in idx])
            Y = data[idx + C]
            _, _, _, logits = self._forward(X)
            losses.append(self._loss(logits, Y)[0] * len(idx))
        return float(sum(losses) / len(starts))

    def generate(self, vocab, stoi, prompt, n=120, temp=0.8, seed=None):
        rng = np.random.default_rng(seed)
        C = self.cfg["ctx"]
        ids = [stoi.get(c, 0) for c in prompt] or [stoi.get(" ", 0)]
        out = list(prompt)
        for _ in range(n):
            ctx = ([stoi.get("\n", 0)] * C + ids)[-C:]
            _, _, _, logits = self._forward(np.array([ctx], dtype=np.int32))
            z = logits[0].astype(np.float64) / max(temp, 1e-3)
            z -= z.max()
            probs = np.exp(z); probs /= probs.sum()
            nxt = int(rng.choice(len(vocab), p=probs))
            ids.append(nxt)
            out.append(vocab[nxt])
        return "".join(out)


def save_dan(model, vocab, cfg, path):
    np.savez(path, vocab=np.array(vocab), cfg=json.dumps(cfg), **model.p)


def load_dan(path):
    d = np.load(path, allow_pickle=False)
    vocab = [str(c) for c in d["vocab"]]
    cfg = json.loads(str(d["cfg"]))
    model = Furnace(len(vocab), cfg)
    for k in model.p:
        model.p[k] = d[k].astype(np.float32)
    return model, vocab, {c: i for i, c in enumerate(vocab)}, cfg


# ---------------- 开炉 ----------------
def main():
    ap = argparse.ArgumentParser(description="炼丹炉：一键训练小模型")
    ap.add_argument("--text", help="料：文本文件路径（不给就进入粘贴模式）")
    ap.add_argument("--fire", default="small", help="火候：small/小火、medium/中火、large/大火")
    ap.add_argument("--steps", type=int, help="覆盖预设步数（可选）")
    ap.add_argument("--out", default="liandan_out", help="出丹目录（默认 liandan_out）")
    ap.add_argument("--prompt", default="", help="生成样例的开头（可选）")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--load", help="试吃已炼好的丹：dan.npz 路径")
    args = ap.parse_args()

    if args.load:
        model, vocab, stoi, cfg = load_dan(args.load)
        prompt = args.prompt or "子曰"
        print(model.generate(vocab, stoi, prompt, n=200, seed=args.seed))
        return

    if args.text:
        with open(args.text, encoding="utf-8", errors="replace") as f:
            raw = f.read()
        source = os.path.basename(args.text)
    else:
        print("把要炼的文字粘贴进来，单独一行输入 END 结束：")
        lines = []
        for line in sys.stdin:
            if line.strip() in ("END", "结束"):
                break
            lines.append(line)
        raw = "".join(lines)
        source = "粘贴文本"
    if len(raw.strip()) < 500:
        print("料太少了（不足 500 字），炼不出味道。至少给几千字，几万字更好。")
        sys.exit(1)

    fire_key = FIRE_ALIAS.get(args.fire)
    if not fire_key:
        print("火候只能选 small/中火/large 这一档"); sys.exit(1)
    cfg = dict(FIRES[fire_key])
    if args.steps:
        cfg["steps"] = args.steps

    t0 = time.time()
    train_text, val_text, stats = prepare(raw, args.seed)
    if len(train_text) < 2000:
        print(f"去重后只剩 {len(train_text)} 字训练料，太少或太重复，炼不出味道。"
              "换一份几千字以上、内容不重复的文字再来。")
        sys.exit(1)
    vocab, stoi = build_vocab(train_text + val_text)
    train_ids, val_ids = encode(train_text, stoi), encode(val_text, stoi)
    if len(val_ids) <= cfg["ctx"] + 1 and len(train_ids) > cfg["ctx"] * 4:
        # 料太集中去重后验证段太短：从训练尾部划一段做验证（仍不参与训练）
        cut = min(max(cfg["ctx"] * 4, len(train_ids) // 10), len(train_ids) // 2)
        val_ids, train_ids = train_ids[-cut:], train_ids[:-cut]
    model = Furnace(len(vocab), cfg, seed=args.seed)
    print(f"备料：{stats['paras_in']} 段，去重 {stats['paras_dup_removed']} 段，"
          f"训练 {stats['paras_train']} 段 / 验证 {stats['paras_val']} 段（验证不参与训练）")
    print(f"字表 {len(vocab)} 字，模型 {model.n_params:,} 参数，火候 {cfg['label']}，{cfg['steps']} 步")
    prompt = args.prompt or train_text[:6].replace("\n", "")
    val0 = model.eval_loss(val_ids)
    print(f"开炉前验证 loss {val0:.3f}（瞎猜约 {math.log(len(vocab)):.3f}）")
    print("样例（没炼之前）:", model.generate(vocab, stoi, prompt, n=60, seed=args.seed).replace("\n", " "))

    rng = np.random.default_rng(args.seed)
    C, B = cfg["ctx"], cfg["batch"]
    curve, ema = [], None
    report_every = max(1, cfg["steps"] // 10)
    for step in range(1, cfg["steps"] + 1):
        idx = rng.integers(0, len(train_ids) - C - 1, size=B)
        X = np.stack([train_ids[j:j + C] for j in idx])
        Y = train_ids[idx + C]
        lr = cfg["lr"] * (0.5 * (1 + math.cos(math.pi * step / cfg["steps"])) * 0.9 + 0.1)
        loss = model.train_step(X, Y, lr)
        ema = loss if ema is None else 0.95 * ema + 0.05 * loss
        if step % report_every == 0 or step == 1:
            val = model.eval_loss(val_ids)
            curve.append(dict(step=step, train=round(float(ema), 4), val=round(val, 4)))
            print(f"  第 {step}/{cfg['steps']} 步  训练 loss {ema:.3f}  验证 loss {val:.3f}  "
                  f"已用 {time.time()-t0:.0f} 秒")
    sample = model.generate(vocab, stoi, prompt, n=200, seed=args.seed)
    dur = time.time() - t0
    print(f"\n出丹！用时 {dur:.0f} 秒。样例（开头「{prompt}」）：")
    print(sample)

    os.makedirs(args.out, exist_ok=True)
    dan_path = os.path.join(args.out, "dan.npz")
    save_dan(model, vocab, cfg, dan_path)
    recipe = dict(
        source=source, raw_chars=len(raw),
        raw_sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        **stats, train_chars=len(train_text), val_chars=len(val_text),
        vocab_size=len(vocab), n_params=model.n_params,
        fire=fire_key, cfg=cfg, duration_sec=round(dur, 1),
        val_loss_before=round(val0, 4), loss_curve=curve,
        sample_prompt=prompt, sample=sample,
        note="字符级小模型，学的是用词句式味道，不是知识问答；验证集未参与训练。",
    )
    with open(os.path.join(args.out, "danfang.json"), "w", encoding="utf-8") as f:
        json.dump(recipe, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "danfang.md"), "w", encoding="utf-8") as f:
        f.write(f"# 丹方\n\n- 料：{source}，{len(raw):,} 字（sha256 {recipe['raw_sha256'][:12]}…）\n"
                f"- 备料：{stats['paras_in']} 段，去重 {stats['paras_dup_removed']}，"
                f"训练 {stats['paras_train']} 段 / 验证 {stats['paras_val']} 段\n"
                f"- 火候：{cfg['label']}，{cfg['steps']} 步，模型 {model.n_params:,} 参数\n"
                f"- 用时：{dur:.0f} 秒；验证 loss {val0:.3f} → {curve[-1]['val']:.3f}\n"
                f"- 样例（开头「{prompt}」）：\n\n> {sample}\n\n"
                f"试吃：`python3 liandanlu.py --load {dan_path} --prompt \"你的开头\"`\n")
    print(f"\n丹在 {dan_path}，丹方在 {args.out}/danfang.md")


if __name__ == "__main__":
    main()


# ---------------- v1.0: 可被 GUI 调用的训练入口 ----------------
VERSION = "1.0.0"

class TrainStopped(Exception):
    pass

def train_text(raw, fire_key="small", steps=None, prompt="", seed=7,
               source="粘贴文本", progress_cb=None, should_stop=None):
    """训练并返回 (model, vocab, stoi, recipe dict)。progress_cb(step,total,train_ema,val)。"""
    if len(raw.strip()) < 500:
        raise ValueError("料太少了（不足 500 字），炼不出味道。至少给几千字，几万字更好。")
    cfg = dict(FIRES[fire_key])
    if steps:
        cfg["steps"] = int(steps)
    t0 = time.time()
    train_body, val_body, stats = prepare(raw, seed)
    if len(train_body) < 2000:
        raise ValueError(f"去重后只剩 {len(train_body)} 字训练料，太少或太重复。换一份几千字以上、内容不重复的文字再来。")
    vocab, stoi = build_vocab(train_body + val_body)
    train_ids, val_ids = encode(train_body, stoi), encode(val_body, stoi)
    if len(val_ids) <= cfg["ctx"] + 1 and len(train_ids) > cfg["ctx"] * 4:
        cut = min(max(cfg["ctx"] * 4, len(train_ids) // 10), len(train_ids) // 2)
        val_ids, train_ids = train_ids[-cut:], train_ids[:-cut]
    model = Furnace(len(vocab), cfg, seed=seed)
    prompt = prompt or train_body[:6].replace("\n", "")
    val0 = model.eval_loss(val_ids)
    before = model.generate(vocab, stoi, prompt, n=80, seed=seed)
    rng = np.random.default_rng(seed)
    C, B = cfg["ctx"], cfg["batch"]
    curve, ema = [], None
    report_every = max(1, cfg["steps"] // 40)
    for step in range(1, cfg["steps"] + 1):
        if should_stop and should_stop():
            raise TrainStopped()
        idx = rng.integers(0, len(train_ids) - C - 1, size=B)
        X = np.stack([train_ids[j:j + C] for j in idx])
        Y = train_ids[idx + C]
        lr = cfg["lr"] * (0.5 * (1 + math.cos(math.pi * step / cfg["steps"])) * 0.9 + 0.1)
        loss = model.train_step(X, Y, lr)
        ema = loss if ema is None else 0.95 * ema + 0.05 * loss
        if step % report_every == 0 or step == 1 or step == cfg["steps"]:
            val = model.eval_loss(val_ids)
            curve.append(dict(step=step, train=round(float(ema), 4), val=round(val, 4)))
            if progress_cb:
                progress_cb(step, cfg["steps"], float(ema), float(val))
    sample = model.generate(vocab, stoi, prompt, n=200, seed=seed)
    dur = time.time() - t0
    recipe = dict(
        version=VERSION, source=source, raw_chars=len(raw),
        raw_sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        **stats, train_chars=len(train_body), val_chars=len(val_body),
        vocab_size=len(vocab), n_params=model.n_params,
        fire=fire_key, cfg=cfg, duration_sec=round(dur, 1),
        val_loss_before=round(val0, 4), loss_curve=curve,
        sample_prompt=prompt, sample_before=before, sample=sample,
        note="字符级小模型，学的是用词句式味道，不是知识问答；验证集未参与训练。",
    )
    return model, vocab, stoi, recipe

def write_danfang(recipe, out_dir, dan_path):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "danfang.json"), "w", encoding="utf-8") as f:
        json.dump(recipe, f, ensure_ascii=False, indent=2)
    last_val = recipe["loss_curve"][-1]["val"] if recipe["loss_curve"] else float("nan")
    with open(os.path.join(out_dir, "danfang.md"), "w", encoding="utf-8") as f:
        f.write(f"# 丹方 · 炼丹炉 v{recipe.get('version', VERSION)}\n\n"
                f"- 料：{recipe['source']}，{recipe['raw_chars']:,} 字（sha256 {recipe['raw_sha256'][:12]}…）\n"
                f"- 备料：{recipe['paras_in']} 段，去重 {recipe['paras_dup_removed']}，"
                f"训练 {recipe['paras_train']} 段 / 验证 {recipe['paras_val']} 段\n"
                f"- 火候：{recipe['cfg']['label']}，{recipe['cfg']['steps']} 步，模型 {recipe['n_params']:,} 参数\n"
                f"- 用时：{recipe['duration_sec']:.0f} 秒；验证 loss {recipe['val_loss_before']:.3f} → {last_val:.3f}\n"
                f"- 开炉前样例：\n\n> {recipe.get('sample_before','')}\n\n"
                f"- 出丹样例（开头「{recipe['sample_prompt']}」）：\n\n> {recipe['sample']}\n\n"
                f"老实话：{recipe['note']}\n")
