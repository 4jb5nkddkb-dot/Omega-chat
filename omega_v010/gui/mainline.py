#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""主线「书成紫薇动，律定凤凰训」（v24，按用户 2026-12-20 设计稿
omega-game.html + Omega.md 重做）。

星对石循环：玩家是北极星下凡的紫薇星石，名字自起、封号紫薇；
三纪三次补天——青阳（过去·补地）1–26 关、红阳（现在·补人）
27–53 关、白阳（未来·补天）54–81 关，第 81 关北极星为终点。
菩提老祖=上一纪紫薇封号，孙悟空=本纪紫薇封号，都不是玩家本名。
双进度：书（大品天仙诀 109 字，经历落字）/ 律（每关抉择计入
专注·幸运·神秘，训练定律）。纪末 26/53/80 为补字 Boss，81 写心得。
第一关接模型小关保留（护栏不变）：云端免费/闭源/本地各一分。
纯呈现/记录层，规则代码定，模型不参与判分。
状态存 save_dir/mainline_state.json，坏了当新状态不崩；旧存档
（character/level1_connected）照常读。
"""
from __future__ import annotations
import json
from pathlib import Path

MAINLINE_NAME = "书成紫薇动，律定凤凰训"
TAGLINE = "一场游戏一场梦，一场游戏一场人生，谁都能来经历一场"
INTRO_VERSE = "显密圆通真妙诀，惜修性命无他说。"
INTRO_LINE = "你从天上落下，要在人间补天三次。"
PLAYER_TITLE = "紫薇"          # 封号；本名玩家自起
TOTAL_LEVELS = 81
# (纪名, 时, 补什么, 起关, 止关, 主色, 纪末Boss关)
ERA_INFO = (
    ("青阳", "过去", "补地", 1, 26, "#5B8C7A", 26),
    ("红阳", "现在", "补人", 27, 53, "#B5443A", 53),
    ("白阳", "未来", "补天", 54, 81, "#CFCAC0", 80),
)
ERAS = tuple(e[0] for e in ERA_INFO)
CHARACTERS = {  # 封号对照（旧存档兼容；玩家不再选这两个）
    "菩提老祖": "上一纪紫薇的封号",
    "悟空": "本纪紫薇的封号（孙悟空）",
}
LEVEL1_SOURCES = ("云端免费", "闭源", "本地")
LEVEL1_PASS_SCORE = 2
GUARD_LINES = (
    "钥匙自带，只存本地，不转发不抽成",
    "免费额度只用自己的账号，不池化、不绕限流",
    "分数本地累加，不做公开排行榜",
)
# 大品天仙诀 109 字：按关分配，纪末补字空位留给 Boss
FULL_TEXT = ("显密圆通真妙诀惜修性命无他说都来总是精气神谨固牢藏休漏泄"
             "休漏泄体中藏汝受吾传道自昌口诀记来多有益屏除邪欲得清凉"
             "得清凉光皎洁好向丹台赏明月月藏玉兔日藏乌自有龟蛇相盘结"
             "相盘结性命坚却能火里种金莲攒簇五行颠倒用功完随作佛和仙")
BOSS_BLANKS = ((3, 11, 19, 27, 35), (45, 53, 61, 69, 77), (85, 92, 99, 106))
BOSS_LEVELS = {26: 0, 53: 1, 80: 2}          # 关 -> 纪序
ERA_CHAR_RANGE = ((0, 41), (41, 82), (82, 109))
TAG_NAMES = {"f": "专注", "l": "幸运", "m": "神秘"}
_BLANK_SET = frozenset(i for g in BOSS_BLANKS for i in g)

def _level_char_idx():
    """每关得到的诀字下标（与 html 稿同分配：1–15/27–40 关两字，
    其余一字，81 无字留给心得）。"""
    out, p = {}, 0
    for lv in range(1, 81):
        n = 2 if (lv <= 15 or 27 <= lv <= 40) else 1
        out[lv] = list(range(p, p + n))
        p += n
    out[81] = []
    assert p == len(FULL_TEXT) == 109
    return out

LEVEL_CHAR_IDX = _level_char_idx()

# 81 关大纲（地点, 标题, 剧情, 选项A, 选项B, 标签 f专注/l幸运/m神秘）
LEVELS = [
    ('花果山', '石落凡尘', '醒来只记得一个名字', '听猴群', '回应', 'f'),
    ('花果山', '猴群听令', '猴群围过来，不知是敌是友', '安抚', '退开', 'l'),
    ('水帘洞', '第一块碑文', '洞中有残缺旧碑', '拓印', '留白', 'm'),
    ('花果山', '山果分辨', '果子有甜有毒', '采甜', '采全', 'l'),
    ('山涧', '溪水映星', '水中影子亮了一瞬', '记下', '留空', 'm'),
    ('林间', '第一只小妖', '小妖认出石头的来历', '对话', '战斗', 'f'),
    ('山岭', '风起石落', '石头被吹下山脊', '攀爬', '等风停', 'f'),
    ('高老庄', '初识人情', '村民把石头当成怪物', '友善', '疏远', 'l'),
    ('高老庄', '丢失的木梳', '有人怀疑外乡人', '找回', '澄清', 'l'),
    ('流沙河', '深浅难辨', '河面平静，不知哪里能踩', '走左', '走右', 'f'),
    ('流沙河', '水中妖影', '妖影跟随，却不出手', '迎战', '绕行', 'f'),
    ('林间', '旧路标', '树干刻着废村的方向', '前往', '不去', 'l'),
    ('山道', '老者讲古', '传说说到一半停下', '追问', '沉默', 'm'),
    ('取经路', '远望师徒', '一行人的背影像要它记住什么', '跟上', '停下', 'm'),
    ('取经路', '雨中前行', '天色骤变，大雨倾盆', '冒雨', '避雨', 'f'),
    ('盘丝洞', '蛛网取舍', '要舍弃一件随身之物', '舍弃', '保留', 'f'),
    ('盘丝洞', '出口线索', '蛛丝纹路藏着出路', '循纹', '试探', 'l'),
    ('黑风山', '失物回声', '风中传来断续的呼唤', '循声', '等待', 'l'),
    ('黑风山', '山神前世', '山神说石头曾在天上发光', '问', '不问', 'm'),
    ('山谷', '石上刻痕', '石头落地处留下刻痕', '补记', '留白', 'm'),
    ('林间', '白骨幻影', '幻影要石头承认自己是凡人', '拒绝', '承认', 'f'),
    ('山村', '送信', '信封上没有收件人', '送信', '拆信', 'l'),
    ('山村', '北极星的纸', '信中夹着画有北极星的纸', '带走', '留下', 'm'),
    ('河畔', '水中紫光', '倒影里透出一道紫色的光', '应考', '躲开', 'f'),
    ('山顶', '远方的路', '远处一片看不清的光', '俯瞰', '前行', 'f'),
    ('凡间', '地陷之兽', '补地之战，纪末 Boss', '补字', '补字', 'f'),
    ('水帘洞', '孙悟空初见', '他认出石头，只说你终于回来了', '追问', '点头', 'l'),
    ('花果山', '猴群认主', '猴群跪拜，场面混乱', '安抚', '顺其自然', 'l'),
    ('水帘洞', '论道', '他问星为何要落下', '认真作答', '敷衍', 'f'),
    ('高老庄', '八戒误会', '八戒把石头当成妖怪', '化解', '压服', 'l'),
    ('高老庄', '八戒旧事', '他曾是被贬下凡的神', '安慰', '质疑', 'm'),
    ('流沙河', '沙僧守河', '沙僧不让石头过河', '说服', '等待', 'f'),
    ('流沙河', '沙僧心事', '守了很久，不知守的是什么', '回应', '沉默', 'm'),
    ('取经路', '师徒相认', '唐僧认出这是补天之石', '跟随', '拒绝', 'f'),
    ('取经路', '唐僧问道', '唐僧问：取经为何？', '答案甲', '答案乙', 'm'),
    ('天宫', '旧星官', '星官记得它的名字，却不愿多说', '追问', '不问', 'm'),
    ('天宫', '玉帝考问', '玉帝问它为何下凡', '战斗', '辩解', 'f'),
    ('五指山', '旧日封印', '碑上刻着石头的名字', '靠近', '远离', 'm'),
    ('五指山', '解开封印', '想起它曾守在北极星旁', '考核', '跳过', 'f'),
    ('火焰山', '同行分歧', '同行者因方向争执', '调和', '让一方退出', 'l'),
    ('火焰山', '铁扇公主', '她要的不是扇子，是一个答案', '回答', '反问', 'f'),
    ('火焰山', '借扇之路', '机关上刻着星图', '对照星图', '强行通过', 'f'),
    ('通天河', '河伯请托', '信中写着一件旧事', '送信', '质问', 'l'),
    ('通天河', '白龙马现身', '他本是龙族，被贬为凡马', '接纳', '拒绝', 'l'),
    ('通天河', '龙马身世', '他的过错与石头相似', '共鸣', '保持距离', 'm'),
    ('雷音寺', '佛门叩问', '门上写着心中有光者入', '叩门', '绕行', 'f'),
    ('天竺国', '人间王城', '繁华之下隐隐不安', '观察', '介入', 'l'),
    ('天竺国', '王城假象', '繁华底下藏着被困的妖怪', '拆穿', '对话', 'f'),
    ('狮驼岭', '狮精挑衅', '要求一对一决斗', '派出谁', '亲自上', 'l'),
    ('狮驼岭', '合力破阵', '阵法需要同行者合力', '调动全员', '单人突破', 'l'),
    ('灵山', '山门之问', '神将问：取经还是归位？', '答取经', '答归位', 'm'),
    ('灵山', '同行去留', '同行者各有去向', '留下', '放行', 'l'),
    ('灵山', '离散之妖', '红阳纪末 Boss', '补字', '补字', 'l'),
    ('南海', '星落的消息', '海水映出坠落的星', '前往', '观望', 'f'),
    ('南海', '观音指引', '石中有星，星中有石', '追问', '接受', 'm'),
    ('天宫', '北极星的影子', '星图的空位亮起一线', '触碰', '不触碰', 'm'),
    ('天宫', '星对石线索', '两颗光在同一刻亮起', '考核', '跳过', 'f'),
    ('花果山', '归途故地', '猴群仍在等它', '重访', '路过', 'l'),
    ('水帘洞', '石上第一笔', '石壁上有一片空白', '刻字', '留白', 'm'),
    ('高老庄', '旧友重逢', '村民说它曾帮过他们', '回忆', '不提', 'l'),
    ('流沙河', '河底星光', '光中有剑，剑身刻着补天', '战斗', '避开', 'f'),
    ('取经路', '分道扬镳', '同行者说他有自己的路', '放行', '挽留', 'l'),
    ('女儿国', '凤凰踪迹', '池边羽毛泛着紫光', '循迹', '停下', 'f'),
    ('女儿国', '凤凰第一课', '凤凰要它先学会听', '倾听', '发问', 'f'),
    ('车迟国', '三道考验', '力、智、心三关', '先力', '先心', 'f'),
    ('车迟国', '律的考核', '考官要它证明律已学会', '考核', '自陈', 'f'),
    ('朱紫国', '凤凰染病', '羽毛失去了光泽', '找病因', '找药', 'l'),
    ('朱紫国', '救治代价', '药需要用石头的一部分来换', '付出', '保留', 'm'),
    ('乌鸡国', '旧国遗迹', '遗迹刻着补天的旧史', '深入', '浅探', 'f'),
    ('乌鸡国', '石头前世', '壁画显示它是北极星的碎光', '接受', '拒绝', 'm'),
    ('盘丝洞', '再遇旧敌', '妖精说它欠一个答案', '战斗', '给出答案', 'm'),
    ('狮驼岭', '收束时刻', '同行者各自回到原位', '带领收束', '放下', 'f'),
    ('比丘国', '假象真相', '国王以假象困住百姓', '找破绽', '直接揭穿', 'f'),
    ('比丘国', '律定凤凰训', '要把律写成可以传下去的规则', '考核', '自拟规则', 'f'),
    ('天竺国', '补天最后一块', '要找到自己的那一块', '地点甲', '地点乙', 'l'),
    ('通天河', '归途回望', '看见青阳、红阳两纪的足迹', '回望', '前行', 'm'),
    ('雷音寺', '佛光照石', '石上刻字开始发光', '接受', '拒绝', 'm'),
    ('灵山', '石头写满', '只剩一小块空白', '留言', '留白', 'm'),
    ('灵山', '星光渐亮', '北极星的方向清晰可见', '总考', '跳过', 'f'),
    ('天宫', '过去的自己', '守最后一关的是过去的自己', '战斗', '对话', 'f'),
    ('北极星', '终点', '石头归位，成为最亮的星', '心得', '心得', 'f'),
]
assert len(LEVELS) == TOTAL_LEVELS

# ---- 英文文案（v24 中英互换全覆盖：三纪/81关/双进度/命名）----
ERA_INFO_EN = (
    ("Qingyang", "Past", "Mend the Earth"),
    ("Hongyang", "Present", "Mend the People"),
    ("Baiyang", "Future", "Mend the Sky"),
)
MAINLINE_NAME_EN = "The Book Moves Ziwei, the Law Trains the Phoenix"
INTRO_LINE_EN = "You fell from the sky, to mend it three times on earth."
TAG_NAMES_EN = {"f": "Focus", "l": "Luck", "m": "Mystery"}
LEVEL1_SOURCES_EN = {"云端免费": "Cloud free tier", "闭源": "Closed-source",
                     "本地": "Local"}
GUARD_LINES_EN = (
    "Your key stays on your machine — never forwarded, no cut taken",
    "Free tiers only on your own account — no pooling, no bypassing",
    "Scores stay local — no public leaderboard",
)
# 81 关英文（地点, 标题, 剧情, 选项A, 选项B），与 LEVELS 一一对应
LEVELS_EN = [
    ('Flower-Fruit Mountain', 'The Stone Falls', 'You wake remembering only one name', 'Listen to the monkeys', 'Answer them'),
    ('Flower-Fruit Mountain', 'The Monkey Troop', 'Monkeys gather — friend or foe?', 'Calm them', 'Step back'),
    ('Water-Curtain Cave', 'The First Stele', 'A broken old stele stands in the cave', 'Make a rubbing', 'Leave it blank'),
    ('Flower-Fruit Mountain', 'Sweet or Poison', 'Some fruits are sweet, some are poison', 'Pick the sweet', 'Pick them all'),
    ('Mountain Stream', 'Star in the Water', 'Your reflection flashes for an instant', 'Write it down', 'Leave it empty'),
    ('The Woods', 'The First Demon', 'A little demon knows where the stone came from', 'Talk', 'Fight'),
    ('The Ridge', 'Wind Takes the Stone', 'Wind blows the stone off the ridge', 'Climb back', 'Wait out the wind'),
    ('Gao Village', 'First Humans', 'Villagers take the stone for a monster', 'Be kind', 'Keep distance'),
    ('Gao Village', 'The Lost Comb', 'Someone suspects the stranger', 'Find it', 'Clear your name'),
    ('Flowing-Sand River', 'Shallow or Deep', 'The river is calm; where can you step?', 'Go left', 'Go right'),
    ('Flowing-Sand River', 'Shadow in the Water', 'A demon shadow follows but never strikes', 'Face it', 'Go around'),
    ('The Woods', 'The Old Signpost', 'A tree is carved with the way to a ruined village', 'Go there', 'Stay away'),
    ('Mountain Path', 'The Old Man\'s Tale', 'His legend stops halfway', 'Ask more', 'Stay silent'),
    ('Pilgrim Road', 'The Distant Party', 'Their backs seem to ask you to remember', 'Follow', 'Stop'),
    ('Pilgrim Road', 'Rain on the Road', 'The sky turns; rain pours down', 'Walk through rain', 'Take shelter'),
    ('Spider Cave', 'What to Leave', 'You must give up one thing you carry', 'Give it up', 'Keep it'),
    ('Spider Cave', 'Threads of Escape', 'The web\'s pattern hides a way out', 'Follow the pattern', 'Probe ahead'),
    ('Black-Wind Mountain', 'Echo of the Lost', 'Broken calls drift on the wind', 'Follow the voice', 'Wait'),
    ('Black-Wind Mountain', 'The Mountain God', 'He says the stone once shone in heaven', 'Ask', 'Don\'t ask'),
    ('The Valley', 'Marks on the Stone', 'The landing left marks on the stone', 'Add a note', 'Leave blank'),
    ('The Woods', 'White-Bone Phantom', 'It wants the stone to admit it is mortal', 'Refuse', 'Admit it'),
    ('Mountain Village', 'The Letter', 'The envelope has no recipient', 'Deliver it', 'Open it'),
    ('Mountain Village', 'Paper of the North Star', 'Inside the letter: a drawing of the North Star', 'Take it', 'Leave it'),
    ('Riverbank', 'Violet Light', 'A violet light shines in your reflection', 'Take the test', 'Hide'),
    ('The Summit', 'The Far Road', 'A light too distant to see clearly', 'Look down', 'Walk on'),
    ('The Mortal World', 'Beast of the Sunken Earth', 'Mend-the-Earth battle, era Boss', 'Fill the characters', 'Fill the characters'),
    ('Water-Curtain Cave', 'Meeting Wukong', 'He knows the stone: "You finally came back."', 'Ask why', 'Nod'),
    ('Flower-Fruit Mountain', 'Monkeys Bow', 'The troop kneels; chaos everywhere', 'Calm them', 'Let it be'),
    ('Water-Curtain Cave', 'Talking of the Way', 'He asks why a star would fall', 'Answer truly', 'Brush it off'),
    ('Gao Village', 'Bajie\'s Mistake', 'Bajie takes the stone for a demon', 'Make peace', 'Subdue him'),
    ('Gao Village', 'Bajie\'s Past', 'He was once a god cast down to earth', 'Comfort him', 'Question him'),
    ('Flowing-Sand River', 'Sha Seng Guards the River', 'He will not let the stone cross', 'Persuade', 'Wait'),
    ('Flowing-Sand River', 'Sha Seng\'s Heart', 'He has guarded so long he forgot what for', 'Answer him', 'Stay silent'),
    ('Pilgrim Road', 'Recognized', 'Tang Seng sees the sky-mending stone', 'Follow him', 'Refuse'),
    ('Pilgrim Road', 'Tang Seng Asks', '"Why seek the scriptures?"', 'Answer A', 'Answer B'),
    ('Heavenly Palace', 'The Old Star Official', 'He remembers your name but won\'t say more', 'Press him', 'Don\'t ask'),
    ('Heavenly Palace', 'The Jade Emperor', 'He asks why you descended', 'Fight', 'Explain'),
    ('Five-Finger Mountain', 'The Old Seal', 'Your name is carved on the stele', 'Go closer', 'Stay away'),
    ('Five-Finger Mountain', 'Breaking the Seal', 'You recall guarding beside the North Star', 'Take the trial', 'Skip it'),
    ('Flaming Mountain', 'Companions Divide', 'Your companions argue over the road', 'Reconcile', 'Let one leave'),
    ('Flaming Mountain', 'Princess Iron Fan', 'She wants not the fan, but an answer', 'Answer', 'Ask back'),
    ('Flaming Mountain', 'Borrowing the Fan', 'A star chart is carved on the mechanism', 'Read the chart', 'Force through'),
    ('Heaven-Reaching River', 'The River Lord\'s Plea', 'His letter tells an old story', 'Deliver it', 'Question him'),
    ('Heaven-Reaching River', 'The White Dragon Horse', 'A dragon prince, demoted to a horse', 'Accept him', 'Refuse'),
    ('Heaven-Reaching River', 'The Dragon Horse\'s Fault', 'His fault resembles the stone\'s', 'Resonate', 'Keep distance'),
    ('Thunderclap Monastery', 'Knocking on the Gate', '"Those with light in their heart may enter."', 'Knock', 'Go around'),
    ('Tianzhu Kingdom', 'The Mortal Capital', 'Beneath the bustle, unease', 'Observe', 'Intervene'),
    ('Tianzhu Kingdom', 'The Capital\'s Illusion', 'A trapped demon hides under the splendor', 'Expose it', 'Talk to it'),
    ('Lion-Camel Ridge', 'The Lion\'s Challenge', 'It demands a duel, one on one', 'Send someone', 'Go yourself'),
    ('Lion-Camel Ridge', 'Breaking the Formation', 'The formation needs all companions together', 'Rally everyone', 'Go alone'),
    ('Spirit Mountain', 'Question at the Gate', '"Scriptures, or return to your place?"', 'Answer: scriptures', 'Answer: return'),
    ('Spirit Mountain', 'Companions Part', 'Each companion has somewhere to go', 'Ask them to stay', 'Let them go'),
    ('Spirit Mountain', 'The Scattered Demon', 'Hongyang era Boss', 'Fill the characters', 'Fill the characters'),
    ('South Sea', 'News of a Fallen Star', 'The sea reflects a falling star', 'Go see', 'Watch'),
    ('South Sea', 'Guanyin\'s Guidance', '"In the stone, a star; in the star, a stone."', 'Ask more', 'Accept'),
    ('Heavenly Palace', 'Shadow of the North Star', 'An empty place in the chart lights up', 'Touch it', 'Don\'t touch'),
    ('Heavenly Palace', 'Star and Stone', 'Two lights shine in the same instant', 'Take the trial', 'Skip it'),
    ('Flower-Fruit Mountain', 'Home Again', 'The monkeys are still waiting', 'Visit again', 'Pass by'),
    ('Water-Curtain Cave', 'The First Stroke', 'A blank space on the stone wall', 'Carve a word', 'Leave blank'),
    ('Gao Village', 'Old Friends', 'Villagers say you once helped them', 'Remember', 'Say nothing'),
    ('Flowing-Sand River', 'Starlight Below', 'A sword in the light, carved "Mend the Sky"', 'Fight', 'Evade'),
    ('Pilgrim Road', 'Parting Ways', 'A companion says his road is his own', 'Let him go', 'Ask him to stay'),
    ('Women\'s Kingdom', 'Phoenix Traces', 'A feather by the pool glows violet', 'Follow the trail', 'Stop'),
    ('Women\'s Kingdom', 'The Phoenix\'s First Lesson', 'The phoenix asks you to learn to listen', 'Listen', 'Ask'),
    ('Chechi Kingdom', 'Three Trials', 'Strength, wisdom, heart', 'Strength first', 'Heart first'),
    ('Chechi Kingdom', 'Trial of the Law', 'Prove the Law has been learned', 'Take the trial', 'State it yourself'),
    ('Zhuzi Kingdom', 'The Phoenix Falls Ill', 'Its feathers have lost their light', 'Find the cause', 'Find medicine'),
    ('Zhuzi Kingdom', 'The Price of Cure', 'The medicine costs part of the stone', 'Give it', 'Keep it'),
    ('Wuji Kingdom', 'Ruins of an Old Kingdom', 'The ruins record an ancient sky-mending', 'Go deep', 'Skim the surface'),
    ('Wuji Kingdom', 'The Stone\'s Past Life', 'A mural: you are splintered light of the North Star', 'Accept', 'Refuse'),
    ('Spider Cave', 'The Old Enemy Again', 'The demon says you owe an answer', 'Fight', 'Give the answer'),
    ('Lion-Camel Ridge', 'The Gathering', 'Companions return to their places', 'Lead the gathering', 'Let go'),
    ('Biqiu Kingdom', 'Illusion and Truth', 'The king traps his people in illusion', 'Find the flaw', 'Expose it directly'),
    ('Biqiu Kingdom', 'The Law Trains the Phoenix', 'Write the Law as rules that can be passed on', 'Take the trial', 'Draft your own rules'),
    ('Tianzhu Kingdom', 'The Last Piece', 'Find your own piece of the sky', 'Place A', 'Place B'),
    ('Heaven-Reaching River', 'Looking Back', 'You see footprints of two eras', 'Look back', 'Walk on'),
    ('Thunderclap Monastery', 'Buddha Light on Stone', 'The carved words begin to glow', 'Accept', 'Refuse'),
    ('Spirit Mountain', 'The Stone, Nearly Full', 'Only a small blank remains', 'Leave words', 'Leave blank'),
    ('Spirit Mountain', 'Starlight Brightens', 'The North Star\'s direction is clear', 'Final trial', 'Skip it'),
    ('Heavenly Palace', 'Your Past Self', 'The last gate is guarded by who you were', 'Fight', 'Talk'),
    ('The North Star', 'The End', 'The stone returns, the brightest star', 'Write your reflection', 'Write your reflection'),
]
assert len(LEVELS_EN) == TOTAL_LEVELS


def era_label(level: int, lang: str = "zh") -> str:
    i = era_index(level)
    return ERA_INFO_EN[i][0] if lang == "en" else ERA_INFO[i][0]

def era_index(level: int) -> int:
    level = max(1, min(TOTAL_LEVELS, int(level)))
    for i, e in enumerate(ERA_INFO):
        if e[3] <= level <= e[4]:
            return i
    return 2

def era_of(level: int) -> str:
    return ERA_INFO[era_index(level)][0]

def level_info(level: int, lang: str = "zh") -> dict:
    level = max(1, min(TOTAL_LEVELS, int(level)))
    place, title, story, a, b, tag = LEVELS[level - 1]
    if lang == "en":
        place, title, story, a, b = LEVELS_EN[level - 1]
    return {"level": level, "place": place, "title": title,
            "story": story, "options": (a, b), "tag": tag,
            "era": era_of(level), "boss": level in BOSS_LEVELS}

def level_title(level: int) -> str:
    return level_info(level)["title"]

def level_chars(level: int) -> str:
    """本关落入书中的诀字（补字空位不在此列，纪末补）。"""
    return "".join(FULL_TEXT[i] for i in LEVEL_CHAR_IDX[int(level)]
                   if i not in _BLANK_SET)

class MainlineState:
    def __init__(self, save_dir=None):
        self.path = Path(save_dir) / "mainline_state.json" if save_dir else None
        self.player_name = ""        # 玩家自起本名，封号紫薇
        self.character = None        # 旧存档字段，兼容读
        self.level1_connected = []
        self.cleared = set()         # 已通过的关
        self.got_chars = set()       # 已得诀字下标（书）
        self.tally = {"f": 0, "l": 0, "m": 0}   # 律：专注/幸运/神秘
        self.choices = {}            # 关 -> 选项下标/心得
        self.final_text = ""
        self._load()

    def _load(self):
        if not self.path:
            return
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.player_name = str(d.get("player_name", ""))[:24]
        if d.get("character") in CHARACTERS:
            self.character = d["character"]
        self.level1_connected = [s for s in d.get("level1_connected", [])
                                 if s in LEVEL1_SOURCES]
        self.cleared = {int(x) for x in d.get("cleared", [])
                        if 1 <= int(x) <= TOTAL_LEVELS}
        self.got_chars = {int(x) for x in d.get("got_chars", [])
                          if 0 <= int(x) < len(FULL_TEXT)}
        t = d.get("tally", {})
        self.tally = {k: max(0, int(t.get(k, 0))) for k in TAG_NAMES}
        self.choices = {str(k): v for k, v in d.get("choices", {}).items()}
        self.final_text = str(d.get("final_text", ""))[:2000]

    def _save(self):
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({
                "player_name": self.player_name,
                "character": self.character,
                "level1_connected": self.level1_connected,
                "cleared": sorted(self.cleared),
                "got_chars": sorted(self.got_chars),
                "tally": self.tally, "choices": self.choices,
                "final_text": self.final_text},
                ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ---- 命名 ----
    def set_player_name(self, name):
        name = str(name or "").strip()[:24]
        if name:
            self.player_name = name
            self._save()
        return self.player_name

    def display_name(self, lang: str = "zh"):
        """「本名」·封号紫薇；没起名时提示。"""
        if lang == "en":
            if self.player_name:
                return f"{self.player_name} · titled Ziwei"
            return "Unnamed yet · the title Ziwei awaits your name"
        if self.player_name:
            return f"{self.player_name} · 封号{PLAYER_TITLE}"
        return "还没起名 · 封号紫薇等你落名"

    def choose_character(self, name):   # 旧接口兼容
        if name in CHARACTERS:
            self.character = name
            self._save()
        return self.character

    # ---- 第一关接模型（保留）----
    def toggle_level1(self, source):
        if source not in LEVEL1_SOURCES:
            return self.level1_score()
        if source in self.level1_connected:
            self.level1_connected.remove(source)
        else:
            self.level1_connected.append(source)
        self._save()
        return self.level1_score()

    def level1_score(self):
        return len(self.level1_connected)

    def level1_passed(self):
        return self.level1_score() >= LEVEL1_PASS_SCORE

    # ---- 81 关推进 ----
    def unlocked_level(self):
        """可走到的最远关：已通过的下一关（重访已过关不限）。"""
        nxt = 1
        while nxt in self.cleared and nxt < TOTAL_LEVELS:
            nxt += 1
        return nxt

    def current_level(self):
        return self.unlocked_level()

    def is_open(self, level):
        return int(level) <= self.unlocked_level()

    def choose(self, level, option_idx):
        """普通关抉择：首次通过落字+计律。返回结果 dict 或 None（未开）。"""
        level = int(level)
        if not self.is_open(level) or level in BOSS_LEVELS or level == 81:
            return None
        info = level_info(level)
        first = level not in self.cleared
        self.choices[str(level)] = int(option_idx)
        chars = ""
        if first:
            self.cleared.add(level)
            if info["options"][0] != info["options"][1]:
                self.tally[info["tag"]] += 1
            for i in LEVEL_CHAR_IDX[level]:
                if i not in _BLANK_SET:
                    self.got_chars.add(i)
            chars = level_chars(level)
            self._save()
        return {"picked": info["options"][int(option_idx)],
                "chars": chars, "tag": info["tag"], "first": first}

    def complete_boss(self, level):
        """纪末补字完成：空位字入书，幸运+1。"""
        level = int(level)
        if level not in BOSS_LEVELS or not self.is_open(level):
            return None
        era = BOSS_LEVELS[level]
        first = level not in self.cleared
        if first:
            self.cleared.add(level)
            self.got_chars.update(BOSS_BLANKS[era])
            self.got_chars.update(i for i in LEVEL_CHAR_IDX[level]
                                  if i not in _BLANK_SET)
            self.tally["l"] += 1
            self._save()
        return {"chars": "".join(FULL_TEXT[i] for i in BOSS_BLANKS[era]),
                "first": first}

    def finish_final(self, text):
        """第 81 关心得：可留空，刻在石上。"""
        if not self.is_open(81):
            return None
        self.final_text = str(text or "").strip()[:2000]
        self.cleared.add(81)
        self._save()
        return {"got": len(self.got_chars), "total": len(FULL_TEXT),
                "tally": dict(self.tally), "text": self.final_text}

    # ---- 双进度 ----
    def book_progress(self):
        """书：已得诀字 / 109。"""
        return len(self.got_chars), len(FULL_TEXT)

    def law_progress(self):
        """律：抉择计入总数 / 81。"""
        return sum(self.tally.values()), TOTAL_LEVELS

    def book_text(self):
        """书末空缺框：已得字显示，未得留白（·）。"""
        return "".join(c if i in self.got_chars else "·"
                       for i, c in enumerate(FULL_TEXT))

# ---- v28 回声与经页：抉择不消失，下一关开口先回响；一生可导出 ----
def echo_line(state: MainlineState, level: int, lang: str = "zh") -> str:
    """上一关的抉择在这一关的回声（确定性文案，模型不参与）。
    没有上一关抉择（第1关/还没走）返回空串。纪首关（27/54）回望上一纪。"""
    level = int(level)
    if level <= 1:
        return ""
    prev = level - 1
    if prev in BOSS_LEVELS:
        era = BOSS_LEVELS[prev]
        if prev not in state.cleared:
            return ""
        chars = "".join(FULL_TEXT[i] for i in BOSS_BLANKS[era])
        if lang == "en":
            return (f"Echo: the blanks you filled — “{chars}” — "
                    "still glow on the stone.")
        return f"回声：你补上的字「{chars}」，还在石上发光。"
    picked = state.choices.get(str(prev))
    if picked is None or prev not in state.cleared:
        return ""
    info = level_info(prev, lang)
    try:
        choice = info["options"][int(picked)]
    except (ValueError, IndexError, TypeError):
        return ""
    if lang == "en":
        return (f"Echo: at {info['place']}, you chose “{choice}”. "
                "The road remembers.")
    return f"回声：在{info['place']}，你选择了「{choice}」。路还记得。"

def biography_text(state: MainlineState, lang: str = "zh") -> str:
    """经页：这一生的传记（只记走过的关与真实抉择，不补造）。"""
    en = lang == "en"
    got, total = state.book_progress()
    lines = []
    if en:
        lines += [f"Scripture Page · {state.display_name('en')}",
                  MAINLINE_NAME_EN, INTRO_LINE_EN,
                  f"Book {got}/{total} characters · "
                  f"Law: Focus {state.tally['f']} / Luck {state.tally['l']} "
                  f"/ Mystery {state.tally['m']} · "
                  f"Levels walked {len(state.cleared)}/81", ""]
    else:
        lines += [f"经页 · {state.display_name()}",
                  MAINLINE_NAME, INTRO_LINE,
                  f"书 {got}/{total} 字 · 律：专注 {state.tally['f']} / "
                  f"幸运 {state.tally['l']} / 神秘 {state.tally['m']} · "
                  f"已走 {len(state.cleared)}/81 关", ""]
    for era_i, (name, when, mend, lo, hi, _c, _b) in enumerate(ERA_INFO):
        walked = [lv for lv in range(lo, hi + 1) if lv in state.cleared]
        if not walked:
            continue
        if en:
            en_name, en_when, en_mend = ERA_INFO_EN[era_i]
            lines.append(f"【{en_name} · {en_when} · {en_mend}】")
        else:
            lines.append(f"【{name} · {when} · {mend}】")
        for lv in walked:
            info = level_info(lv, lang)
            if lv == 81:
                tail = state.final_text or ("(left blank)" if en else "（留空）")
                lines.append(f"  {lv}. {info['place']} · {info['title']}：{tail}"
                             if not en else
                             f"  {lv}. {info['place']} · {info['title']}: {tail}")
            elif lv in BOSS_LEVELS:
                chars = "".join(FULL_TEXT[i]
                                for i in BOSS_BLANKS[BOSS_LEVELS[lv]])
                lines.append(f"  {lv}. {info['place']} · {info['title']}："
                             f"补字「{chars}」" if not en else
                             f"  {lv}. {info['place']} · {info['title']}: "
                             f"filled “{chars}”")
            else:
                picked = state.choices.get(str(lv))
                choice = ""
                if picked is not None:
                    try:
                        choice = info["options"][int(picked)]
                    except (ValueError, IndexError, TypeError):
                        choice = ""
                chars = level_chars(lv)
                seg = f"  {lv}. {info['place']} · {info['title']}"
                if choice:
                    seg += f"：{choice}" if not en else f": {choice}"
                if chars:
                    seg += f"（落字 {chars}）" if not en else f" (chars {chars})"
                lines.append(seg)
        lines.append("")
    if en:
        lines += ["The Book so far:", state.book_text(), "",
                  "Entering the game is birth; leaving is return. "
                  "This page is the biography of one life."]
    else:
        lines += ["书至此：", state.book_text(), "",
                  "进游戏注生，出游戏注死——注死不是死，是轮回。"
                  "经页就是这一生的传记。"]
    return "\n".join(lines)

def map_text(state: MainlineState) -> str:
    """81 关地图文本（终端/无界面时用，与界面同数据）。"""
    cur = state.current_level()
    got, total = state.book_progress()
    law, law_total = state.law_progress()
    lines = [f"主线：{MAINLINE_NAME}", INTRO_VERSE, INTRO_LINE,
             f"你是{state.display_name()}——北极星下凡的星石，"
             "石是下凡的星，星是归位的石。",
             f"书 {got}/{total} 字 · 律 {law}/{law_total} · "
             f"已通过 {len(state.cleared)}/81 关", ""]
    for name, when, mend, lo, hi, _color, _boss in ERA_INFO:
        lines.append(f"【{name} · {when} · {mend}】第 {lo}–{hi} 关")
        cells = []
        for lv in range(lo, hi + 1):
            mark = "●" if lv == cur else ("✓" if lv in state.cleared else "·")
            cells.append(f"{mark}{lv}.{level_title(lv)}")
        for i in range(0, len(cells), 3):
            lines.append("  ".join(cells[i:i + 3]))
        lines.append("")
    lines.append(f"接模型小关：接上一种得一分，累加 {LEVEL1_PASS_SCORE} 分"
                 f"（现在 {state.level1_score()} 分）。")
    for s in LEVEL1_SOURCES:
        lines.append(f"  {'✓' if s in state.level1_connected else '○'} {s}")
    lines.append("把关：" + "；".join(GUARD_LINES) + "。")
    lines.append("进游戏注生，出游戏注死——注死不是死，是轮回。经页就是这一生的传记。")
    return "\n".join(lines)
