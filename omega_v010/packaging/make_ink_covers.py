#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Omega World 水墨封面生成器（v0.1.8 方向，取代旧的深空 omega_cover.svg）。

底子（已由用户确认）：
  ink_base_portrait.webp   600x800  竖版：云雾山路 + 独行取经人 + 右下朱红印章
  ink_base_landscape.webp  1260x1000 横版：同风山水 + 桥 + 取经人 + 右下印章

出图（标题排版后写回本目录，同名覆盖旧的深空版）：
  omega_cover_600x800.png           600x800  竖版主封面
  omega_cover_gumroad_630x500.png   630x500  横版（Gumroad）
  omega_cover_itch_630x500.png      630x500  横版（itch，与 Gumroad 同图）
  omega_cover_steam_library_600x900.png  600x900  竖版加高（Steam 立绘）

标题：OMEGA 小世界 / WORLD OF OMEGA；标语：取经 · 水墨文字冒险 /
PILGRIM · INK · TEXT ADVENTURE。不印版本号。
字体（VM 现有；Windows 上对应宋体/衬线，效果接近）：
  中文：Noto Serif CJK SC Bold（衬线，有书法感）
  拉丁：DejaVu Serif Bold / DejaVu Serif

运行：python3 make_ink_covers.py
"""
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent

INK = (43, 38, 32)        # 墨色字
INK_SOFT = (92, 86, 74)   # 淡墨
VERMILION = (169, 50, 38)  # 朱砂（印章红）

SERIF_CJK_BOLD = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
SERIF_CJK_REG = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
SERIF_LATIN_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
SERIF_LATIN = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"


def font_cjk(size, bold=True):
    return ImageFont.truetype(
        SERIF_CJK_BOLD if bold else SERIF_CJK_REG, size, index=2)


def font_latin(size, bold=False):
    return ImageFont.truetype(
        SERIF_LATIN_BOLD if bold else SERIF_LATIN, size)


def draw_tracked(dr, cx, y, text, font, fill, tracking):
    """居中画一行字，字距 tracking。返回总宽。"""
    widths = [dr.textlength(ch, font=font) for ch in text]
    total = sum(widths) + tracking * max(len(text) - 1, 0)
    x = cx - total / 2
    for ch, w in zip(text, widths):
        dr.text((x, y), ch, font=font, fill=fill)
        x += w + tracking
    return total


def title_block(dr, w, y_top, scale=1.0):
    """标题块：OMEGA / 小世界 / 横线 / WORLD OF OMEGA。返回块底 y。"""
    cx = w // 2
    y = y_top
    draw_tracked(dr, cx, y, "OMEGA", font_latin(int(62 * scale), bold=True),
                 INK, int(14 * scale))
    y += int(78 * scale)
    draw_tracked(dr, cx, y, "小世界", font_cjk(int(58 * scale)),
                 VERMILION, int(12 * scale))
    y += int(76 * scale)
    rule_w = int(210 * scale)
    dr.line([(cx - rule_w // 2, y), (cx + rule_w // 2, y)],
            fill=INK_SOFT, width=max(1, int(2 * scale)))
    y += int(14 * scale)
    draw_tracked(dr, cx, y, "WORLD OF OMEGA",
                 font_latin(int(19 * scale)), INK, int(8 * scale))
    return y + int(26 * scale)


def tagline_block(dr, w, y_top, scale=1.0):
    """底部标语：取经 · 水墨文字冒险 / PILGRIM · INK · TEXT ADVENTURE。"""
    cx = w // 2
    draw_tracked(dr, cx, y_top, "取经 · 水墨文字冒险",
                 font_cjk(int(25 * scale)), INK, int(4 * scale))
    draw_tracked(dr, cx, y_top + int(36 * scale),
                 "PILGRIM · INK · TEXT ADVENTURE",
                 font_latin(int(13 * scale)), INK_SOFT, int(3 * scale))


def cover_portrait():
    im = Image.open(HERE / "ink_base_portrait.webp").convert("RGB")
    dr = ImageDraw.Draw(im)
    bottom = title_block(dr, 600, 46)
    # 标语紧跟标题块放进上半留白（y≈258）：画面下半是取经人、暗石、
    # 印章，整行字放下面会压画；顶部留白才是题字的位置。
    tagline_block(dr, 600, bottom + 18)
    im.save(HERE / "omega_cover_600x800.png")
    print("omega_cover_600x800.png", im.size)


def cover_landscape():
    im = Image.open(HERE / "ink_base_landscape.webp").convert("RGB")
    im = im.resize((630, 500), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    # 横版上半是空天：标题块全部放上面，底部山水不压字。
    title_block(dr, 630, 26, scale=0.66)
    tagline_block(dr, 630, 168, scale=0.72)
    for name in ("omega_cover_gumroad_630x500.png",
                 "omega_cover_itch_630x500.png"):
        im.save(HERE / name)
        print(name, im.size)


def cover_square():
    """方形缩略图 1000x1000（Gumroad Thumbnail：方形、≥600px）：
    宣纸底 + 标题块在上 + 竖版底子的山水路段在下，取经人和印章都在。
    不用整张竖版硬压成方形——那样上半留白太多，缩略图里看着发白。"""
    base = Image.open(HERE / "ink_base_portrait.webp").convert("RGB")
    top_rows = base.crop((0, 0, 600, 6)).resize((1, 1))
    paper = top_rows.getpixel((0, 0))
    im = Image.new("RGB", (1000, 1000), paper)
    # 山水段：取竖版 y 330~800（群山、山路、取经人、印章），缩到 1000 宽。
    scene = base.crop((0, 330, 600, 800)).resize((1000, 783), Image.LANCZOS)
    # 顶部 70px 羽化进宣纸，避免生硬的横切。
    mask = Image.new("L", (1000, 783), 255)
    md = ImageDraw.Draw(mask)
    for y in range(70):
        md.line([(0, y), (1000, y)], fill=int(255 * y / 70))
    im.paste(scene, (0, 217), mask)
    dr = ImageDraw.Draw(im)
    bottom = title_block(dr, 1000, 30, scale=1.05)
    tagline_block(dr, 1000, bottom + 14, scale=1.05)
    im.save(HERE / "omega_thumbnail_square_1000.png")
    print("omega_thumbnail_square_1000.png", im.size)


def cover_steam():
    base = Image.open(HERE / "ink_base_portrait.webp").convert("RGB")
    # 600x800 -> 600x900：顶部接 100px 宣纸色（取原图顶行均色），
    # 接缝处 40px 渐变过渡，不拉伸原画。
    top_rows = base.crop((0, 0, 600, 6)).resize((1, 1))
    paper = top_rows.getpixel((0, 0))
    im = Image.new("RGB", (600, 900), paper)
    im.paste(base, (0, 100))
    blend = Image.new("RGB", (600, 40), paper)
    mask = Image.new("L", (600, 40))
    md = ImageDraw.Draw(mask)
    for y in range(40):
        md.line([(0, y), (600, y)], fill=int(255 * (1 - y / 40)))
    im.paste(blend, (0, 100), mask)
    dr = ImageDraw.Draw(im)
    bottom = title_block(dr, 600, 66)
    # 与竖版同结构：标语紧跟标题块放进顶部留白。
    tagline_block(dr, 600, bottom + 18)
    im.save(HERE / "omega_cover_steam_library_600x900.png")
    print("omega_cover_steam_library_600x900.png", im.size)


if __name__ == "__main__":
    os.chdir(HERE)
    cover_portrait()
    cover_landscape()
    cover_steam()
    cover_square()
    print("done")
