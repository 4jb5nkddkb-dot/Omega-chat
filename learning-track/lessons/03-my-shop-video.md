# 第 3 课：给自己的商品做一段促销视频

## 目标

拿一张商品图，走完“修图 → 文案 → 短视频”全程，得到一段能直接发抖音、小红书、朋友圈的竖屏视频。

## 你会得到什么

- 两张修好的图：方形（发朋友圈、店铺）和竖屏 9:16（发短视频）。
- 6 条促销文案（3 种风格，各一长一短）。
- 一段 8 秒竖屏短视频：720×1280，画面上有文案和价格。

## 准备

先用我们准备好的样品图走一遍：`~/workspace/merchant-studio/sample/sample_product.jpg`（手工桂花皂）。学会了，再换你自己的商品图。

商品信息（这一课用的）：商品名“手工桂花皂”，卖点“桂花香，手工做”，价格 29 元，店名“桂花小铺”。

## 步骤

**1. 进到小商户工具的目录：**

```
cd ~/workspace/merchant-studio
```

为什么：修图、文案、短视频三个程序都在这个目录里。后面几步都要在这里跑——如果在哪一步报“找不到模块”，先检查你是不是还在这个目录。

**2. 修图：**

```
python3 -c "from photo import process_photo; print(process_photo('sample/sample_product.jpg', '/home/hatch/workspace/learning-track/my-shop/photos', '手工桂花皂'))"
```

为什么：原图不动，程序出一张方形、一张竖屏，两张都提亮、加了对比度和锐化。等几秒，屏幕上会打出两张新图的位置。

**3. 看看两张修好的图：**

```
ls ~/workspace/learning-track/my-shop/photos
```

为什么：确认修图真的出了两张：`修图_手工桂花皂_方形.jpg` 和 `修图_手工桂花皂_竖屏.jpg`。点开看看，修好的比原图干净一点。

**4. 生成文案：**

```
python3 -c "from copywriting import generate_copies; print('\n'.join(f'{s} | {t}' for s, t in generate_copies('手工桂花皂', '桂花香，手工做', '29', '桂花小铺')))"
```

为什么：三个风格（新品上市、限时优惠、店长推荐）各出长短两条，一共 6 条，全是本地模板拼出来的，不联网。注意：文案只用你给的事实，不编功效、不加没要的标签。

**5. 挑一条文案，生成短视频：**

```
python3 short_video.py /home/hatch/workspace/learning-track/my-shop/photos/修图_手工桂花皂_竖屏.jpg "手工桂花皂，桂花香，手工做，现在只要¥29！活动就这几天，来桂花小铺，错过等下次。" --price "¥29" --shop "桂花小铺" --stem 手工桂花皂 --out /home/hatch/workspace/learning-track/my-shop/videos
```

为什么：竖屏图 + 你挑的文案 + 右下角价格角标，编成 8 秒竖屏视频。等约 15 秒，屏幕刷完“帧 192/192”就好了。

**6. 打开播放。**

去 `~/workspace/learning-track/my-shop/videos/` 里双击那个 `.mp4`。

为什么：检查文案和 ¥29 是不是真的在画面上——在，检查才算通过。

## 检查

- [] `my-shop/photos/` 里有方形和竖屏两张修图。
- [] 文案打出了 6 条，三个风格都在。
- [] `my-shop/videos/` 里有一段 `.mp4`，双击能播，画面上有文案和 ¥29。

想再确认规格，可以跑：

```
ffprobe -v error -show_entries format=duration -show_entries stream=width,height,codec_name -of default=noprint_wrappers=1 ~/workspace/learning-track/my-shop/videos/短视频_*.mp4
```

你会看到：宽 720、高 1280、时长 8.0 秒——这就是短视频平台要的竖屏 9:16。

## 常见坑（我们真实踩过的）

- **文案别编没给的事实。** 没给功效就别写功效，没给价格就别写价格——程序也是这个规矩：没填价格就不画价格角标，不出“只要。”这种断句。
- **竖屏 9:16 是给短视频平台的。** 横屏发抖音、小红书会被裁，两边留大黑边，不好看。
- **缺 Pillow 或 ffmpeg 会明说缺什么。** 装上再跑，不会静默失败。
- **原图永远不动。** 修坏了没关系，重跑第 2 步就行，原图还在 `sample/` 里。

## 你的观察（写一句）

比如：修好的图和原图比，哪里不一样？6 条文案里你最想发哪一条，为什么？这段 8 秒视频，你觉得能发吗，缺什么？

## 下一步

换你自己的商品图，把上面 5 步再走一遍——那就是你的第一个作品。想继续往深走，下一批课会讲“训练自己的第一个小模型”：从数据、训练到测分数，全程用我们真跑过的那套。
