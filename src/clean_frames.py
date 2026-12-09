# -*- coding: utf-8 -*-
"""用存在性分类器洗标签：把 1-7 类里没有手的帧剔除。

采集程序在倒计时结束后立刻开录，而人把手移进画面要一两秒，
所以每一类开头都混着空画面，却被打上了该步骤的标签。
这里不拍脑袋砍前 N 帧，而是逐帧判断有没有手，数据驱动且可复现。

用法（板上）：python3 clean_frames.py "train_c,test_c,test_n"
输出：每个 samples/<轮次>/keep.txt，每行一个保留下来的相对路径
"""
import os, sys, time
from maix import image, nn

ROUNDS = (sys.argv[1] if len(sys.argv) > 1 else "train_c,test_c,test_n").split(",")
BASE   = "/root/rubcheck/samples"
NCLS   = 8

clf = nn.SelfLearnClassifier(model="/root/models/mobilenet_v2_no_top.mud")
labels = clf.load("/root/rubcheck/presence.bin")
fmt = clf.input_format()
HAS = [i for i, s in enumerate(labels) if s == "HAND"]

for r in ROUNDS:
    kept, dropped = [], {}
    t0 = time.time()
    for c in range(NCLS):
        d = "%s/%s/cls%d" % (BASE, r, c)
        if not os.path.isdir(d):
            continue
        n_drop = 0
        for f in sorted(x for x in os.listdir(d) if x.endswith(".jpg")):
            rel = "cls%d/%s" % (c, f)
            if c == 0:
                kept.append(rel)          # 第 0 类本来就该没有手
                continue
            res = clf.classify(image.load(os.path.join(d, f), fmt))
            if min(res, key=lambda x: x[1])[0] in HAS:
                kept.append(rel)
            else:
                n_drop += 1
        if n_drop:
            dropped[c] = n_drop
    with open("%s/%s/keep.txt" % (BASE, r), "w") as fh:
        fh.write("\n".join(kept))
    tot = sum(len(os.listdir("%s/%s/cls%d" % (BASE, r, c)))
              for c in range(NCLS) if os.path.isdir("%s/%s/cls%d" % (BASE, r, c)))
    print("%s  保留 %d / %d  剔除 %s  用时 %.0fs"
          % (r, len(kept), tot, dropped or "无", time.time() - t0), flush=True)
