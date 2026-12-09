# -*- coding: utf-8 -*-
"""训练集增强：镜像 + 小角度旋转 + 亮度抖动。

为什么镜像合法：六步法里第二、四、五、六步都是不对称动作（一只手对另一只手做），
而 WHO 规范本身要求「交换进行」，左右互换做一遍。所以镜像样本对应真实存在的另一半动作，
不是伪造。

为什么旋转要小且先放大：机位固定，大角度旋转在部署时不会发生；
而直接旋转会在四角留下空白，测试集没有这种空白，模型会学到这个假线索。
所以先放大 1.16 倍再转再裁回，画面始终铺满。

**只增强训练集。测试集一张都不碰** —— 否则准确率虚高且不可信。

用法（板上）：python3 augment.py train_c
输出：samples/<轮次>_aug/cls<N>/
"""
import os, sys, time
import numpy as np
import cv2

SRC_ROUND = sys.argv[1] if len(sys.argv) > 1 else "train_c"
BASE = "/root/rubcheck/samples"
SRC  = "%s/%s" % (BASE, SRC_ROUND)
DST  = "%s/%s_aug" % (BASE, SRC_ROUND)
NCLS = 8
ANGLE = 10.0
ZOOM  = 1.16          # cos10 + sin10 ≈ 1.159，保证旋转后仍铺满
BRIGHT = (0.8, 1.2)

if "test" in SRC_ROUND:
    sys.exit("拒绝增强测试集：%s" % SRC_ROUND)


def rot(img, deg):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, ZOOM)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def bright(img, k):
    return np.clip(img.astype(np.float32) * k, 0, 255).astype(np.uint8)


keep = None
kp = "%s/keep.txt" % SRC
if os.path.exists(kp):
    keep = set(open(kp).read().split())
    print("按 keep.txt 过滤，保留 %d 帧" % len(keep), flush=True)

t0, total = time.time(), 0
for c in range(NCLS):
    sd = "%s/cls%d" % (SRC, c)
    dd = "%s/cls%d" % (DST, c)
    if not os.path.isdir(sd):
        continue
    os.makedirs(dd, exist_ok=True)
    for f in os.listdir(dd):
        os.remove(os.path.join(dd, f))

    n = 0
    for f in sorted(x for x in os.listdir(sd) if x.endswith(".jpg")):
        if keep is not None and "cls%d/%s" % (c, f) not in keep:
            continue
        im = cv2.imread(os.path.join(sd, f))
        if im is None:
            continue
        mir = cv2.flip(im, 1)
        stem = f[:-4]
        variants = [
            ("o",  im),
            ("m",  mir),
            ("rp", rot(im,  ANGLE)),
            ("rn", rot(im, -ANGLE)),
            ("mp", rot(mir,  ANGLE)),
            ("mn", rot(mir, -ANGLE)),
            ("bd", bright(im,  BRIGHT[0])),
            ("bu", bright(mir, BRIGHT[1])),
        ]
        for tag, v in variants:
            cv2.imwrite("%s/%s_%s.jpg" % (dd, stem, tag), v)
            n += 1
    total += n
    print("cls%d  %d 张" % (c, n), flush=True)

print("共 %d 张（原 %s），用时 %.0fs" % (total, SRC_ROUND, time.time() - t0), flush=True)
