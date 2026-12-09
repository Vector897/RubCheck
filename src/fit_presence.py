# -*- coding: utf-8 -*-
"""训练「有没有手」二分类原型，存成 presence.bin 供 rubwatch.py 用。

用法（板上）：python3 fit_presence.py "train,train2" test [每类原型数]

只区分有手/无手，不区分步骤。这件事在图像上定义明确，所以可以做到很高。
"""
import os, sys, time
from maix import image, nn

TR   = (sys.argv[1] if len(sys.argv) > 1 else "train,train2").split(",")
TE   = sys.argv[2] if len(sys.argv) > 2 else "test"
CAP  = int(sys.argv[3]) if len(sys.argv) > 3 else 40
BASE = "/root/rubcheck/samples"
OUT  = "/root/rubcheck/presence.bin"
NCLS = 8


def listing(rounds):
    """-> [(path, 0=无手 / 1=有手)]"""
    no, yes = [], []
    for r in rounds:
        for c in range(NCLS):
            d = "%s/%s/cls%d" % (BASE, r, c)
            if not os.path.isdir(d):
                continue
            for f in sorted(x for x in os.listdir(d) if x.endswith(".jpg")):
                (no if c == 0 else yes).append(os.path.join(d, f))
    return no, yes


def thin(lst, cap):
    if len(lst) <= cap:
        return lst
    step = len(lst) / float(cap)
    return [lst[int(i * step)] for i in range(cap)]


tr_no, tr_yes = listing(TR)
te_no, te_yes = listing([TE])
print("训练 无手%d 有手%d   测试 无手%d 有手%d"
      % (len(tr_no), len(tr_yes), len(te_no), len(te_yes)), flush=True)

clf = nn.SelfLearnClassifier(model="/root/models/mobilenet_v2_no_top.mud")
fmt = clf.input_format()
labels = []
t0 = time.time()
for p in thin(tr_no, CAP):
    clf.add_class(image.load(p, fmt)); labels.append("NOHAND")
for p in thin(tr_yes, CAP):
    clf.add_class(image.load(p, fmt)); labels.append("HAND")
print("原型 %d 个，用时 %.1fs" % (clf.class_num(), time.time() - t0), flush=True)

has = [i for i, s in enumerate(labels) if s == "HAND"]
tp = fp = tn = fn = 0
t0 = time.time()
for p, truth in [(x, 0) for x in te_no] + [(x, 1) for x in te_yes]:
    r = clf.classify(image.load(p, fmt))
    pred = 1 if min(r, key=lambda x: x[1])[0] in has else 0
    if truth == 1 and pred == 1: tp += 1
    elif truth == 1 and pred == 0: fn += 1
    elif truth == 0 and pred == 1: fp += 1
    else: tn += 1
n = tp + fp + tn + fn
print("\n===== 有没有手 =====")
print("准确率 %d/%d = %.1f%%   平均 %.1f ms/帧"
      % (tp + tn, n, 100.0 * (tp + tn) / n, (time.time() - t0) * 1000.0 / n))
print("有手：召回 %.1f%%  精确率 %.1f%%" % (100.0 * tp / max(tp + fn, 1),
                                          100.0 * tp / max(tp + fp, 1)))
print("无手：召回 %.1f%%  精确率 %.1f%%" % (100.0 * tn / max(tn + fp, 1),
                                          100.0 * tn / max(tn + fn, 1)))
print("混淆  真有手->判无手 %d   真无手->判有手 %d" % (fn, fp))
print("保存", OUT, clf.save(OUT, labels))
