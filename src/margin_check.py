# -*- coding: utf-8 -*-
"""验证「置信度边缘」能否区分判对和判错 —— 这是云端升级触发条件的前提。

边缘 = 最高分 - 次高分。如果判错的样本边缘明显更低，就可以用它决定何时升级到云端；
如果两者分布重叠，这个触发条件没有意义，不应该建在上面。
"""
import numpy as np

D = r"D:/RubCheck/data/feats/feats"
h = np.load(r"D:/RubCheck/data/head_lda.npz")
W, b = h["W"].astype(np.float32), h["b"].astype(np.float32)

for r in ("test_c", "test_n"):
    X = np.load("%s/%s_X.npy" % (D, r)).astype(np.float32)
    y = np.load("%s/%s_y.npy" % (D, r))
    s = X @ W + b
    srt = np.sort(s, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    pred = s.argmax(1)
    ok = pred == y
    print("\n===== %s  共 %d 张  准确率 %.1f%% =====" % (r, len(y), 100 * ok.mean()))
    print("判对的边缘  中位 %.2f  四分位 %.2f / %.2f"
          % (np.median(margin[ok]), np.percentile(margin[ok], 25), np.percentile(margin[ok], 75)))
    print("判错的边缘  中位 %.2f  四分位 %.2f / %.2f"
          % (np.median(margin[~ok]), np.percentile(margin[~ok], 25), np.percentile(margin[~ok], 75)))
    print(" 阈值   触发比例   被触发样本里判错的占比   未触发部分的准确率")
    for th in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        hit = margin < th
        if hit.sum() == 0:
            continue
        print("  %4.1f    %5.1f%%          %5.1f%%                  %5.1f%%"
              % (th, 100 * hit.mean(), 100 * (~ok[hit]).mean(),
                 100 * ok[~hit].mean() if (~hit).sum() else float("nan")))
