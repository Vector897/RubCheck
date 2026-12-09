# -*- coding: utf-8 -*-
"""电脑端：在板上抽好的 1000 维特征上训练判别式分类头，与最近原型对比。"""
import sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix

D = r"D:/RubCheck/data/feats/feats"
NAMES = ["NOHAND", "PALM", "BACKHAND", "INTERLACE", "KNUCKLE", "THUMB", "TIPS", "OTHER"]


def load(rs):
    X = np.concatenate([np.load("%s/%s_X.npy" % (D, r)) for r in rs])
    y = np.concatenate([np.load("%s/%s_y.npy" % (D, r)) for r in rs])
    return X, y


def nn1(Xtr, ytr, Xte):
    out = np.empty(len(Xte), dtype=np.int64)
    for i, v in enumerate(Xte):
        out[i] = ytr[np.argmin(((Xtr - v) ** 2).sum(1))]
    return out


def score(y, p):
    acc = (y == p).mean()
    m = y != 0
    return acc, (y[m] == p[m]).mean()


def run(tr_rounds, te_rounds, title):
    Xtr, ytr = load(tr_rounds)
    Xte, yte = load(te_rounds)
    print("\n##### %s   训练 %d  测试 %d" % (title, len(ytr), len(yte)))
    models = [
        ("1-NN 最近原型", None),
        ("LDA 收缩", make_pipeline(StandardScaler(),
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))),
        ("逻辑回归 C=0.01", make_pipeline(StandardScaler(),
            LogisticRegression(C=0.01, max_iter=4000))),
        ("逻辑回归 C=0.1", make_pipeline(StandardScaler(),
            LogisticRegression(C=0.1, max_iter=4000))),
        ("逻辑回归 C=1", make_pipeline(StandardScaler(),
            LogisticRegression(C=1.0, max_iter=4000))),
        ("LinearSVC C=0.01", make_pipeline(StandardScaler(), LinearSVC(C=0.01))),
        ("MLP 128", make_pipeline(StandardScaler(),
            MLPClassifier((128,), max_iter=1500, random_state=0))),
    ]
    best = (0, None, None)
    for name, m in models:
        p = nn1(Xtr, ytr, Xte) if m is None else m.fit(Xtr, ytr).predict(Xte)
        a, h = score(yte, p)
        print("  %-18s 总体 %5.1f%%   七个手部类 %5.1f%%" % (name, 100 * a, 100 * h))
        if a > best[0]:
            best = (a, name, p)
    print("  最好：%s" % best[1])
    cm = confusion_matrix(yte, best[2], labels=list(range(8)))
    print("\n  真实\预测 " + " ".join("%5s" % n[:5] for n in NAMES) + "   召回")
    for i in range(8):
        print("  %-9s " % NAMES[i][:9] + " ".join("%5d" % cm[i][j] for j in range(8))
              + "   %5.1f%%" % (100.0 * cm[i][i] / max(cm[i].sum(), 1)))


run(["train"], ["train2"], "同场景：train -> train2")
run(["train", "train2"], ["test"], "跨场景：train+train2 -> test")
