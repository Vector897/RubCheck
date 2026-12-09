# -*- coding: utf-8 -*-
"""带真值的实机测试：板子按固定时间表报步骤，系统全程记录判定，最后对齐算准确率。

和离线评估的区别：离线是在存好的图上算，这里是摄像头实时采集、实时推理，
而且真值来自时间表（板子喊第几步，人就做第几步），不是事后回忆。

用法（板上）：
    systemctl stop launcher
    python3 live_eval.py [每步秒数]
    systemctl start launcher
"""
import os, sys, time, json
import numpy as np
from maix import audio, camera, display, image, nn

HOLD   = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0   # 每步评测时长
READY  = 4.0          # 每步切换前的准备时间，这段不计入
CLS_DT = 0.2          # 5Hz，与训练采样率一致
VOTE_N = 9
HEAD   = "/root/rubcheck/head_lda.npz"
VOICE  = "/root/rubcheck/voice"
OUT    = "/root/rubcheck/live_eval.json"
ORDER  = [0, 1, 2, 3, 4, 5, 6, 7]       # 真值时间表，0=无手 7=乱动

d = np.load(HEAD)
W, b = d["W"].astype(np.float32), d["b"].astype(np.float32)
NAMES = [str(x) for x in d["names"]]

net = nn.NN("/root/models/mobilenet_v2_no_top.mud")
disp = display.Display()
DW, DH = disp.width(), disp.height()
cam = camera.Camera(640, 480)
time.sleep(1.0)
for _ in range(4):
    cam.read()

_pcm, _queue, _player = {}, bytearray(), None
if os.path.isdir(VOICE):
    for f in os.listdir(VOICE):
        if f.endswith(".wav"):
            raw = open(os.path.join(VOICE, f), "rb").read()
            i = raw.find(b"data")
            _pcm[f[:-4]] = raw[i + 8:] if i > 0 else raw[44:]
    try:
        os.system("amixer -c 0 sset 'RX LEFT DIG GAIN' 75 >/dev/null 2>&1")
        os.system("amixer -c 0 sset 'RX RIGHT DIG GAIN' 75 >/dev/null 2>&1")
        _player = audio.Player("", 48000, audio.Format.FMT_S16_LE, 1, False)
        _player.volume(85)
    except Exception as e:
        print("音频不可用：%s" % e, flush=True)


def feature(img):
    o = net.forward_image(img, [], [], image.Fit.FIT_COVER)
    return np.array(o[o.keys()[0]].to_float_list(), dtype=np.float32)


def say(k, append=False):
    global _queue
    if _player is not None and k in _pcm:
        _queue = (_queue + _pcm[k]) if append else bytearray(_pcm[k])


def pump():
    global _queue
    if _player is None or not _queue:
        return
    try:
        free = _player.get_remaining_frames()
        if free > 0:
            n = min(len(_queue), _player.frame_size(free))
            if n > 0:
                _player.play(bytes(_queue[:n]))
                del _queue[:n]
    except Exception:
        _queue = bytearray()


def draw(img, l1, l2, big, col):
    v = img.resize(DW, DH)
    v.draw_rect(0, 0, DW, 92, image.COLOR_BLACK, -1)
    v.draw_string(10, 2, l1, col, 2.4)
    v.draw_string(10, 52, l2, image.COLOR_WHITE, 1.3)
    if big:
        v.draw_string(DW - 210, 2, big, col, 4.0)
    disp.show(v)
    pump()


pairs = []          # (真值, 单帧判定, 投票判定)
for truth in ORDER:
    say("cls%d" % truth)
    if truth not in (0, 7):
        say("small", append=True)
    t_end = time.time() + READY
    while time.time() < t_end:
        draw(cam.read(), "READY %d %s" % (truth, NAMES[truth]),
             "get into position", str(int(t_end - time.time()) + 1), image.COLOR_YELLOW)

    say("start")
    votes = []
    t_end, t_cls, n = time.time() + HOLD, 0.0, 0
    while time.time() < t_end:
        img = cam.read()
        now = time.time()
        if now - t_cls >= CLS_DT:
            t_cls = now
            raw = int((feature(img) @ W + b).argmax())
            votes.append(raw)
            if len(votes) > VOTE_N:
                votes.pop(0)
            vals, cnt = np.unique(np.array(votes), return_counts=True)
            pairs.append((truth, raw, int(vals[cnt.argmax()])))
            n += 1
        draw(img, "%d %s  REC" % (truth, NAMES[truth]),
             "%d samples" % n, None, image.COLOR_RED)
    print("truth=%d %s  采样 %d" % (truth, NAMES[truth], n), flush=True)

say("all")
t_end = time.time() + 3
while time.time() < t_end:
    draw(cam.read(), "DONE", "%d samples" % len(pairs), None, image.COLOR_GREEN)
del cam

N = 8
cm1 = [[0] * N for _ in range(N)]
cmv = [[0] * N for _ in range(N)]
for t, p1, pv in pairs:
    cm1[t][p1] += 1
    cmv[t][pv] += 1
acc1 = sum(cm1[i][i] for i in range(N)) / float(len(pairs))
accv = sum(cmv[i][i] for i in range(N)) / float(len(pairs))
print("\n===== 实机带真值评测  共 %d 个样本 =====" % len(pairs))
print("单帧 %.1f%%    9帧投票 %.1f%%" % (100 * acc1, 100 * accv))
print("\n真实\预测(投票) " + " ".join("%5s" % n[:5] for n in NAMES) + "   召回")
for i in range(N):
    r = sum(cmv[i])
    print("%-14s " % NAMES[i][:13] + " ".join("%5d" % cmv[i][j] for j in range(N))
          + "   %5.1f%%" % (100.0 * cmv[i][i] / max(r, 1)))
json.dump({"样本数": len(pairs), "单帧准确率": acc1, "投票准确率": accv,
           "混淆矩阵_投票": cmv, "类名": NAMES},
          open(OUT, "w"), ensure_ascii=False, indent=1)
print("\n已存", OUT)
