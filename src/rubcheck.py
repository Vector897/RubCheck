# -*- coding: utf-8 -*-
"""RubCheck 主程序：手消毒六步法实时核查。

两层结构：
  保底层  有没有手、在不在动、搓了多久、中间断没断   —— 定义明确，实测可靠
  判定层  当前是六步法的哪一步、每一步累计够没够    —— 实测准确率见 README，如实标注

分类头是一个 1000->8 的线性层（npz 里的 W 和 b），特征由板上 NPU 跑冻结的
MobileNetV2 给出。所以推理 = 一次 NPU 前向 + 一次 numpy 矩阵乘，不需要模型转换。

用法（板上）：
    systemctl stop launcher
    python3 rubcheck.py [总时长要求秒] [每步要求秒]
    systemctl start launcher
"""
import os, sys, time, json
import numpy as np
from maix import audio, camera, display, image, nn

NEED_TOTAL = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
NEED_STEP  = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
# 第三个参数给出录屏帧率（如 10），则把屏幕合成画面存成图序列，供事后合成演示视频
REC_FPS    = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
REC_DIR    = "/root/rubcheck/rec"
HEAD   = "/root/rubcheck/head_lda.npz"
MODEL  = "/root/models/mobilenet_v2_no_top.mud"
VOTE_N = 9        # 多帧投票窗口，单帧不可信
CLS_DT = 0.2      # 分类间隔 5Hz。必须和训练数据的采样率一致 ——
                  # 摄像头能跑 60fps，但 9 帧只覆盖 0.15 秒，相邻帧几乎相同，
                  # 投票起不到去相关作用。5Hz 下 9 帧覆盖 1.8 秒，与离线评估口径一致。
MOTION_ON  = 3.2  # 进入「在搓」的运动阈值（灰度平均绝对差）
MOTION_OFF = 2.2  # 退出阈值。两者不同是迟滞，否则在阈值附近会每帧翻转
MIN_BREAK_S = 0.8 # 停顿超过这么久才算一次中断，避免抖动被记成几十次
GAP_END_S = 5.0   # 手离开或静止超过这么久，判定本次结束。换步骤要挪手，别设太短
VOICE  = "/root/rubcheck/voice"
LOG    = "/root/rubcheck/sessions.jsonl"

if REC_FPS > 0:
    os.makedirs(REC_DIR, exist_ok=True)
    for f in os.listdir(REC_DIR):
        os.remove(os.path.join(REC_DIR, f))

d = np.load(HEAD)
W, b = d["W"].astype(np.float32), d["b"].astype(np.float32)
NAMES = [str(x) for x in d["names"]]
SHORT = ["--", "掌心", "手背", "指缝", "指背", "拇指", "指尖", "其他"]

net = nn.NN(MODEL)
disp = display.Display()
DW, DH = disp.width(), disp.height()
cam = camera.Camera(640, 480)
time.sleep(1.0)
for _ in range(4):
    cam.read()

# ---- 语音 ----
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


def say(k):
    global _queue
    if _player is not None and k in _pcm:
        _queue = bytearray(_pcm[k])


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


def feature(img):
    o = net.forward_image(img, [], [], image.Fit.FIT_COVER)
    return np.array(o[o.keys()[0]].to_float_list(), dtype=np.float32)


def gray_small(img):
    a = image.image2cv(img, ensure_bgr=False, copy=False)
    return a[::8, ::8].astype(np.int16).sum(axis=2) // 3


def reset():
    return 0.0, 0, 0.0, [0.0] * 8, None, False


rub_total, breaks, longest, step_t, run_start, announced = reset()
state_rub = False
gap_start, prev_small, t_last = None, None, time.time()
votes = []

print("RubCheck 启动：总时长 %.0fs，每步 %.0fs" % (NEED_TOTAL, NEED_STEP), flush=True)
t_log, n_frames, n_cls = time.time(), 0, 0
t_cls, cur = 0.0, 0
t_rec, n_rec = 0.0, 0
while True:
    img = cam.read()
    now = time.time()
    dt, t_last = now - t_last, now

    if now - t_cls >= CLS_DT:
        t_cls = now
        n_cls += 1
        votes.append(int((feature(img) @ W + b).argmax()))
        if len(votes) > VOTE_N:
            votes.pop(0)
        vals, cnt = np.unique(np.array(votes), return_counts=True)
        cur = int(vals[cnt.argmax()])

    g = gray_small(img)
    motion = 0.0 if prev_small is None else float(np.abs(g - prev_small).mean())
    prev_small = g

    # 迟滞：已经在搓就用低阈值维持，没在搓要高阈值才启动
    th = MOTION_OFF if state_rub else MOTION_ON
    active = (cur != 0) and (motion >= th)
    if active:
        if not state_rub:
            if gap_start is not None and now - gap_start >= MIN_BREAK_S:
                breaks += 1
            state_rub, run_start, gap_start = True, now, None
        rub_total += dt
        longest = max(longest, now - run_start)
        if 1 <= cur <= 6:
            step_t[cur] += dt
    else:
        if state_rub:
            state_rub, gap_start = False, now
        elif gap_start and now - gap_start > GAP_END_S and rub_total > 1.0:
            done = [i for i in range(1, 7) if step_t[i] >= NEED_STEP]
            rec = {"时间": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "累计揉搓秒": round(rub_total, 1),
                   "最长连续秒": round(longest, 1),
                   "中断次数": breaks,
                   "各步秒数": {SHORT[i]: round(step_t[i], 1) for i in range(1, 7)},
                   "完成步数": len(done),
                   "时长达标": rub_total >= NEED_TOTAL,
                   "六步齐全": len(done) == 6}
            with open(LOG, "a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(rec, flush=True)
            rub_total, breaks, longest, step_t, run_start, announced = reset()
            state_rub, gap_start, votes, cur = False, None, [], 0

    ok_all = rub_total >= NEED_TOTAL and all(step_t[i] >= NEED_STEP for i in range(1, 7))
    if ok_all and not announced:
        announced = True
        say("done")

    # ---- 画面：顶部读数，底部六步进度格 ----
    v = img.resize(DW, DH)
    col = image.COLOR_GREEN if ok_all else (
        image.COLOR_YELLOW if state_rub else image.COLOR_RED)
    v.draw_rect(0, 0, DW, 92, image.COLOR_BLACK, -1)
    v.draw_string(10, 2, "%4.1fs/%.0fs" % (rub_total, NEED_TOTAL), col, 2.4)
    v.draw_string(10, 52, "now:%s  motion:%4.1f  breaks:%d"
                  % (NAMES[cur][:9], motion, breaks), image.COLOR_WHITE, 1.3)
    if ok_all:
        v.draw_string(DW - 150, 2, "PASS", image.COLOR_GREEN, 3.0)

    bw, bh, by = DW // 6, 46, DH - 52
    for i in range(1, 7):
        x = (i - 1) * bw
        f = min(step_t[i] / NEED_STEP, 1.0)
        c = image.COLOR_GREEN if f >= 1.0 else image.COLOR_GRAY
        v.draw_rect(x + 2, by, bw - 4, bh, image.COLOR_BLACK, -1)
        v.draw_rect(x + 2, by + bh - int(bh * f), bw - 4, int(bh * f), c, -1)
        v.draw_rect(x + 2, by, bw - 4, bh, image.COLOR_WHITE, 1)
        v.draw_string(x + 10, by + 12, str(i),
                      image.COLOR_BLACK if f >= 1.0 else image.COLOR_WHITE, 1.6)
    disp.show(v)
    pump()

    if REC_FPS > 0 and now - t_rec >= 1.0 / REC_FPS:
        t_rec = now
        v.save("%s/f%05d.jpg" % (REC_DIR, n_rec))
        n_rec += 1

    n_frames += 1
    if now - t_log >= 2.0:
        print("画面%.0ffps 分类%.1fHz  当前=%-9s 运动=%4.1f  累计=%4.1fs  各步=%s"
              % (n_frames / (now - t_log), n_cls / (now - t_log), NAMES[cur], motion,
                 rub_total, [round(step_t[i], 1) for i in range(1, 7)]), flush=True)
        t_log, n_frames, n_cls = now, 0, 0
