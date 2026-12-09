# -*- coding: utf-8 -*-
"""在板上把录屏帧序列编码成 mp4，再下载。

直接下载帧序列太慢：90 秒 10fps 约 100MB，而编码后只有十兆左右。
板上 OpenCV 的 mp4v 编码器可用（avc1 不可用）。

用法（板上）：python3 encode_rec.py [帧率] [输出路径]
"""
import cv2, glob, os, sys

FPS = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
OUT = sys.argv[2] if len(sys.argv) > 2 else "/root/rubcheck/demo.mp4"
SRC = "/root/rubcheck/rec"

fs = sorted(glob.glob(SRC + "/f*.jpg"))
if not fs:
    sys.exit("没有帧，确认 rubcheck.py 运行时带了帧率参数")
im = cv2.imread(fs[0])
h, w = im.shape[:2]
vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
if not vw.isOpened():
    sys.exit("编码器打不开")
for f in fs:
    vw.write(cv2.imread(f))
vw.release()
print("%d 帧 %dx%d @%.0ffps -> %s  %.1f MB  时长 %.1f 秒"
      % (len(fs), w, h, FPS, OUT, os.path.getsize(OUT) / 1048576.0, len(fs) / FPS))
