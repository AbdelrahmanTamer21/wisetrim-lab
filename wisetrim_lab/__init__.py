"""WiseTrim Lab: gated code layers for small decision models, with the evidence for and against them."""
import os

# A laptop GPU shares its memory with everything else, and Metal's default lets one job take all of it. Cap it before
# torch first touches the GPU. Both are needed (the high one alone crashes), and a low one too close to what a job
# uses makes Metal collect on every allocation: a 7-minute job took 17 at 0.3 / 0.25. Your own values win.
_hi = os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.4")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", str(round(float(_hi) * 0.75, 3)))
