import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
from freeze import read
import pandas as pd, numpy as np, sys
from pathlib import Path

font_manager.fontManager.addfont(
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
)
ink = "#172f46"
teal = "#047c79"
gray = "#587184"
purple = "#534d9f"
red = "#bf4e2e"
gold = "#bf7b13"
blue = "#386eb4"
colors = [teal, red, blue, gold, purple]
plt.rcParams.update(
    {
        "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.unicode_minus": False,
        "grid.color": "#dce6e8",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
    }
)
objects = ["005", "013", "009", "017", "006"]
names = dict(zip(objects, ["汤罐", "苹果", "果冻粉盒", "橙子", "芥末瓶"]))
