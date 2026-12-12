# Project Color Palette

GOLDEN_BROWN = "#99621E"
RAW_SIENNA = "#D38B5D"
LEMON_YELLOW = "#F3FFB6"
RUSSIAN_GREEN = "#739E82"
HUNTER_GREEN = "#2C5530"

BACKGROUND = "#F8FAF0"
WHITE = "#FFFFFF"

COLOR_PALETTE = [
    HUNTER_GREEN,
    RUSSIAN_GREEN,
    RAW_SIENNA,
    GOLDEN_BROWN,
    LEMON_YELLOW
]

# Matplotlib configuration

import matplotlib.pyplot as plt


def set_plot_theme():
    plt.rcParams.update({
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": BACKGROUND,
        "axes.edgecolor": HUNTER_GREEN,
        "axes.labelcolor": HUNTER_GREEN,
        "axes.titlecolor": HUNTER_GREEN,
        "xtick.color": HUNTER_GREEN,
        "ytick.color": HUNTER_GREEN,
        "text.color": HUNTER_GREEN,
        "font.size": 12,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300
    })