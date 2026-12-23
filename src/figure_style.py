"""Shared encodings for the paper's perturbation plots."""

COLORS = {"wordHop": "#2a78d6", "partialReverse": "#eb6834",
          "localShuffle": "#1baf7a", "fullShuffle": "#eda100"}
LABELS = {p: p[0].upper() + p[1:] for p in COLORS}
MARKERS = dict(zip(COLORS, ["o", "s", "^", "D"]))
STYLE = {"font.family": "serif", "pdf.fonttype": 42, "axes.spines.top": False,
         "axes.spines.right": False, "legend.frameon": False}
