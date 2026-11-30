"""Small drawing helpers shared by the notebooks.

Colours are fixed per class NAME, so a class has the same colour in the 8-class and in the 5-class (trash-only)
datasets. Pass `names` (the dataset's class list) when the class ids are not the 8-class ids.
"""
import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from . import CLASSES

# one fixed colour per class (matplotlib tab10), as RGB 0..1 for matplotlib and BGR 0..255 for OpenCV
CLASS_RGB = [plt.cm.tab10(i)[:3] for i in range(len(CLASSES))]
CLASS_BGR = [tuple(int(255 * c) for c in rgb[::-1]) for rgb in CLASS_RGB]


def rgb_of(name):
    return CLASS_RGB[CLASSES.index(name)]


def bgr_of(name):
    return CLASS_BGR[CLASSES.index(name)]


def draw_boxes(img, cls, boxes, labels=True, thickness=2, scores=None, colors=None, names=None):
    """Draw boxes (x1,y1,x2,y2 pixels) on a copy of a BGR or grey image; returns BGR.
    cls are class ids into `names` (default: the 8 RFT classes)."""
    names = names or CLASSES
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for i, (c, b) in enumerate(zip(cls, boxes)):
        x1, y1, x2, y2 = (int(round(v)) for v in b)
        col = colors[i] if colors is not None else bgr_of(names[int(c)])
        cv2.rectangle(out, (x1, y1), (x2, y2), col, thickness)
        if labels:
            text = names[int(c)] + (f" {scores[i]:.2f}" if scores is not None else "")
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            y0 = max(th + 4, y1)
            cv2.rectangle(out, (x1, y0 - th - 4), (x1 + tw + 4, y0), col, -1)
            cv2.putText(out, text, (x1 + 2, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def show(ax, img, title=None, cmap=None, **kw):
    """imshow for BGR / grey / float images without axes."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ax.imshow(img, cmap=cmap, **kw)
    if title:
        ax.set_title(title, fontsize=10)
    ax.axis("off")


def class_legend(fig, names=None, ncol=None, **kw):
    names = names or CLASSES
    handles = [mpatches.Patch(color=rgb_of(n), label=n) for n in names]
    return fig.legend(handles=handles, loc="lower center", ncol=ncol or len(names), fontsize=10, **kw)


def grid(n, ncols, size=3.2):
    """Figure with n image axes in rows of ncols; unused axes are hidden."""
    nrows = int(np.ceil(n / ncols))
    fig, ax = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows), squeeze=False)
    for a in ax.ravel()[n:]:
        a.axis("off")
    return fig, ax.ravel()[:n]
