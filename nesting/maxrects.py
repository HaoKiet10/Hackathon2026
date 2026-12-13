"""MaxRects rectangle bin packing (Jukka Jylanki, "A Thousand Ways to Pack the Bin", 2010),
single bin, optional 90-degree rotation, Best-Short-Side-Fit / Bottom-Left heuristics."""
from __future__ import annotations


class MaxRects:
    def __init__(self, width: float, height: float):
        self.W = width
        self.H = height
        self.free: list[tuple[float, float, float, float]] = [(0.0, 0.0, width, height)]

    def find(self, w: float, h: float, allow_rotate: bool, rule: str = "bssf"):
        """Best free position for a w x h rect. Returns (x, y, rotated) or None."""
        best = None
        best_key = None
        for fx, fy, fw, fh in self.free:
            for rw, rh, rot in ((w, h, False), (h, w, True)) if allow_rotate else ((w, h, False),):
                if rw <= fw and rh <= fh:
                    if rule == "bl":
                        key = (fy + rh, fx)
                    else:  # best short side fit
                        lw, lh = fw - rw, fh - rh
                        key = (min(lw, lh), max(lw, lh))
                    if best_key is None or key < best_key:
                        best_key = key
                        best = (fx, fy, rot)
        return best

    def place(self, x: float, y: float, w: float, h: float) -> None:
        new_free = []
        for f in self.free:
            fx, fy, fw, fh = f
            if x >= fx + fw or x + w <= fx or y >= fy + fh or y + h <= fy:
                new_free.append(f)
                continue
            # split the free rect around the used one
            if x > fx:
                new_free.append((fx, fy, x - fx, fh))
            if x + w < fx + fw:
                new_free.append((x + w, fy, fx + fw - (x + w), fh))
            if y > fy:
                new_free.append((fx, fy, fw, y - fy))
            if y + h < fy + fh:
                new_free.append((fx, y + h, fw, fy + fh - (y + h)))
        self.free = _prune(new_free)


def _prune(rects):
    """Drop free rects contained in another one."""
    rects.sort(key=lambda r: r[2] * r[3], reverse=True)
    kept = []
    for r in rects:
        rx, ry, rw, rh = r
        contained = False
        for k in kept:
            kx, ky, kw, kh = k
            if rx >= kx and ry >= ky and rx + rw <= kx + kw and ry + rh <= ky + kh:
                contained = True
                break
        if not contained:
            kept.append(r)
    return kept
