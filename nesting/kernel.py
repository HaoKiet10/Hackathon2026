"""Numba-compiled geometry kernel for the hybrid solver.

Polygons are float64 arrays (Vmax, 2) with an explicit vertex count. Everything here works on the
*inflated* pieces (grown by half the gap), so "no overlap" between inflated pieces means
"distance >= gap" between the real ones.

The central primitive is the set of shifts along one axis that make two polygons intersect: for
segments P and Q, the shifts d such that P + d*e_axis touches Q form one closed interval, and the
union over all edge pairs is the set of colliding shifts (apart from full containment, which is
checked separately). From that one primitive come:
  * first_free_shift: slide a piece along an axis to the first position where it collides with
    nothing (greedy bottom-left placement),
  * penetration: how far a piece must move along x or y to stop overlapping another (the overlap
    measure the local search minimises).
"""
from __future__ import annotations

import numpy as np
from numba import njit

TOUCH = 1e-9  # shifts closer than this to an interval end count as touching, not overlapping
PEN_TOL = 0.015  # overlap depth the search treats as none: gap >= 2*(0.5+MARGIN) - PEN_TOL > 1


@njit(cache=True)
def rotate_into(base, n, c, s, out):
    for i in range(n):
        x = base[i, 0]
        y = base[i, 1]
        out[i, 0] = c * x - s * y
        out[i, 1] = s * x + c * y


@njit(cache=True)
def bbox_of(P, n):
    x0 = P[0, 0]
    y0 = P[0, 1]
    x1 = x0
    y1 = y0
    for i in range(1, n):
        x = P[i, 0]
        y = P[i, 1]
        if x < x0:
            x0 = x
        elif x > x1:
            x1 = x
        if y < y0:
            y0 = y
        elif y > y1:
            y1 = y
    return x0, y0, x1, y1


@njit(cache=True)
def point_in_poly(px, py, P, n):
    inside = False
    j = n - 1
    for i in range(n):
        xi = P[i, 0]
        yi = P[i, 1]
        xj = P[j, 0]
        yj = P[j, 1]
        if (yi > py) != (yj > py):
            xc = xj + (py - yj) * (xi - xj) / (yi - yj)
            if px < xc:
                inside = not inside
        j = i
    return inside


@njit(cache=True)
def _s_at(c, as_, ac, bs, bc):
    return as_ + (c - ac) * (bs - as_) / (bc - ac)


@njit(cache=True)
def pair_shift_intervals(A, na, B, nb, axis, out, cnt):
    """Append to out[cnt:] the shift intervals d (along `axis`) for which some edge of A + d*e
    meets some edge of B. Returns the new count."""
    s = axis
    c = 1 - axis
    # cross-axis range of B, to skip A edges that cannot meet it
    bclo = B[0, c]
    bchi = B[0, c]
    for k in range(1, nb):
        v = B[k, c]
        if v < bclo:
            bclo = v
        if v > bchi:
            bchi = v
    for i in range(na):
        i2 = i + 1 if i + 1 < na else 0
        p0s = A[i, s]
        p0c = A[i, c]
        p1s = A[i2, s]
        p1c = A[i2, c]
        pclo = p0c if p0c < p1c else p1c
        pchi = p1c if p0c < p1c else p0c
        if pchi < bclo or pclo > bchi:
            continue
        ph = p0c == p1c
        pslo = p0s if p0s < p1s else p1s
        pshi = p1s if p0s < p1s else p0s
        for j in range(nb):
            j2 = j + 1 if j + 1 < nb else 0
            q0c = B[j, c]
            q1c = B[j2, c]
            qclo = q0c if q0c < q1c else q1c
            qchi = q1c if q0c < q1c else q0c
            clo = pclo if pclo > qclo else qclo
            chi = pchi if pchi < qchi else qchi
            if clo > chi:
                continue
            q0s = B[j, s]
            q1s = B[j2, s]
            qh = q0c == q1c
            if ph and qh:
                qslo = q0s if q0s < q1s else q1s
                qshi = q1s if q0s < q1s else q0s
                lo = qslo - pshi
                hi = qshi - pslo
            elif ph:
                xq = _s_at(p0c, q0s, q0c, q1s, q1c)
                lo = xq - pshi
                hi = xq - pslo
            elif qh:
                xp = _s_at(q0c, p0s, p0c, p1s, p1c)
                qslo = q0s if q0s < q1s else q1s
                qshi = q1s if q0s < q1s else q0s
                lo = qslo - xp
                hi = qshi - xp
            else:
                d1 = _s_at(clo, q0s, q0c, q1s, q1c) - _s_at(clo, p0s, p0c, p1s, p1c)
                d2 = _s_at(chi, q0s, q0c, q1s, q1c) - _s_at(chi, p0s, p0c, p1s, p1c)
                lo = d1 if d1 < d2 else d2
                hi = d2 if d1 < d2 else d1
            if cnt >= out.shape[0]:
                return -1  # buffer full; caller enlarges and retries
            out[cnt, 0] = lo
            out[cnt, 1] = hi
            cnt += 1
    return cnt


@njit(cache=True)
def _dist2_to_boundary(px, py, P, n):
    best = np.inf
    j = n - 1
    for i in range(n):
        ax = P[j, 0]
        ay = P[j, 1]
        dx = P[i, 0] - ax
        dy = P[i, 1] - ay
        L2 = dx * dx + dy * dy
        t = 0.0
        if L2 > 0.0:
            t = ((px - ax) * dx + (py - ay) * dy) / L2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
        ex = ax + t * dx - px
        ey = ay + t * dy - py
        d2 = ex * ex + ey * ey
        if d2 < best:
            best = d2
        j = i
    return best


@njit(cache=True)
def _inside_vote(A, na, B, nb):
    """With no edges of A and B crossing, A is either inside B or not; a vertex of A tells
    which, unless it lies on B's boundary (touching). Try a few vertices, skipping those."""
    step = na // 5 + 1
    for i in range(0, na, step):
        px = A[i, 0]
        py = A[i, 1]
        if _dist2_to_boundary(px, py, B, nb) <= 1e-14:
            continue
        return point_in_poly(px, py, B, nb)
    # every probe touched B's boundary: fall back to edge midpoints
    for i in range(na):
        i2 = i + 1 if i + 1 < na else 0
        px = 0.5 * (A[i, 0] + A[i2, 0])
        py = 0.5 * (A[i, 1] + A[i2, 1])
        if _dist2_to_boundary(px, py, B, nb) <= 1e-14:
            continue
        return point_in_poly(px, py, B, nb)
    return True  # A coincides with B's boundary everywhere: identical polygons


@njit(cache=True)
def contained(A, na, B, nb):
    """Interiors overlap although no edges cross: one polygon lies inside the other."""
    return _inside_vote(A, na, B, nb) or _inside_vote(B, nb, A, na)


@njit(cache=True)
def penetration_axis(A, na, B, nb, axis, buf):
    """Smallest move of A along +-axis that ends the overlap with B (0 if they do not overlap)."""
    cnt = pair_shift_intervals(A, na, B, nb, axis, buf, 0)
    if cnt < 0:
        return 1e9
    # The colliding shifts are the interior of the UNION of the closed contact intervals: two
    # intervals that only meet at 0 (e.g. identical pieces at the same spot) still cover 0.
    lo = 0.0
    hi = 0.0
    found = False
    for k in range(cnt):
        if buf[k, 0] <= TOUCH and buf[k, 1] >= -TOUCH:
            found = True
            if buf[k, 0] < lo:
                lo = buf[k, 0]
            if buf[k, 1] > hi:
                hi = buf[k, 1]
    if not found:
        if contained(A, na, B, nb):
            ax0, ay0, ax1, ay1 = bbox_of(A, na)
            bx0, by0, bx1, by1 = bbox_of(B, nb)
            if axis == 0:
                return min(ax1 - bx0, bx1 - ax0)
            return min(ay1 - by0, by1 - ay0)
        return 0.0
    changed = True
    while changed:
        changed = False
        for k in range(cnt):
            a = buf[k, 0]
            b = buf[k, 1]
            # endpoints that should coincide can differ in the last bits (near-parallel edges
            # of near-identical pieces): merge across gaps up to TOUCH, which only ever widens
            # the colliding range
            if a <= hi + TOUCH and b >= lo - TOUCH:
                if a < lo:
                    lo = a
                    changed = True
                if b > hi:
                    hi = b
                    changed = True
    if lo >= -TOUCH or hi <= TOUCH:
        # 0 is an end of the colliding range: the pieces only touch (or one sits inside the
        # other, touching its boundary from within)
        if contained(A, na, B, nb):
            ax0, ay0, ax1, ay1 = bbox_of(A, na)
            bx0, by0, bx1, by1 = bbox_of(B, nb)
            if axis == 0:
                return min(ax1 - bx0, bx1 - ax0)
            return min(ay1 - by0, by1 - ay0)
        return 0.0
    # Leaving the edge-crossing range at either end may put one piece inside the other (no edges
    # cross, interiors still overlap). Then that side needs the full bbox separation instead.
    ax0, ay0, ax1, ay1 = bbox_of(A, na)
    bx0, by0, bx1, by1 = bbox_of(B, nb)
    if axis == 0:
        neg_full = ax1 - bx0
        pos_full = bx1 - ax0
    else:
        neg_full = ay1 - by0
        pos_full = by1 - ay0
    neg = -lo
    pos = hi
    S = buf[:na]  # the intervals are no longer needed
    for k in range(na):
        S[k, 0] = A[k, 0]
        S[k, 1] = A[k, 1]
    for k in range(na):
        S[k, axis] = A[k, axis] + lo - 1e-5
    if contained(S, na, B, nb):
        neg = neg_full
    for k in range(na):
        S[k, axis] = A[k, axis] + hi + 1e-5
    if contained(S, na, B, nb):
        pos = pos_full
    return min(neg, pos)


@njit(cache=True)
def penetration(A, na, abb, B, nb, bbb, buf):
    """Overlap measure between two placed polygons: the smaller of the x and y penetrations."""
    if abb[2] <= bbb[0] + TOUCH or bbb[2] <= abb[0] + TOUCH or abb[3] <= bbb[1] + TOUCH or bbb[3] <= abb[1] + TOUCH:
        return 0.0
    px = penetration_axis(A, na, B, nb, 0, buf)
    if px <= 0.0:
        return 0.0
    py = penetration_axis(A, na, B, nb, 1, buf)
    return px if px < py else py


@njit(cache=True)
def first_free_shift(A, na, abb, axis, lo_lim, hi_lim, verts, nv, bbs, count, buf):
    """A is the piece at shift 0. Return the smallest shift d in [lo_lim, hi_lim] along `axis`
    at which A + d*e collides with none of the first `count` placed polygons, or +inf."""
    c = 1 - axis
    m = 0
    for j in range(count):
        # skip obstacles that do not overlap A on the cross axis
        if bbs[j, 2 + c] <= abb[c] + TOUCH or bbs[j, c] >= abb[2 + c] - TOUCH:
            continue
        # skip obstacles entirely before lo_lim or after hi_lim along the axis
        if bbs[j, 2 + axis] - abb[axis] <= lo_lim or bbs[j, axis] - abb[2 + axis] >= hi_lim:
            continue
        m2 = pair_shift_intervals(A, na, verts[j], nv[j], axis, buf, m)
        if m2 < 0:
            return -1.0  # buffer too small
        m = m2
    order = np.argsort(buf[:m, 0])
    start = lo_lim
    A2 = np.empty_like(A)
    while True:
        d = _scan_free(buf, order, m, start)
        if d > hi_lim:
            return np.inf
        # The intervals miss positions where one piece lies wholly inside the other with no
        # edges crossing. If that happens, jump past that obstacle and scan again.
        jump = -np.inf
        for t in range(na):
            A2[t, 0] = A[t, 0]
            A2[t, 1] = A[t, 1]
            A2[t, axis] += d
        a_lo = abb[axis] + d
        a_hi = abb[2 + axis] + d
        for j in range(count):
            if bbs[j, 2 + c] <= abb[c] + TOUCH or bbs[j, c] >= abb[2 + c] - TOUCH:
                continue
            if bbs[j, 2 + axis] <= a_lo + TOUCH or bbs[j, axis] >= a_hi - TOUCH:
                continue
            if contained(A2, na, verts[j], nv[j]):
                e = bbs[j, 2 + axis] - abb[axis] + TOUCH
                if e > jump:
                    jump = e
        if jump == -np.inf:
            return d
        start = jump


@njit(cache=True)
def _scan_free(buf, order, m, lo_lim):
    if m == 0:
        return lo_lim
    # Merge the closed contact intervals; the colliding shifts are the interiors of the merged
    # ranges. Find the first shift >= lo_lim that is not strictly inside one.
    d = lo_lim
    cur_lo = buf[order[0], 0]
    cur_hi = buf[order[0], 1]
    for t in range(1, m + 1):
        if t < m:
            k = order[t]
            a = buf[k, 0]
            b = buf[k, 1]
            if a <= cur_hi + TOUCH:
                if b > cur_hi:
                    cur_hi = b
                continue
        # merged range [cur_lo, cur_hi] is complete
        if cur_lo < d - TOUCH and cur_hi > d + TOUCH:
            d = cur_hi + TOUCH
        elif cur_lo >= d - TOUCH:
            break  # this and all later ranges start at or after d: d is free
        if t < m:
            cur_lo = a
            cur_hi = b
    return d


@njit(cache=True)
def collides_any(A, na, abb, verts, nv, bbs, count, skip, buf):
    """True if A overlaps any placed polygon (other than index `skip`)."""
    for j in range(count):
        if j == skip:
            continue
        if penetration(A, na, abb, verts[j], nv[j], bbs[j], buf) > 1e-7:
            return True
    return False


@njit(cache=True)
def item_overlap(A, na, abb, i, verts, nv, bbs, count, weights, pens_out, buf):
    """Weighted overlap of polygon A (as item i) against all other items; fills pens_out[j]."""
    total = 0.0
    for j in range(count):
        if j == i:
            pens_out[j] = 0.0
            continue
        p = penetration(A, na, abb, verts[j], nv[j], bbs[j], buf)
        pens_out[j] = p
        if p > 0.0:
            total += weights[i, j] * p
    return total


# ---- overlap-minimisation search ------------------------------------------------------------
@njit(cache=True)
def weighted_at(P, n, pb, x, y, i, verts, nv, bbs, count, weights, cutoff, A, abb, buf):
    """Weighted overlap of polygon P translated by (x, y), as item i, against all other items.
    Stops early once the total exceeds cutoff."""
    for k in range(n):
        A[k, 0] = P[k, 0] + x
        A[k, 1] = P[k, 1] + y
    abb[0] = pb[0] + x
    abb[1] = pb[1] + y
    abb[2] = pb[2] + x
    abb[3] = pb[3] + y
    total = 0.0
    for j in range(count):
        if j == i:
            continue
        b = bbs[j]
        if b[0] >= abb[2] or b[2] <= abb[0] or b[1] >= abb[3] or b[3] <= abb[1]:
            continue
        p = penetration(A, n, abb, verts[j], nv[j], b, buf)
        if p > PEN_TOL:
            total += weights[i, j] * (p + 0.01)
            if total > cutoff:
                return total
    return total


@njit(cache=True)
def search_move(RP, RN, LIM, PB, cur_a, cur_x, cur_y, cur_v, i, verts, nv, bbs, count, weights,
                n_glob, n_loc, scale, n_cd, G, A, abb, buf):
    """Sample positions for item i (global uniform samples, then shrinking local samples around
    the best so far) and return the best (angle index, x, y, weighted overlap)."""
    na = RP.shape[0]
    best_a = cur_a
    best_x = cur_x
    best_y = cur_y
    best_v = cur_v
    for k in range(n_glob):
        if best_v <= 0.0:
            break
        a = np.random.randint(na)
        if LIM[a, 0] > LIM[a, 1] or LIM[a, 2] > LIM[a, 3]:
            continue
        x = np.random.uniform(LIM[a, 0], LIM[a, 1])
        y = np.random.uniform(LIM[a, 2], LIM[a, 3])
        v = weighted_at(RP[a], RN[a], PB[a], x, y, i, verts, nv, bbs, count, weights, best_v, A, abb, buf)
        if v < best_v:
            best_a = a
            best_x = x
            best_y = y
            best_v = v
    for k in range(n_loc):
        if best_v <= 0.0:
            break
        s = scale * 0.5 ** (10.0 * k / n_loc)
        a = best_a
        r = np.random.random()
        if r < 0.05:
            a = np.random.randint(na)  # any angle
        elif r < 0.25:
            a = (best_a // G) * G + np.random.randint(G)  # small turn: same base angle, other offset
        if a != best_a and (LIM[a, 0] > LIM[a, 1] or LIM[a, 2] > LIM[a, 3]):
            continue
        x = min(max(best_x + np.random.normal() * s, LIM[a, 0]), LIM[a, 1])
        y = min(max(best_y + np.random.normal() * s, LIM[a, 2]), LIM[a, 3])
        v = weighted_at(RP[a], RN[a], PB[a], x, y, i, verts, nv, bbs, count, weights, best_v, A, abb, buf)
        if v < best_v:
            best_a = a
            best_x = x
            best_y = y
            best_v = v
    # coordinate descent from the best sample: axis steps, growing on success, halving on failure
    if best_v > 0.0:
        a = best_a
        step = scale * 0.25
        dirx = np.array([1.0, -1.0, 0.0, 0.0, 0.7071, -0.7071, 0.7071, -0.7071])
        diry = np.array([0.0, 0.0, 1.0, -1.0, 0.7071, 0.7071, -0.7071, -0.7071])
        evals = 0
        while step > 0.005 and evals < n_cd and best_v > 0.0:
            improved = False
            for d in range(8):
                x = min(max(best_x + dirx[d] * step, LIM[a, 0]), LIM[a, 1])
                y = min(max(best_y + diry[d] * step, LIM[a, 2]), LIM[a, 3])
                v = weighted_at(RP[a], RN[a], PB[a], x, y, i, verts, nv, bbs, count, weights, best_v, A, abb, buf)
                evals += 1
                if v < best_v:
                    best_x = x
                    best_y = y
                    best_v = v
                    improved = True
                    break
            if improved:
                step *= 1.5
            else:
                step *= 0.5
    return best_a, best_x, best_y, best_v


@njit(cache=True)
def overlap_row(i, verts, nv, bbs, count, pens, buf):
    """Recompute penetration of item i against every other item into pens[i, :] and pens[:, i]."""
    A = verts[i]
    na = nv[i]
    for j in range(count):
        if j == i:
            pens[i, j] = 0.0
            continue
        p = penetration(A, na, bbs[i], verts[j], nv[j], bbs[j], buf)
        if p <= PEN_TOL:
            p = 0.0
        pens[i, j] = p
        pens[j, i] = p


@njit(cache=True)
def seed_rng(seed):
    np.random.seed(seed)
