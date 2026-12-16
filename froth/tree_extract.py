"""Persistence-style merge-tree construction and pruning for a 2D scalar
field (e.g. a model's probability map). Self-contained duplicate of the
standalone img_extract.py used by the 2D GNN analysis pipeline elsewhere in
this project -- kept as a separate copy here so the froth package has no
external dependency on that script. If img_extract.py gets a fix upstream,
re-sync by copying its content back into this file (function names/
signatures are kept identical on purpose to make that a straight copy).

Public API: process_image(), select(), pixels_of(), labels_from_catalogue(),
plus sigma_map() below (duplicated from test_model_2d.py, not img_extract.py
-- used to auto-compute extract_bubble_tree()'s peak-seeding threshold).
Everything else is private plumbing process_image()/select() depend on.
"""

_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def sigma_map(img, fwhm_px=2.3):
    """Robust noise-level estimate for a single 2D image (no ground truth
    needed): smooth with a small Gaussian kernel, take the residual, and
    return a MAD-based std of that residual. Same formula test_model_2d.py
    uses -- NOTE the fwhm_px default and whether to apply a multiplier are
    both still being decided there as of this writing; re-sync this copy if
    that settles on something different."""
    import numpy as np
    from astropy.convolution import convolve, Gaussian2DKernel
    from astropy.stats import mad_std
    from scipy.ndimage import binary_dilation

    m = np.where(np.isfinite(img), img, np.nan)          # -inf -> NaN
    k = Gaussian2DKernel(fwhm_px / 2.355)
    smooth = convolve(m, k, nan_treatment='interpolate', preserve_nan=True)
    resid = m - smooth
    bad = binary_dilation(~np.isfinite(m), iterations=int(np.ceil(fwhm_px)))
    resid[bad] = np.nan                                   # drop the mask edge
    return mad_std(resid, ignore_nan=True)


def _value_at(labels, H, W, y, x):
    if 0 <= y < H and 0 <= x < W:
        return int(labels[y, x])
    return 0


def _register_pixel(adj, labels, H, W, label, y, x):
    # A pixel just became `label`. Update its own boundary/contact state and,
    # symmetrically, the state of whichever already-labeled neighbour it now
    # touches (that neighbour's border was previously counted as touching
    # "background", not a real group, so its contact table gains an entry).
    # A same-label neighbour, on the other hand, may have been a boundary
    # pixel of `label` only because this direction used to be unset
    # background; re-check it now that it's internal.
    boundary = adj['boundary'].setdefault(label, set())
    contact = adj['contact'].setdefault(label, {})
    pid = y * W + x
    is_boundary = False
    touched = set()
    for dy, dx in _DIRS:
        ny, nx = y + dy, x + dx
        v = _value_at(labels, H, W, ny, nx)
        if v != label:
            is_boundary = True
            if v > 0:
                contact[v] = contact.get(v, 0) + 1
                cq = adj['contact'].setdefault(v, {})
                cq[label] = cq.get(label, 0) + 1
                adj['boundary'].setdefault(v, set()).add(ny * W + nx)
        elif 0 <= ny < H and 0 <= nx < W:
            touched.add(ny * W + nx)
    if is_boundary:
        boundary.add(pid)
    for qid in touched:
        qy, qx = divmod(qid, W)
        fresh = False
        for dy, dx in _DIRS:
            if _value_at(labels, H, W, qy + dy, qx + dx) != label:
                fresh = True
                break
        if not fresh:
            boundary.discard(qid)


def _absorb_phantom_adjacency(adj, labels, H, W, label, pixel_ids):
    # `pixel_ids` (a former phantom's pixels) were just relabelled to `label`
    # in the array. Give those pixels the same treatment as _register_pixel,
    # then re-check any pre-existing `label` pixel bordering the absorbed
    # region, since a direction that used to differ (phantom != label) may
    # now be internal.
    boundary = adj['boundary'].setdefault(label, set())
    contact = adj['contact'].setdefault(label, {})
    absorbed = set(int(p) for p in pixel_ids)
    touched = set()
    for pid in absorbed:
        y, x = divmod(pid, W)
        is_boundary = False
        for dy, dx in _DIRS:
            ny, nx = y + dy, x + dx
            v = _value_at(labels, H, W, ny, nx)
            if v != label:
                is_boundary = True
                if v > 0:
                    contact[v] = contact.get(v, 0) + 1
                    cq = adj['contact'].setdefault(v, {})
                    cq[label] = cq.get(label, 0) + 1
                    adj['boundary'].setdefault(v, set()).add(ny * W + nx)
            elif 0 <= ny < H and 0 <= nx < W:
                touched.add(ny * W + nx)
        if is_boundary:
            boundary.add(pid)
        else:
            boundary.discard(pid)
    for qid in touched:
        if qid in absorbed:
            continue
        qy, qx = divmod(qid, W)
        fresh = False
        for dy, dx in _DIRS:
            if _value_at(labels, H, W, qy + dy, qx + dx) != label:
                fresh = True
                break
        if not fresh:
            boundary.discard(qid)


def _apply_merge_adjacency(adj, labels, H, W, g, partner, new):
    # g and partner's pixels were just relabelled to `new` in the array.
    # Only pixels on the g-partner interface can change status (merging never
    # turns an interior pixel into a boundary one), and that interface is
    # bounded by the SMALLER side's boundary alone -- every pixel across it
    # has a neighbour on the smaller side. So fold the smaller boundary/contact
    # set into the larger one *in place* (small-to-large / weighted-union),
    # instead of rebuilding from the union of both. This keeps the amortized
    # cost per pixel logarithmic over the whole run instead of tracking
    # whichever side happens to be bigger at merge time.
    b_g = adj['boundary'].get(g, set())
    b_p = adj['boundary'].get(partner, set())
    if len(b_g) <= len(b_p):
        small, large, small_boundary = g, partner, b_g
    else:
        small, large, small_boundary = partner, g, b_p

    base_boundary = adj['boundary'].pop(large, set())
    base_contact = adj['contact'].pop(large, {})
    adj['boundary'].pop(small, None)
    adj['contact'].pop(small, None)
    base_contact.pop(small, None)

    touched = set()
    for pid in small_boundary:
        y, x = divmod(pid, W)
        is_boundary = False
        for dy, dx in _DIRS:
            ny, nx = y + dy, x + dx
            v = _value_at(labels, H, W, ny, nx)
            if v != new:
                is_boundary = True
                if v > 0:
                    base_contact[v] = base_contact.get(v, 0) + 1
            elif 0 <= ny < H and 0 <= nx < W:
                touched.add(ny * W + nx)
        if is_boundary:
            base_boundary.add(pid)
        else:
            base_boundary.discard(pid)
    for qid in touched:
        if qid in small_boundary:
            continue
        qy, qx = divmod(qid, W)
        fresh = False
        for dy, dx in _DIRS:
            if _value_at(labels, H, W, qy + dy, qx + dx) != new:
                fresh = True
                break
        if not fresh:
            base_boundary.discard(qid)

    adj['boundary'][new] = base_boundary
    adj['contact'][new] = base_contact
    adj['uf'].setdefault(new, new)
    adj['uf'][g] = new
    adj['uf'][partner] = new


def _resolve_contact(adj, gid):
    # Equivalent to the old contact_profile(...)'s return value, but built
    # from the incrementally maintained state above instead of rescanning
    # gid's whole bounding box. Contact-table keys can go stale when a
    # neighbouring group merges into a new id elsewhere, so they're resolved
    # through the union-find at read time and the table is compacted in place.
    boundary = adj['boundary'].get(gid, set())
    raw = adj['contact'].get(gid, {})
    resolved = {}
    for k, v in raw.items():
        rk = find(adj['uf'], k)
        if rk == gid:
            continue
        resolved[rk] = resolved.get(rk, 0) + v
    adj['contact'][gid] = resolved
    # Plain Python here on purpose: these histograms hold a handful of
    # distinct neighbour labels, and numpy's per-call overhead dominates at
    # that size -- this is called once per merge candidate.
    total = sum(resolved.values())
    if resolved:
        partner = max(resolved, key=lambda k: (resolved[k], -k))
    else:
        partner = None
    return len(boundary), total, partner


def merge_neighbours(working_image, H, W, group_dict, group_counter, groups, merge_frac, adj):
    import numpy as np
    live = {int(g): int(g) for g in groups}
    order = sorted(groups, key=lambda g: (len(group_dict[g]['pixel_ids']), -int(g)))
    roots = {find(live, int(g)) for g in groups}

    for g in order:
        g = find(live, int(g))
        if len(roots) <= 1:
            break
        perim, total, partner = _resolve_contact(adj, g)
        if perim == 0 or total / perim <= merge_frac:
            continue
        group_counter, new = new_label(group_counter, 'group')
        merged = group_dict[g]['pixel_ids'] + group_dict[partner]['pixel_ids']
        working_image.flat[np.asarray(merged, dtype=np.int64)] = new
        group_dict[new] = {'pixel_ids': merged,
                           'from': [g, partner],
                           'bbox': bbox_union(group_dict[g]['bbox'],
                                              group_dict[partner]['bbox'])}
        _apply_merge_adjacency(adj, working_image, H, W, g, partner, new)
        live.setdefault(new, new)
        live[g] = new
        live[partner] = new
        roots.discard(g)
        roots.discard(partner)
        roots.add(new)

    return working_image, group_dict, group_counter, sorted(roots)


def find(pl, x):
    while pl[x] != x:
        pl[x] = pl[pl[x]]
        x = pl[x]
    return x

def new_label(group_counter, key):
    # Update and return a group id
    if key == 'group':
        group_counter[key] += 1
    elif key == 'phantom':
        group_counter[key] -= 1
    return group_counter, group_counter[key]

def phantom_union(working_image, phantom_dict, ids, keep):
    import numpy as np
    # Union of intersecting phantom groups
    for g in ids[1:]:
        pixels = np.asarray(phantom_dict[g]['pixel_ids'], dtype=np.int64)
        working_image.flat[pixels] = keep
        phantom_dict[keep]['pixel_ids'].extend(pixels.tolist())
        del phantom_dict[g]
    return working_image, phantom_dict

def banish_phantom(working_image, H, W, group_dict, phantom_dict, adj, group_id, phantom_id):
    import numpy as np
    # Absorb a phantom group
    pixels = np.asarray(phantom_dict[phantom_id]['pixel_ids'], dtype=np.int64)
    working_image.flat[pixels] = group_id
    group_dict[group_id]['pixel_ids'].extend(pixels.tolist())

    ys, xs = np.unravel_index(pixels, (H, W))
    b = group_dict[group_id]['bbox']
    b[0] = min(b[0], ys.min()); b[1] = max(b[1], ys.max())
    b[2] = min(b[2], xs.min()); b[3] = max(b[3], xs.max())

    _absorb_phantom_adjacency(adj, working_image, H, W, group_id, phantom_dict[phantom_id]['pixel_ids'])

    del phantom_dict[phantom_id]
    return working_image, group_dict, phantom_dict

def dissolve_phantom(labels, group_counter, group_dict, phantom_dict, phantom_id):
    import numpy as np
    group_counter, label = new_label(group_counter, 'group')
    px = np.asarray(phantom_dict[phantom_id]['pixel_ids'], dtype=np.int64)
    labels.flat[px] = label
    group_dict[label] = {'pixel_ids': phantom_dict[phantom_id]['pixel_ids'], 'from': []}
    del phantom_dict[phantom_id]
    return labels, group_counter, group_dict, phantom_dict

def bbox_add(b, y, x):
    if y < b[0]: b[0] = y
    if y > b[1]: b[1] = y
    if x < b[2]: b[2] = x
    if x > b[3]: b[3] = x

def bbox_union(a, b):
    return [min(a[0],b[0]), max(a[1],b[1]), min(a[2],b[2]), max(a[3],b[3])]

def add_pixel(labels, H, W, group_counter, group_dict, phantom_dict, adj, pos, merge_frac, peak_seeds=None):
    y, x = pos
    valid_peak = True if peak_seeds is None else bool(peak_seeds[pos])
    pixel_id = y * W + x

    counts_dict = {}
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = y + dy, x + dx
        if 0 <= ny < H and 0 <= nx < W:
            v = int(labels[ny, nx])
            if v != 0:
                counts_dict[v] = counts_dict.get(v, 0) + 1

    groups = [g for g in counts_dict if g > 0]
    phantoms = [g for g in counts_dict if g < 0]

    # Pixels with no or (all phantom neighbour(s) and is a valid peak)
    if not counts_dict or (not groups and valid_peak):
        if valid_peak:
            # create a new group
            group_counter, label = new_label(group_counter, 'group')
            adj['uf'][label] = label
            labels[pos] = label
            group_dict[label] = {'pixel_ids': [pixel_id], 'from': [],
                                 'bbox': [y, y, x, x]}
            _register_pixel(adj, labels, H, W, label, y, x)
            # absorbs its neighbouring phantoms
            for g in phantoms:
                labels, group_dict, phantom_dict = banish_phantom(labels, H, W, group_dict, phantom_dict, adj, label, g)
        else:
            # create a new phantom
            group_counter, label = new_label(group_counter, 'phantom')
            labels[pos] = label
            phantom_dict[label] = {'pixel_ids': [pixel_id]}

    # Pixels all phantom neighbour(s) and not valid peak
    elif not groups:
        label = phantoms[0]
        labels[pos] = label
        phantom_dict[label]['pixel_ids'].append(pixel_id)
        if len(phantoms) > 1:
            labels, phantom_dict = phantom_union(labels, phantom_dict, phantoms, keep=label)

    # Pixels with non-phantom neighbour(s)
    else:
        if len(groups) == 1:
            # one group, absorbs its neighbouring phantoms
            label = groups[0]
            labels[pos] = label
            group_dict[label]['pixel_ids'].append(pixel_id)
            bbox_add(group_dict[label]['bbox'], y, x)
            _register_pixel(adj, labels, H, W, label, y, x)
            for g in phantoms:
                labels, group_dict, phantom_dict = banish_phantom(labels, H, W, group_dict, phantom_dict, adj, label, g)
        else:
            # > 1 groups, absorbs its neighbouring phantoms, merge groups
            max_count = max(counts_dict[g] for g in groups)
            label = min(g for g in groups if counts_dict[g] == max_count)
            labels[pos] = label
            group_dict[label]['pixel_ids'].append(pixel_id)
            bbox_add(group_dict[label]['bbox'], y, x)
            _register_pixel(adj, labels, H, W, label, y, x)
            for g in phantoms:
                labels, group_dict, phantom_dict = banish_phantom(labels, H, W, group_dict, phantom_dict, adj, label, g)

            labels, group_dict, group_counter, res = merge_neighbours(labels, H, W, group_dict, group_counter,
                                                                      groups, merge_frac, adj)
    return labels, group_counter, group_dict, phantom_dict


def to_chain(image, H, W, group_dict, scan_floor, size_limit):
    import numpy as np
    areas = {node: len(data['pixel_ids']) for node, data in group_dict.items()}
    lineage_full = {node: [descendent for descendent in data['from']
                           if areas.get(descendent, 0) > size_limit]
                    for node, data in group_dict.items() if areas[node] > size_limit}
    lineage = lineage_full.copy()
    for par, des in lineage_full.items():
        if len(des) == 1:
            lineage[par] = lineage.pop(des[0])
    parents = {c: p for p, cs in lineage.items() for c in cs}
    image_max = np.max(image)

    out = []
    for i in lineage.keys():
        has_parent = i in parents
        descendents = lineage[i]
        vals = image.flat[np.asarray(group_dict[i]['pixel_ids'], dtype=np.int64)]

        trunk = False
        if len(descendents) > 1:
            if len(vals) > 0.05 * image.size:
                trunk = True
            descendent_vals = np.hstack([image.flat[np.asarray(group_dict[j]['pixel_ids'], dtype=np.int64)] for j in descendents])
            birth = descendent_vals.min()
        else:
            birth = vals.max()

        if has_parent:
            death = vals.min()
        else:
            death = scan_floor
        pers = (birth - death) / (np.max(image) - scan_floor)
        if not trunk:
            out.append(dict(group_id=i, descendents=descendents, birth=birth, death=death,
                            pers=pers, area=areas[i],
                            pixels=group_dict[i]['pixel_ids']))
    return out

def process_image(image, peal_height_threshold=0, threshold = 0,
                  merge_frac = 0.25, size_limit = 4):
    import numpy as np
    from scipy.stats import rankdata
    from skimage.morphology import h_maxima
    from skimage.morphology import reconstruction

    H, W   = image.shape
    mask_use = image > threshold
    ys, xs = np.where(mask_use)
    vals = image[ys, xs]
    order = np.argsort(-vals)
    scan_floor = vals[order[-1]]
    ys, xs = ys[order].tolist(), xs[order].tolist()
    coords_sorted = list(zip(ys, xs))

    image_temp  = reconstruction(image - peal_height_threshold, image, method='dilation')
    if peal_height_threshold > 0:
        seeds = h_maxima(image_temp, peal_height_threshold)
    else:
        seeds = None

    image_order = np.full(image.shape, -np.inf)
    image_order[mask_use] = rankdata(vals)

    working_image = np.zeros(image.shape, dtype=np.int32)
    group_dict = {}
    phantom_dict = {}
    group_counter = {'group': 0, 'phantom': 0}
    adj = {'boundary': {}, 'contact': {}, 'uf': {}}

    for coord_i in coords_sorted:
        working_image, group_counter, group_dict, phantom_dict = add_pixel(working_image, H, W, group_counter, group_dict,
                                                                           phantom_dict, adj, coord_i, merge_frac, peak_seeds=seeds)
    scan_floor_rank = image_order[mask_use].min()   # = 1, or slightly more with ties
    chain = to_chain(image_order, H, W, group_dict, scan_floor_rank, size_limit)
    return chain


def _combine(scores, mode, q=2.0, lam=0.0):
    import numpy as np
    """Combine the scores of the selected descendants into one value."""
    s = np.asarray(scores, dtype=float)
    if mode == 'sum':
        return s.sum()
    if mode == 'max':
        return s.max()
    if mode == 'mean':
        return s.mean()
    if mode == 'min':
        return s.min()
    if mode == 'power':        # q = 1 gives sum, large q approaches max
        return (s ** q).sum() ** (1.0 / q)
    if mode == 'penalty':      # each extra group costs lam
        return s.sum() - lam * (len(s) - 1)
    raise ValueError(f"unknown mode: {mode}")


def select(group_dict, mode='sum', size_limit=None,
           area_weight=True, q=2.0, lam=0.0):
    """
    Select non-overlapping groups from a tree.

    Going from the leaves upward, each node is compared with the groups
    already selected below it. The node is kept if its score is at least
    the combined score of those groups; otherwise they are kept instead.

    mode        : 'sum', 'max', 'mean', 'min', 'power' or 'penalty'
    size_limit  : nodes with area <= size_limit are never selected
    area_weight : if True, score = persistence * area; else persistence
    q           : exponent for mode='power'
    lam         : penalty per extra group for mode='penalty'
    """
    children = {i['group_id']: list(i['descendents']) for i in group_dict}
    areas = {i['group_id']: i['area'] for i in group_dict}
    score = {i['group_id']: i['pers'] * (i['area'] if area_weight else 1)
             for i in group_dict}

    has_parent = {c for cs in children.values() for c in cs}
    roots = [i['group_id'] for i in group_dict if i['group_id'] not in has_parent]

    res = {}   # res[n] = list of groups selected at or below n
    stack = [(r, False) for r in roots]
    while stack:
        n, done = stack.pop()
        if not done:
            stack.append((n, True))
            stack.extend((c, False) for c in children[n])
            continue

        kids = [x for c in children[n] for x in res[c]]
        ok = size_limit is None or areas[n] > size_limit

        if ok and (not kids or
                   score[n] >= _combine([score[k] for k in kids], mode, q, lam)):
            res[n] = [n]
        else:
            res[n] = kids

    out = []
    for r in roots:
        out += res[r]
    return out

def pixels_of(n, cat):
    out = [i['pixels'] for i in cat if i['group_id'] == n][0]
    return out


def labels_from_catalogue(cat, shape, label_by='order'):
    """Labeled mask (0 = background) of `shape`, one integer label per group
    in `cat`. Assumes `cat`'s groups are pairwise non-overlapping (true of
    select()'s own output, and of anything filtered down to a subset of
    it) -- a pixel belonging to two groups would silently take whichever
    one is assigned last.

    label_by: 'order' (default) numbers groups 1..len(cat) in `cat`'s own
    order; 'group_id' uses each group's own group_id as the label instead
    (not necessarily contiguous or positive, since phantom-derived ids can
    be negative)."""
    import numpy as np
    mask = np.zeros(shape, dtype=np.int64).ravel()
    for i, obj in enumerate(cat):
        label = (i + 1) if label_by == 'order' else obj['group_id']
        mask[np.asarray(obj['pixels'])] = label
    return mask.reshape(shape)
