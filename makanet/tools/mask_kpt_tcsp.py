"""Plan crop-local stem and peduncle paths from a normalized mask and keypoints."""

import heapq

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

TOPOLOGY = [(2, 0), (2, 1), (2, 3), (3, 4)]


def hard_mask_to_soft_mask(mask, sigma=2.0):
    """Convert a hard mask to a clipped Gaussian-blurred mask."""
    soft = gaussian_filter(mask.astype(np.float32), sigma=sigma, mode="constant", cval=0.0)
    return np.clip(soft, 0.0, 1.0)


def get_sdf(mask):
    """Compute a signed distance field."""
    din = distance_transform_edt(mask)
    dout = distance_transform_edt(1 - mask)
    return din - dout


def build_cost_from_mask(mask, alpha=0.2, beta=5.0, gamma=1.0):
    """Compute TCSP traversal costs for a binary mask."""
    return _cost_from_sdf(get_sdf(mask), alpha, beta, gamma)


def _cost_from_sdf(sdf, alpha, beta, gamma):
    cost = np.zeros_like(sdf, dtype=np.float32)
    inside = sdf > 0
    cost[inside] = np.exp(-alpha * sdf[inside])
    cost[~inside] = beta + gamma * (-sdf[~inside])
    return cost


def dijkstra(cost, start, end):
    """Find a minimum-cost four-neighbor path between clipped (x, y) pixels."""
    H, W = cost.shape
    start = (max(0, min(start[0], W - 1)), max(0, min(start[1], H - 1)))
    end = (max(0, min(end[0], W - 1)), max(0, min(end[1], H - 1)))
    if start == end:
        return [start]

    pq = [(0, start)]
    dist = np.full((H, W), np.inf)
    parent = {}
    dist[start[1], start[0]] = 0

    while pq:
        d, (x, y) = heapq.heappop(pq)
        if (x, y) == end:
            break
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H:
                nd = d + cost[ny, nx]
                if nd < dist[ny, nx]:
                    dist[ny, nx] = nd
                    parent[(nx, ny)] = (x, y)
                    heapq.heappush(pq, (nd, (nx, ny)))

    path = []
    cur = end
    if end not in parent:
        return [start, end]
    while cur != start:
        path.append(cur)
        cur = parent[cur]
    path.append(start)
    return path[::-1]


def process_one_detection(
    det, H, W, im_crop=None, blur_sigma=2.0, soft_threshold=0.5, alpha=0.2, beta=5.0, gamma=1.0
):
    """Build a soft mask, SDF cost map, and TCSP paths for one detection.

    Coordinates in ``det`` are normalized to the full image. The returned path
    coordinates are local crop pixels, matching the original TCSP convention.
    ``im_crop`` is accepted for API compatibility and is not used by planning.
    """
    x1 = int(det["box"]["x1"] * W)
    y1 = int(det["box"]["y1"] * H)
    x2 = int(det["box"]["x2"] * W)
    y2 = int(det["box"]["y2"] * H)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        raise ValueError("detection box must have positive integer dimensions")

    poly_x = np.asarray(det["segments"]["x"]) * W - x1
    poly_y = np.asarray(det["segments"]["y"]) * H - y1
    polygon = np.stack([poly_x, poly_y], axis=1).astype(np.int32)
    hard_mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.fillPoly(hard_mask, [polygon], 1)

    sdf_original = get_sdf(hard_mask)
    soft_mask = hard_mask_to_soft_mask(hard_mask, sigma=blur_sigma)
    mask_for_sdf = (soft_mask >= soft_threshold).astype(np.uint8)
    sdf = get_sdf(mask_for_sdf)
    cost = _cost_from_sdf(sdf, alpha, beta, gamma)

    kpx = np.asarray(det["keypoints"]["x"]) * W - x1
    kpy = np.asarray(det["keypoints"]["y"]) * H - y1
    kps = np.stack([kpx, kpy], axis=1)
    pixels = kps.astype(int)
    skeleton_paths = [dijkstra(cost, tuple(pixels[i]), tuple(pixels[j])) for i, j in TOPOLOGY]
    return {
        "bbox": (x1, y1, x2, y2),
        "crop_im": im_crop,
        "crop_h": bh,
        "crop_w": bw,
        "hard_mask": hard_mask,
        "soft_mask": soft_mask,
        "mask_for_sdf": mask_for_sdf,
        "sdf_original": sdf_original,
        "sdf": sdf,
        "cost": cost,
        "kps": kps,
        "skeleton_paths": skeleton_paths,
    }


if __name__ == "__main__":
    if __package__:
        from .tcsp_export import main
    else:
        from tcsp_export import main

    main(process_one_detection, TOPOLOGY)
