# ascii_art_parallel.py
# Requires:
#   pip install numpy pillow scipy

import json
import numpy as np
from PIL import Image
from collections import defaultdict, deque
import argparse
from multiprocessing import Pool, cpu_count
from scipy.ndimage import convolve, gaussian_filter

# ---------
# Utilities
# ---------
def perceptual_brightness(val):
    return val ** (1/2.2)

def get_luminance_pixel(r, g, b):
    return r*0.2126 + g*0.7152 + b*0.0722

def angle_to_edge(angles):
    deg = (np.degrees(angles) % 180)
    out = np.full(deg.shape, "\\", dtype="<U1")
    out[(0 <= deg) & (deg < 22.5)] = "|"
    out[(157.5 <= deg) & (deg < 180)] = "|"
    out[(22.5 <= deg) & (deg < 67.5)] = "/"
    out[(67.5 <= deg) & (deg < 112.5)] = "-"
    return out

# ---------------
# Texture loading
# ---------------
def load_textures(path="textures.json"):
    with open(path, "r") as f:
        data = json.load(f)

    density_textures = [np.array(tex, dtype=np.uint8).reshape(8, 8)
                        for tex in data["density"]]
    densities = np.array([arr.mean() for arr in density_textures])

    edge_textures = {k: np.array(v, dtype=np.uint8).reshape(8, 8)
                     for k, v in data["edges"].items()}

    groups = defaultdict(deque)
    for tex, d in zip(density_textures, densities):
        groups[round(float(d), 4)].append(tex)

    return groups, densities, edge_textures

# -------------------
# Convolution helpers
# -------------------

SOBEL_X = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
SOBEL_Y = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=np.float32)

BAYER_4 = np.array([
    [0,  8,  2, 10],
    [12, 4, 14,  6],
    [3, 11,  1,  9],
    [15, 7, 13,  5]
], dtype=np.float32) / 16.0

def make_bayer_matrix(h, w, matrix=BAYER_4):
    mh, mw = matrix.shape
    reps_y = (h + mh - 1) // mh
    reps_x = (w + mw - 1) // mw
    tiled = np.tile(matrix, (reps_y, reps_x))
    return tiled[:h, :w]

def difference_of_gaussians(img_rgb, s1=1.0, s2=2.0):
    """Compute channel-wise difference-of-Gaussians, returning sum across channels."""
    img_norm = img_rgb.astype(np.float32) / 255.0
    dogs = [np.abs(gaussian_filter(img_norm[..., c], s1) -
                   gaussian_filter(img_norm[..., c], s2)) for c in range(3)]
    return np.sum(dogs, axis=0)

# ----------------------------------
# Parallel-friendly block operations
# ----------------------------------
def compute_block_stats(block, density_perc_vals, bayer_val, yield_val):
    """Compute the dither index for one block."""
    # Ensure block is 8x8x3
    if block.ndim != 3 or block.shape[0] == 0 or block.shape[1] == 0:
        block = np.zeros((8,8,3), dtype=np.float32)
    # block may be uint8, convert to float for mean
    avg_color = block.mean(axis=(0,1)).astype(np.float32)
    lum = get_luminance_pixel(*avg_color) / 255.0
    # comp uses yield_val (which will be 1.0 for mono mode)
    comp = np.clip(lum / max(yield_val, 1e-6) + bayer_val, 0.0, 1.0)
    idx = int(np.argmin(np.abs(comp - density_perc_vals)))
    return idx, avg_color.astype(np.uint8), comp

def parallel_ordered_dither(blocks, density_perc_vals, percent_yield, bayer):
    h, w = blocks.shape[:2]
    args_list = []
    for y in range(h):
        for x in range(w):
            args_list.append((blocks[y,x], density_perc_vals, bayer[y,x], percent_yield[y,x]))
    with Pool(processes=cpu_count()) as pool:
        results = pool.starmap(compute_block_stats, args_list)

    idxs = np.zeros((h, w), dtype=int)
    avg_colors = np.zeros((h, w, 3), dtype=np.uint8)
    for i, (idx, color, _) in enumerate(results):
        y, x = divmod(i, w)
        idxs[y,x] = idx
        avg_colors[y,x] = color
    return idxs, avg_colors

# -------------
# Full pipeline
# -------------
def ascii_pipeline(img_rgb_np, densities_np, block_size=8, edge_threshold=0, mode="color"):
    # mode: "color" or "mono"
    sobel_thresh = 0.05

    H, W, _ = img_rgb_np.shape
    # Pad image so dimensions are divisible by block_size
    pad_h = (block_size - (H % block_size)) % block_size
    pad_w = (block_size - (W % block_size)) % block_size
    if pad_h > 0 or pad_w > 0:
        img_rgb_np = np.pad(img_rgb_np, ((0,pad_h),(0,pad_w),(0,0)), mode='edge')
        H, W, _ = img_rgb_np.shape

    small_h, small_w = H // block_size, W // block_size

    # --- Luminance & edges ---
    lum_full = np.dot(img_rgb_np[...,:3], [0.2126,0.7152,0.0722])
    dog = difference_of_gaussians(img_rgb_np, s1=1.0, s2=2.0)
    gx = convolve(lum_full, SOBEL_X)
    gy = convolve(lum_full, SOBEL_Y)
    sob_mag = np.hypot(gx, gy)
    sob_ang = np.arctan2(gy, gx)
    sob_mag[dog <= sobel_thresh] = 0.0

    # --- Block-wise ---
    blocks = img_rgb_np.reshape(small_h, block_size, small_w, block_size, 3).swapaxes(1,2)  # (h,w,8,8,3)
    block_means = blocks.mean(axis=(2,3))  # for luminance-based stats
    # lum_blocks not used directly in compute_block_stats (we pass full blocks), but kept for compatibility
    lum_blocks = block_means / 255.0

    # --- Percent yield ---
    max_rgb = block_means.max(axis=2)
    luminances = np.dot(block_means, [0.2126,0.7152,0.0722])
    ideal_scale = 255.0 / np.clip(luminances, 1e-6, None)
    max_scale = 255.0 / np.clip(max_rgb, 1e-6, None)
    scale = np.minimum(ideal_scale, max_scale)

    # In mono mode we skip color normalization & set yield to 1 for every tile
    if mode == "mono":
        percent_yield = np.ones_like(scale, dtype=np.float32)
    else:
        percent_yield = np.clip(scale / ideal_scale, 0, 1)

    # --- Ordered dither ---
    bayer = make_bayer_matrix(small_h, small_w)
    density_perc_vals = np.array([perceptual_brightness(d) for d in densities_np], dtype=np.float32)
    dither_idx, normalized_color = parallel_ordered_dither(blocks, density_perc_vals, percent_yield, bayer)

    # --- Edges ---
    sob_mag_small = sob_mag.reshape(small_h, block_size, small_w, block_size).swapaxes(1,2).mean(axis=(2,3))
    edges = sob_mag_small > edge_threshold

    return {
        "dither_idx": dither_idx,
        "edges": edges,
        "sob_ang": sob_ang,
        "normalized_color": normalized_color,
        "percent_yield": percent_yield,
        "lum_small": lum_blocks,
    }

# -----------------
# Assembly & saving
# -----------------
def assemble_and_save(results, density_groups, edge_textures,
                      output_path, mode="color", edge_only=False, debug=False):
    dither_idx = results["dither_idx"]
    edges = results["edges"]
    sob_ang = results["sob_ang"]
    normalized_color = results["normalized_color"]
    percent_yield = results["percent_yield"]

    small_h, small_w = dither_idx.shape
    density_keys = np.array(sorted(density_groups.keys()))
    key_to_deque = {k: density_groups[k] for k in density_groups.keys()}

    rep_textures = []
    for k in density_keys:
        rep = key_to_deque[k][0]
        rep_textures.append(np.array(rep, dtype=np.uint8))
    rep_textures = np.stack(rep_textures, axis=0) if rep_textures else np.zeros((1,8,8), dtype=np.uint8)

    out_img = np.zeros((small_h*8, small_w*8, 3), dtype=np.uint8)

    # mono ink color (Option B): fixed RGB, dithering already decided density via dither_idx
    mono_ink = np.array([51, 255, 51], dtype=np.uint8)

    for by in range(small_h):
        for bx in range(small_w):
            y0, y1 = by*8, (by+1)*8
            x0, x1 = bx*8, (bx+1)*8

            if edges[by,bx]:
                block_ang = sob_ang[y0:y1, x0:x1]
                char_map = angle_to_edge(block_ang)
                vals, counts = np.unique(char_map, return_counts=True)
                char_choice = vals[np.argmax(counts)]
                tex = edge_textures.get(char_choice)
                if tex is None:
                    tex = rep_textures[-1]
                # Color for edges: in mono mode use mono_ink, else damped normalized color
                if mode == "mono":
                    color = mono_ink
                else:
                    color = (normalized_color[by,bx] * 0.75).astype(np.uint8)
            else:
                if edge_only:
                    tex = np.zeros((8,8), dtype=np.uint8)
                    color = np.zeros(3, dtype=np.uint8)
                else:
                    idx = int(dither_idx[by,bx])
                    idx = np.clip(idx, 0, len(density_keys)-1)
                    k = density_keys[idx]
                    tex_deque = key_to_deque[k]
                    tex = np.array(tex_deque.popleft(), dtype=np.uint8)
                    tex_deque.append(tex.copy())
                    if mode == "mono":
                        # In mono mode the dithering decision came from dither_idx; use single ink color
                        color = mono_ink
                    else:
                        color = normalized_color[by,bx].astype(np.uint8)

            mask = tex.astype(bool)
            block = np.zeros((8,8,3), dtype=np.uint8)
            block[mask] = color
            out_img[y0:y1, x0:x1] = block

    Image.fromarray(out_img).save(output_path)

    if debug:
        # save debug yield map (upsampled)
        debug_map = np.clip(percent_yield*255,0,255).astype(np.uint8)
        debug_big = np.repeat(np.repeat(debug_map, 8, axis=0), 8, axis=1)
        Image.fromarray(debug_big).save("debug_yield.png")

# -----------
# Entry point
# -----------
def run_ascii_pipeline(input_path, output_path, textures_json="textures.json",
                       mode="color", edge_only=False, edge_threshold=0.05,
                       debug=False):
    density_groups, densities, edge_textures = load_textures(textures_json)
    density_keys = np.array(sorted(list(density_groups.keys())), dtype=np.float32)

    img = Image.open(input_path).convert("RGB")
    img_np = np.array(img)

    print("Running ASCII pipeline with multiprocessing...")
    results = ascii_pipeline(img_np, density_keys, block_size=8,
                             edge_threshold=edge_threshold, mode=mode)

    assemble_and_save(results, density_groups, edge_textures,
                      output_path, mode=mode, edge_only=edge_only, debug=debug)

    if debug:
        print(f"Saved {output_path} and debug_yield.png")
    else:
        print(f"Saved {output_path}")

# ----------------
# Script interface
# ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="artwork/black_circle.jpg")
    parser.add_argument("--output", "-o", default="output.png")
    parser.add_argument("--textures", "-t", default="textures.json")
    parser.add_argument("--mode", choices=["color","mono"], default="color")
    parser.add_argument("--edge_only", action="store_true")
    parser.add_argument("--edge_threshold", type=float, default=0.05)
    parser.add_argument("--debug", action="store_true",
                        help="save debug_yield.png showing per-block yield")
    args = parser.parse_args()

    dg, dens, et = load_textures(args.textures)
    print("Density counts (textures per density):")
    for density, tex_deque in sorted(dg.items()):
        print(f"density ~{density:.4f}: {len(tex_deque)} texture(s)")

    run_ascii_pipeline(args.input, args.output, textures_json=args.textures,
                       mode=args.mode, edge_only=args.edge_only, edge_threshold=args.edge_threshold,
                       debug=args.debug)
