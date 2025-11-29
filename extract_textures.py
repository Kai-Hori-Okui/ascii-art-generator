from PIL import Image
import numpy as np
import json

def extract_textures_with_edges(image_path, char_width=8, char_height=8):
    img = Image.open(image_path).convert("1")
    w, h = img.size

    num_rows = h // char_height
    num_cols = w // char_width

    # Positions of edge textures in the charset
    edge_positions = {
        "-": (0, 13),
        "/": (0, 15),
        "\\": (3, 12),
        "|": (5, 12)
    }

    density_textures = []
    edge_textures = {}

    for row in range(num_rows):
        for col in range(num_cols):
            tile = img.crop((col*char_width, row*char_height, (col+1)*char_width, (row+1)*char_height))
            arr = np.array(tile, dtype=np.uint8)
            arr = (arr > 0).astype(np.uint8)  # white=1, black=0
            flattened = arr.flatten().tolist()

            # If this tile is an edge texture, store in edge_textures
            for char, (erow, ecol) in edge_positions.items():
                if row == erow and col == ecol:
                    edge_textures[char] = flattened
                    break
            else:
                # Only non-edge tiles go into density textures
                # if row != num_rows-1 or col != num_cols-1:
                density_textures.append(flattened)

    return density_textures, edge_textures

if __name__ == "__main__":
    density_textures, edge_textures = extract_textures_with_edges("charset.png")
    textures_json = {
        "density": density_textures,
        "edges": edge_textures
    }
    with open("textures.json", "w") as f:
        json.dump(textures_json, f)
    print(f"Saved {len(density_textures)} density textures and {len(edge_textures)} edge textures.")
