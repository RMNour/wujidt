import json
import cv2
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont

labels = [
    "door", "cabinetDoor", "refrigeratorDoor", "window", "chair",
    "table", "cabinet", "couch", "openedDoor", "pole"
]
# Fixed color palette for classes (BGR format for OpenCV)
class_colors = {
    "door": (0, 255, 0),
    "cabinetDoor": (255, 0, 0),
    "refrigeratorDoor": (0, 165, 255),
    "window": (255, 255, 0),
    "chair": (128, 0, 128),
    "table": (0, 0, 255),
    "cabinet": (255, 20, 147),
    "couch": (0, 215, 255),
    "openedDoor": (139, 0, 0),
    "pole": (47, 79, 79)
}

# Load a digital/monospace font (fallback to default if missing)
try:
    FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"  # Linux
    font = ImageFont.truetype(FONT_PATH, 20)
except:
    font = ImageFont.load_default()

def bgr_to_rgb(color):
    return (color[2], color[1], color[0])

def calculate_arrow_position(bbox, image_width, image_height, placed_labels, margin=20):
    """Calculate arrow start/end positions with collision avoidance."""
    center_x, center_y, width, height = bbox
    center_px = center_x * image_width
    center_py = center_y * image_height
    width_px = width * image_width
    height_px = height * image_height

    label_offset = 80

    # Try left first
    candidate_positions = [
       (center_px - width_px / 2 - label_offset, center_py),  # left
       (center_px + width_px / 2 + label_offset, center_py),  # right
       (center_px, center_py - height_px / 2 - label_offset), # up
       (center_px, center_py + height_px / 2 + label_offset)  # down
    ]

    chosen_x, chosen_y = candidate_positions[0]

    # Clamp inside image
    def clamp(x, y):
        return max(50, min(image_width - 50, x)), max(20, min(image_height - 20, y))

    def collides(x, y):
        for (px, py, pw, ph) in placed_labels:
            if abs(x - px) < pw + margin and abs(y - py) < ph + margin:
                return True
        return False

    # Pick first non-colliding position
    for cand_x, cand_y in candidate_positions:
        cx, cy = clamp(cand_x, cand_y)
        if not collides(cx, cy):
            chosen_x, chosen_y = cx, cy
            break

    # Arrow target (edge of bbox)
    if chosen_x < center_px:
        end_x = center_px - width_px / 2
        end_y = center_py
    else:
        end_x = center_px + width_px / 2
        end_y = center_py

    return (int(chosen_x), int(chosen_y)), (int(end_x), int(end_y))

def add_arrows_to_annotation(annotation, image_shape):
    """Add arrow metadata to annotation JSON with collision avoidance."""
    h, w = image_shape[:2]
    enhanced = annotation.copy()
    arrows = []
    placed_labels = []

    for i, obj in enumerate(annotation['objects']):
        class_id = obj['class_id']
        bbox = obj['bbox']
        label_name = labels[class_id] if class_id < len(labels) else f"unknown{class_id}"

        # Estimate label size for collision (using font)
        tw, th = 80, 25

        start, end = calculate_arrow_position(bbox, w, h, placed_labels)

        # Save the placed label box (for collision checks later)
        placed_labels.append((start[0], start[1], tw, th))

        arrow = {
            "object_index": i,
            "class_name": label_name,
            "arrow_start": [start[0]/w, start[1]/h],
            "arrow_end": [end[0]/w, end[1]/h]
        }
        arrows.append(arrow)

    enhanced['arrows'] = arrows
    return enhanced

def draw_label_box(image, text, pos, color):
    """Draw filled box with digital font text (using Pillow)."""
    x, y = pos
    # Convert OpenCV image to PIL
    img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    # --- Get text size (compatible with all Pillow versions) ---
    try:
        # Newer Pillow
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except AttributeError:
        # Fallback for older Pillow
        tw, th = font.getsize(text)

    # Background box
    box_x1, box_y1 = x, y - th - 4
    box_x2, box_y2 = x + tw + 6, y + 4
   # Background box
    draw.rectangle([box_x1, box_y1, box_x2, box_y2], fill=bgr_to_rgb(color))

    # Pick contrast text color using RGB
    brightness = (0.299*color[0] + 0.587*color[1] + 0.114*color[2])  # use BGR here
    text_color = (0, 0, 0) if brightness > 150 else (255, 255, 255)

    # Draw text
    draw.text((x+3, y-th), text, font=font, fill=text_color)

    # Convert back to OpenCV
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def draw_annotations(image, annotation):
    h, w = image.shape[:2]

    for obj, arrow in zip(annotation["objects"], annotation["arrows"]):
        class_id = obj["class_id"]
        bbox = obj["bbox"]
        cx, cy, bw, bh = bbox
        cx, cy, bw, bh = cx*w, cy*h, bw*w, bh*h
        x1, y1 = int(cx - bw/2), int(cy - bh/2)
        x2, y2 = int(cx + bw/2), int(cy + bh/2)

        label = labels[class_id] if class_id < len(labels) else f"unknown{class_id}"
        color = class_colors.get(label, (0, 255, 255))

        # BBox
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        # Arrow
        start = (int(arrow["arrow_start"][0]*w), int(arrow["arrow_start"][1]*h))
        end = (int(arrow["arrow_end"][0]*w), int(arrow["arrow_end"][1]*h))
        cv2.arrowedLine(image, start, end, color, 2, tipLength=0.2)

        # Label
        image = draw_label_box(image, label, (start[0], start[1]-10), color)

    return image


def process_jsonl_file(input_file, image_dir, output_jsonl, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    processed_count = 0

    with open(input_file, "r") as infile, open(output_jsonl, "w") as outfile:
        for line_num, line in enumerate(infile, 1):
            try:
                annotation = json.loads(line.strip())
                image_name = annotation["image"]
                image_path = os.path.join(image_dir, image_name)

                image = cv2.imread(image_path)
                if image is None:
                    print(f"⚠️ Could not load {image_path}")
                    continue

                enhanced_annotation = add_arrows_to_annotation(annotation, image.shape)

                json.dump(enhanced_annotation, outfile)
                outfile.write("\n")

                vis_image = draw_annotations(image, enhanced_annotation)
                output_path = os.path.join(output_dir, image_name)
                cv2.imwrite(output_path, vis_image)

                processed_count += 1
                print(f"Processed {image_name}")

            except Exception as e:
                print(f"⚠️ Error on line {line_num}: {e}")

    print(f"\n🎉 Completed! Processed {processed_count} images.")
    print(f"Output JSONL: {output_jsonl}")
    print(f"Annotated images: {output_dir}")


if __name__ == "__main__":
    input_jsonl = "data/samples/labels.jsonl"
    image_dir = "data/samples/images"
    output_jsonl = "data/samples/labels_with_arrows.jsonl"
    output_dir = "data/samples/visualized"

    process_jsonl_file(input_jsonl, image_dir, output_jsonl, output_dir)