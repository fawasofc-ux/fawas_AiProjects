import os, glob, argparse, sys, random
from ultralytics import YOLO

# Parse CLI arguments to select image by index or filename
parser = argparse.ArgumentParser(description="YOLOv8 COCO inference")
parser.add_argument('-i', '--image', help='Image index (0-based) or filename to process; omit for all images', default=None)
args = parser.parse_args()

# Pointed to coco image dolder that downloaded from COCO dataset by terminal command
img_folder = "coco/images/val2017"
all_images = glob.glob(os.path.join(img_folder, '**', '*.jpg'), recursive=True)
all_images.sort()

# If no image argument is given, pick one random image each run
if args.image is None:
    selected_paths = [random.choice(all_images)]
else:
    selected_paths = []
    if args.image.isdigit():
        idx = int(args.image)
        if 0 <= idx < len(all_images):
            selected_paths = [all_images[idx]]
        else:
            print(f"Index {idx} out of range (0-{len(all_images)-1})")
            sys.exit(1)
    else:
        # match by filename
        matches = [p for p in all_images if os.path.basename(p) == args.image]
        if matches:
            selected_paths = matches
        else:
            print(f"Filename '{args.image}' not found in dataset")
            sys.exit(1)

model = YOLO("yolov8n.pt")

for img_path in selected_paths:
    if not os.path.isfile(img_path):
        print(f"Error: {img_path} not found, skipping.")
        continue
    results = model(img_path)
    for result in results:
        print(f"Results for {img_path}:")
        result.show()
        result.save('runs/detect')