###############################################################################################################
# RANDOMLY SAMPLE IMAGES, STITCH THEM FOR SURVEY
###############################################################################################################

import os
import random
from PIL import Image

# Source folders
folder1 = "images/inferred_renders_zones"  
folder2 = "images/inferred_renders"        

# Output folders
real_dir = "images/form_real"
fake_dir = "images/form_fake"
stitched_dir = "images/form_stitched"

os.makedirs(real_dir, exist_ok=True)
os.makedirs(fake_dir, exist_ok=True)
os.makedirs(stitched_dir, exist_ok=True)

# N random image file paths
def get_random_images(folder, count=5):
    images = [f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    return random.sample(images, min(count, len(images)))

# sequential numbering
def save_images(src_folder, image_list, dst_folder):
    for idx, img_name in enumerate(image_list, start=1):
        src_path = os.path.join(src_folder, img_name)
        img = Image.open(src_path).convert("RGB")
        img.save(os.path.join(dst_folder, f"{idx}.png"))

images1 = get_random_images(folder1)  # real
images2 = get_random_images(folder2)  # fake

save_images(folder1, images1, real_dir)
save_images(folder2, images2, fake_dir)

side_info = []

# Stitch with random order 
for idx, (img1_name, img2_name) in enumerate(zip(images1, images2), start=1):
    img1 = Image.open(os.path.join(folder1, img1_name)).convert("RGB")
    img2 = Image.open(os.path.join(folder2, img2_name)).convert("RGB")

    target_h = min(img1.height, img2.height)
    img1 = img1.resize((int(img1.width * target_h / img1.height), target_h))
    img2 = img2.resize((int(img2.width * target_h / img2.height), target_h))

    # Randomize order per pair
    if random.choice([True, False]):
        left, right = img1, img2
        side_info.append(f"{idx}.png: LEFT=real, RIGHT=fake")
    else:
        left, right = img2, img1
        side_info.append(f"{idx}.png: LEFT=fake, RIGHT=real")

    # Create canvas
    total_w = left.width + 8 + right.width
    combined = Image.new("RGB", (total_w, target_h), color=(255, 255, 255))
    combined.paste(left, (0, 0))
    combined.paste(right, (left.width + 8, 0))

    combined.save(os.path.join(stitched_dir, f"{idx}.png"))

# Save side information
with open(os.path.join(stitched_dir, "sides.txt"), "w") as f:
    f.write("\n".join(side_info))
