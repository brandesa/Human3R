import argparse
import os
import numpy as np
from PIL import Image

LEE = [
    "double-stairs_lee_01",
    "double-stairs_lee_02",
]

XHALL1 = [
    "stepping-stones_xhall_01",
    "high-object_xhall_01",
    "double-high-object_xhall_01",
    "narrow-path_xhall_01",
    "cliff-path_xhall_01",
    "crawling_xhall_01",
]

XHALL2 = [
    "exomc-parkour_xhall_01",
    "exomc-parkour_xhall_02",
    "exomc-parkour_xhall_03",
    "exomc-parkour_xhall_04",
    "exomc-parkour_xhall_05",
    "exomc-parkour_xhall_06",
]

XHALL3 = [
    # "exo-standing_s1_xhall_01",
    # "exo-standing_s6_xhall_01",
    # "exo-walking_s4_xhall_01",
    # "exo-walking_s5_xhall_01",
    # "exo-high-object_s4_xhall_01",
    # "exo-high-object_s5_xhall_01",
    # "exo-cliff-stones_s4_xhall_01",
    # "exo-cliff-stones_s5_xhall_01",
    # "exo-parkour_s4_xhall_01",
]

GYM = [
    "climbing_s3_gym_01",
    "crawling_s3_gym_01",
    "double-high-object_s2_gym_01",
    "overhang-object_s2_gym_03",
    "parkour_s1_gym_01",
    "parkour_s1_gym_02",
    "parkour_s1_gym_03",
    "parkour_s3_gym_01",
    "walking_s2_gym_01",
]

GYM2 = [
    # "parkour_s1_gym_04",
    # "parkour_s1_gym_05",
    # "parkour_s1_gym_06",
    # "parkour_s1_gym_07",
]

BZB = [
    # "crawling_s1_bzb_02",
    # "crawling_s1_bzb_03",       
    "cliff_s4_bzb_01",
    # "cliff_s4_bzb_02",
    # "cliff-jump_s4_bzb_01",
    # "cliff-jump_s4_bzb_02",
    # "window_s4_bzb_01",
    # "rescue_s4_bzb_01",
    "rocky-path_s7_bzb_01",
    "rocky-path_s7_bzb_02",
    # "window-rocky_s7_bzb_01",
    # "window-rocky_s7_bzb_02",
    # "walking_s7_bzb_01",
    # "walking_rocky_s7_bzb_01",
    "walking_rocky_s7_bzb_02",
    # "cliff-jump_s7_bzb_01",
    "cliff_s8_bzb_01",
    # "cliff-jump_s8_bzb_01",
    # "window_s8_bzb_01",
    # "rocky-path_s8_bzb_01",
]

EVAL = XHALL2 + XHALL3
ALL = EVAL + LEE + XHALL1 + GYM + GYM2 + BZB
JOSH = XHALL3 + GYM2 + BZB #["walking_s2_gym_01"]
ONE = ["cliff_s4_bzb_02"] #["window-rocky_s7_bzb_01"]


def clear_folder(output_folder_path):
    for filename in os.listdir(output_folder_path):
            file_path = os.path.join(output_folder_path, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
                

def save_images_to_folder(input_folder_path: str, output_folder_path: str, r: list):
    """
    Saves an array of images to a specified folder, with enumerated filenames.

    Args:
        images_array (np.ndarray): A NumPy array of images, expected to be of shape 
                                   (N, H, W, 3) for RGB or (N, H, W) for grayscale,
                                   where N is the number of images.
                                   Values should be in the range [0, 255].
        output_folder_path (str): The path to the directory where the images will be saved.
    """
    data = np.load(input_folder_path, allow_pickle=True)

    try:
        images_array = data['aria_obs_rgb_imgs']
        # Ensure the output directory exists
        os.makedirs(output_folder_path, exist_ok=True)
        clear_folder(output_folder_path)

        num_images = images_array.shape[0]

        for i in range(r[0], num_images):
            image_array = images_array[i]
            
            # Convert NumPy array to a PIL Image
            if image_array.ndim == 3 and image_array.shape[2] == 3:
                image = Image.fromarray(image_array.astype(np.uint8), 'RGB')
            elif image_array.ndim == 2:
                image = Image.fromarray(image_array.astype(np.uint8), 'L') # Grayscale
            else:
                print(f"[ERROR] Unsupported image array shape for image {i}: {image_array.shape}")
                continue

            # Construct the filename with zero-padding
            file_name = f"{(i):06d}.jpg"
            full_path = os.path.join(output_folder_path, file_name)

            # Save the image
            image.save(full_path, 'JPEG', quality=95)
            
        print(f"[INFO] Saved {(i-r[0])+1} images to {output_folder_path}")

    except Exception as e:
        print(f"[ERROR] Failed to save images: {e}")


def load_data(input_folder_path: str, output_folder_path: str, range: list):

    # parser = argparse.ArgumentParser(description="Load images from a .npz file and save them to a folder.")
    # parser.add_argument("--input_folder_path", type=str, required=True, help="Path to the input .npz file containing images.")
    # parser.add_argument("--output_folder_path", type=str, required=True, help="Path to the output folder where images will be saved.")
    # parser.add_argument("--range", type=int, nargs=2, default=[0, 100], help="Range of images to save (e.g., 0 100 for the first 100 images).")

    # args = parser.parse_args()

    #create img folder if it doesn't exist
    img_folder = output_folder_path + "/rgb"
    if not os.path.exists(img_folder):
        os.makedirs(img_folder)
    
    # if os.path.exists(args.output_folder_path + "/mask"):
    #     clear_folder(args.output_folder_path + "/mask")
    # if os.path.exists(args.output_folder_path + "/vis"):
    #     clear_folder(args.output_folder_path + "/vis")
    save_images_to_folder(input_folder_path, img_folder, range)

