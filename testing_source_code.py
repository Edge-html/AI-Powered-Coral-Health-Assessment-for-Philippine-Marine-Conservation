# ==================== IMPORTS ====================
import tensorflow as tf
from tensorflow.keras import layers, Model, models
from tensorflow.keras.regularizers import l2
from tensorflow.keras import backend as K
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import random
from skimage import measure
from glob import glob
from tensorflow.keras.utils import Sequence
import json
from google.colab import files
import shutil

# ==================== LOSS FUNCTIONS ====================
def dice_loss(y_true, y_pred):
    smooth = 1e-6
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def bce_dice_loss(y_true, y_pred):
    return tf.keras.losses.binary_crossentropy(y_true, y_pred) + dice_loss(y_true, y_pred)

def focal_loss(gamma=2.0, alpha=0.25):
    def focal_loss_fixed(y_true, y_pred):
        pt_1 = tf.where(tf.equal(y_true, 1), y_pred, tf.ones_like(y_pred))
        pt_0 = tf.where(tf.equal(y_true, 0), y_pred, tf.zeros_like(y_pred))
        return -K.mean(alpha * K.pow(1. - pt_1, gamma) * K.log(pt_1 + K.epsilon())) \
               - K.mean((1 - alpha) * K.pow(pt_0, gamma) * K.log(1. - pt_0 + K.epsilon()))
    return focal_loss_fixed

# ==================== U-NET ARCHITECTURE ====================
def conv_block_unet(input_tensor, num_filters, use_attention=False):
    x = layers.Conv2D(num_filters, 3, padding="same", kernel_regularizer=l2(1e-5))(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(num_filters, 3, padding="same", kernel_regularizer=l2(1e-5))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    if use_attention:
        attention = layers.Conv2D(1, 1, padding='same', activation='sigmoid')(x)
        x = layers.multiply([x, attention])
    return x

def build_advanced_unet(input_size=(256, 256, 3)):
    inputs = tf.keras.Input(input_size)
    INITIAL_FILTERS = 96
    c1 = conv_block_unet(inputs, INITIAL_FILTERS); p1 = layers.MaxPooling2D(2)(c1); p1 = layers.Dropout(0.1)(p1)
    c2 = conv_block_unet(p1, INITIAL_FILTERS * 2); p2 = layers.MaxPooling2D(2)(c2); p2 = layers.Dropout(0.1)(p2)
    c3 = conv_block_unet(p2, INITIAL_FILTERS * 4); p3 = layers.MaxPooling2D(2)(c3); p3 = layers.Dropout(0.15)(p3)
    c4 = conv_block_unet(p3, INITIAL_FILTERS * 8); c4 = layers.Dropout(0.2)(c4)
    u5 = layers.Conv2DTranspose(INITIAL_FILTERS * 4, 2, strides=2, padding='same')(c4)
    u5 = layers.concatenate([u5, c3])
    c5 = conv_block_unet(u5, INITIAL_FILTERS * 4, use_attention=True); c5 = layers.Dropout(0.15)(c5)
    u6 = layers.Conv2DTranspose(INITIAL_FILTERS * 2, 2, strides=2, padding='same')(c5)
    u6 = layers.concatenate([u6, c2])
    c6 = conv_block_unet(u6, INITIAL_FILTERS * 2, use_attention=True); c6 = layers.Dropout(0.1)(c6)
    u7 = layers.Conv2DTranspose(INITIAL_FILTERS, 2, strides=2, padding='same')(c6)
    u7 = layers.concatenate([u7, c1])
    c7 = conv_block_unet(u7, INITIAL_FILTERS, use_attention=True)
    outputs = layers.Conv2D(1, 1, activation='sigmoid', dtype='float32')(c7)
    return Model(inputs, outputs)

# ==================== IMAGE ENHANCEMENT ====================
def enhance_coral_image(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return enhanced

# ==================== GROUND TRUTH GENERATION ====================
def create_advanced_ground_truth_mask(image_path):
    image = cv2.imread(image_path)
    if image is None: return None
    enhanced = enhance_coral_image(image)
    hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
    mask_red = cv2.inRange(hsv, np.array([0, 40, 40]), np.array([20, 255, 255]))
    mask_yellow = cv2.inRange(hsv, np.array([20, 40, 40]), np.array([45, 255, 255]))
    mask_pink = cv2.inRange(hsv, np.array([150, 40, 40]), np.array([180, 255, 255]))
    coral_color_mask = cv2.bitwise_or(mask_red, cv2.bitwise_or(mask_yellow, mask_pink))
    water_mask = cv2.inRange(hsv, np.array([80, 0, 0]), np.array([150, 200, 255]))
    coral_color_mask = cv2.bitwise_and(coral_color_mask, cv2.bitwise_not(water_mask))
    lab_L, _, _ = cv2.split(lab)
    bright_mask = cv2.inRange(lab_L, 100, 255)
    coral_color_mask = cv2.bitwise_and(coral_color_mask, bright_mask)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_abs = np.uint8(np.absolute(lap))
    texture_mask = cv2.inRange(lap_abs, 25, 255)
    coral_color_mask = cv2.bitwise_and(coral_color_mask, texture_mask)
    kernel = np.ones((3,3), np.uint8)
    cleaned = cv2.morphologyEx(coral_color_mask, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
    labeled = measure.label(cleaned)
    final_mask = np.zeros_like(cleaned)
    min_area = image.shape[0] * image.shape[1] * 0.004
    for region in measure.regionprops(labeled):
        if region.area >= min_area and region.solidity >= 0.4:
            final_mask[labeled == region.label] = 255
    return final_mask

# ==================== WATER SUPPRESSION ====================
def suppress_water_regions(enhanced_image, coral_mask):
    hsv = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    water_like = cv2.inRange(hsv, np.array([80, 0, 0]), np.array([150, 160, 255]))
    dark_regions = cv2.inRange(v, 0, 70)
    background_zones = cv2.bitwise_or(water_like, dark_regions)
    cleaned_mask = cv2.bitwise_and(coral_mask, cv2.bitwise_not(background_zones))
    kernel = np.ones((3, 3), np.uint8)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, kernel)
    return cleaned_mask

# ==================== POST PROCESSING AND VISUALIZATION ====================
def refine_coral_mask(pred_mask, enhanced_image, min_area_ratio=0.005):
    threshold = 0.5
    binary_mask = (pred_mask > threshold).astype(np.uint8) * 255
    kernel_small = np.ones((3, 3), np.uint8)
    cleaned_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_small)
    kernel_medium = np.ones((5, 5), np.uint8)
    connected_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel_medium)
    labeled_mask, num_labels = measure.label(connected_mask, connectivity=2, return_num=True)
    refined_mask = np.zeros_like(connected_mask)
    total_area = connected_mask.shape[0] * connected_mask.shape[1]
    min_area = total_area * min_area_ratio
    for prop in measure.regionprops(labeled_mask):
        if prop.area >= min_area and prop.solidity >= 0.3:
            refined_mask[labeled_mask == prop.label] = 255
    kernel_smooth = np.ones((3, 3), np.uint8)
    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, kernel_smooth)
    refined_mask = suppress_water_regions(enhanced_image, refined_mask)
    return refined_mask, threshold

# ==================== FINAL RESULT (CORAL-ONLY, NO ORANGE) ====================
def create_colored_overlay(image, mask):
    """Return coral-only image with black background."""
    mask_3ch = np.repeat((mask > 127)[:, :, np.newaxis], 3, axis=2).astype(np.uint8)
    coral_only = image.copy()
    coral_only[mask_3ch == 0] = 0
    return coral_only

# ==================== METRICS ====================
def calculate_iou(mask1, mask2):
    intersection = np.logical_and(mask1, mask2)
    union = np.logical_or(mask1, mask2)
    return np.sum(intersection) / np.sum(union) if np.sum(union) > 0 else 0

def calculate_dice(mask1, mask2):
    intersection = np.sum(mask1 * mask2)
    return (2. * intersection) / (np.sum(mask1) + np.sum(mask2)) if (np.sum(mask1) + np.sum(mask2)) > 0 else 0

def calculate_pixel_accuracy(mask1, mask2):
    correct = np.sum(mask1 == mask2)
    return correct / mask1.size

# ==================== TEST CONFIG ====================
TEST_DIR = '/content/test_images2/test_corals'
MODEL_PATH = '/content/best_unet_model.h5'
IMAGE_SIZE = 256
SAMPLES_TO_VISUALIZE = 10
MAX_TEST_IMAGES = 50

os.makedirs('/content/test_results/segmented_output', exist_ok=True)
os.makedirs('/content/test_results/masks', exist_ok=True)

# ==================== MODEL LOADING ====================
try:
    custom_objects = {
        'conv_block_unet': conv_block_unet,
        'build_advanced_unet': build_advanced_unet,
        'dice_loss': dice_loss,
        'bce_dice_loss': bce_dice_loss,
        'focal_loss_fixed': focal_loss(gamma=2.0, alpha=0.25)
    }
    model = models.load_model(MODEL_PATH, custom_objects=custom_objects)
    print("✅ Loaded trained U-Net model.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = build_advanced_unet((IMAGE_SIZE, IMAGE_SIZE, 3))
    model.compile(optimizer='adam', loss=bce_dice_loss, metrics=['accuracy'])

# ==================== TEST LOOP ====================
test_image_files = glob(os.path.join(TEST_DIR, '*.[jp][pn]g')) + glob(os.path.join(TEST_DIR, '*.jpeg'))
if len(test_image_files) > MAX_TEST_IMAGES:
    test_image_files = random.sample(test_image_files, MAX_TEST_IMAGES)

iou_scores, dice_scores, pixel_accuracies, density_scores = [], [], [], []
total_correct_pixels, total_pixels = 0, 0
visualized_count = 0

for idx, image_path in enumerate(test_image_files):
    image_raw = cv2.imread(image_path)
    if image_raw is None: continue
    enhanced_image = enhance_coral_image(image_raw)
    resized = cv2.resize(enhanced_image, (IMAGE_SIZE, IMAGE_SIZE))
    normalized = resized / 255.0
    pred_mask = model.predict(np.expand_dims(normalized, axis=0), verbose=0)[0]
    refined_mask, threshold_used = refine_coral_mask(pred_mask[:,:,0], resized)
    refined_mask_binary = (refined_mask > 127).astype(np.uint8)
    ground_truth_mask = create_advanced_ground_truth_mask(image_path)
    if ground_truth_mask is None: continue
    ground_truth_resized = cv2.resize(ground_truth_mask, (IMAGE_SIZE, IMAGE_SIZE))
    ground_truth_binary = (ground_truth_resized > 127).astype(np.uint8)


    iou = calculate_iou(refined_mask_binary, ground_truth_binary)
    dice = calculate_dice(refined_mask_binary, ground_truth_binary)
    acc = calculate_pixel_accuracy(refined_mask_binary, ground_truth_binary)
    density = (np.sum(refined_mask_binary) / (IMAGE_SIZE**2)) * 100
    iou_scores.append(iou); dice_scores.append(dice)
    pixel_accuracies.append(acc); density_scores.append(density)
    total_correct_pixels += np.sum(refined_mask_binary == ground_truth_binary)
    total_pixels += refined_mask_binary.size

    # Final coral-only visualization
    coral_only = create_colored_overlay(resized, refined_mask)
    name = os.path.splitext(os.path.basename(image_path))[0]

    # ==================== NEW/MODIFIED LOGIC START ====================
    
    if np.sum(refined_mask) == 0:
       
        coral_only = resized.copy()
        final_title = f"FINAL (No Coral Detected)"
        final_color = 'red'
    else:
       
        final_title = "FINAL RESULT (CORAL-ONLY)"
        final_color = 'green'
    # ==================== NEW/MODIFIED LOGIC END ====================

    
    cv2.imwrite(f'/content/test_results/segmented_output/coral_only_{name}.png', coral_only)
    cv2.imwrite(f'/content/test_results/masks/mask_{name}.png', refined_mask)

    # Display sample output
    if visualized_count < SAMPLES_TO_VISUALIZE:
        fig, ax = plt.subplots(1, 3, figsize=(18, 6))
        ax[0].imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)); ax[0].set_title(f"Original Image ({idx+1}/{len(test_image_files)})")
        ax[1].imshow(refined_mask_binary, cmap='gray'); ax[1].set_title(f"Segmentation Mask (Density: {density:.2f}%)")
        # Use the dynamic title and color from our new logic
        ax[2].imshow(cv2.cvtColor(coral_only, cv2.COLOR_BGR2RGB)); ax[2].set_title(final_title, color=final_color)
        for a in ax: a.axis('off')
        plt.tight_layout(); plt.show()
        visualized_count += 1

# ==================== SUMMARY ====================
overall_accuracy = (total_correct_pixels / total_pixels) * 100 if total_pixels > 0 else 0

results = {
    "avg_iou": np.mean(iou_scores) * 100 if iou_scores else 0,
    "avg_dice": np.mean(dice_scores) * 100 if dice_scores else 0,
    "avg_accuracy": np.mean(pixel_accuracies) * 100 if pixel_accuracies else 0,
    "overall_accuracy": overall_accuracy,
    "avg_density": np.mean(density_scores) if density_scores else 0
}

print("\n===== FINAL SEGMENTATION RESULTS (PERCENT) =====")

print(f"Average Pixel Accuracy (per image): {results['avg_accuracy']:.2f}%")
print(f"Overall Pixel Accuracy (global): {results['overall_accuracy']:.2f}%")


with open('/content/test_results/enhanced_test_summary.json', 'w') as f:
    json.dump(results, f, indent=2)

print("✅ Results saved to /content/test_results/")

# ==================== ZIP OUTPUT ====================
zip_path = "/content/test_results.zip"
shutil.make_archive("/content/test_results", 'zip', "/content/test_results")
print("📦 Zipped results at:", zip_path)
files.download(zip_path)