import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
from tensorflow.keras.utils import Sequence
from tensorflow.keras.regularizers import l2
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import kagglehub
from sklearn.model_selection import train_test_split
import random
import json
from skimage import measure, segmentation
import albumentations as A

# --- 1.) U-NET ARCHITECTURE  ---

def conv_block_unet(input_tensor, num_filters):
    # This block is used in build_advanced_unet
    x = layers.Conv2D(num_filters, 3, padding="same", kernel_regularizer=l2(1e-4))(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(num_filters, 3, padding="same", kernel_regularizer=l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x

def build_advanced_unet(input_size=(256, 256, 3)):
    """Optimized U-Net with enhanced capacity (96 filters)."""
    inputs = tf.keras.Input(input_size)
    INITIAL_FILTERS = 96

    # Encoder
    c1 = conv_block_unet(inputs, INITIAL_FILTERS); p1 = layers.MaxPooling2D(2)(c1); p1 = layers.Dropout(0.1)(p1)
    c2 = conv_block_unet(p1, INITIAL_FILTERS * 2); p2 = layers.MaxPooling2D(2)(c2); p2 = layers.Dropout(0.1)(p2)
    c3 = conv_block_unet(p2, INITIAL_FILTERS * 4); p3 = layers.MaxPooling2D(2)(c3); p3 = layers.Dropout(0.2)(p3)

    # Bottleneck
    c4 = conv_block_unet(p3, INITIAL_FILTERS * 8); c4 = layers.Dropout(0.2)(c4)

    # Decoder
    u5 = layers.Conv2DTranspose(INITIAL_FILTERS * 4, 2, strides=2, padding='same')(c4); u5 = layers.concatenate([u5, c3])
    c5 = conv_block_unet(u5, INITIAL_FILTERS * 4); c5 = layers.Dropout(0.2)(c5)

    u6 = layers.Conv2DTranspose(INITIAL_FILTERS * 2, 2, strides=2, padding='same')(c5); u6 = layers.concatenate([u6, c2])
    c6 = conv_block_unet(u6, INITIAL_FILTERS * 2); c6 = layers.Dropout(0.1)(c6)

    u7 = layers.Conv2DTranspose(INITIAL_FILTERS, 2, strides=2, padding='same')(c6); u7 = layers.concatenate([u7, c1])
    c7 = conv_block_unet(u7, INITIAL_FILTERS)

    outputs = layers.Conv2D(1, 1, activation='sigmoid')(c7)
    return Model(inputs, outputs)

# --- 2.) DATA HANDLING ---

class CoralDataGenerator(Sequence):
    """
    Data Generator for memory-efficient training.
    Loads and augments data in batches directly from file.
    """
    def __init__(self, image_filepaths, batch_size, image_size, augmentor, create_mask_fn):
        self.image_filepaths = image_filepaths
        self.batch_size = batch_size
        self.image_size = image_size
        self.augmentor = augmentor
        self.create_mask_fn = create_mask_fn
        self.indices = np.arange(len(self.image_filepaths))
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.image_filepaths) / self.batch_size))

    def on_epoch_end(self):
        np.random.shuffle(self.indices)

    def __getitem__(self, index):
        indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        batch_filepaths = [self.image_filepaths[k] for k in indices]

        X, Y = self.__data_generation(batch_filepaths)
        return X, Y

    def __data_generation(self, batch_filepaths):
        X = np.empty((self.batch_size, self.image_size, self.image_size, 3), dtype=np.float32)
        Y = np.empty((self.batch_size, self.image_size, self.image_size, 1), dtype=np.float32)

        for i, filepath in enumerate(batch_filepaths):
            try:
            
                image = cv2.imread(filepath)
                if image is None: continue
                image = cv2.resize(image, (self.image_size, self.image_size))
                mask = self.create_mask_fn(filepath)
                if mask is None: continue
                mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

                augmented = self.augmentor(image=image, mask=mask)
                image_aug = augmented['image']
                mask_aug = augmented['mask']

                X[i,] = image_aug / 255.0
                Y[i,] = np.expand_dims(mask_aug / 255.0, axis=-1)

            except Exception as e:
                print(f"Error in generator processing {filepath}: {e}. Skipping batch item.")
                X[i,] = np.zeros((self.image_size, self.image_size, 3), dtype=np.float32)
                Y[i,] = np.zeros((self.image_size, self.image_size, 1), dtype=np.float32)
                continue

        return X, Y


# --- 3.) TRAINING SETUP ---
print("Starting Advanced U-Net Coral Segmentation (FINAL SOLUTION: DATA GENERATOR)...")

random_seed = random.randint(1, 10000)
print(f"Using random seed: {random_seed}")
np.random.seed(random_seed)
tf.random.set_seed(random_seed)
random.seed(random_seed)

output_dirs = [
    '/content/advanced_coral_segmentation',
    '/content/advanced_coral_segmentation/segmented_images',
    '/content/advanced_coral_segmentation/masks',
    '/content/advanced_coral_segmentation/refined_coral_only',
]

for dir_path in output_dirs:
    os.makedirs(dir_path, exist_ok=True)

# --- 3. KAGGLE DATA LOADING ---
print("\n--- DATA SETUP ---")
print("Downloading Kaggle dataset...")

try:
    path = kagglehub.dataset_download("vencerlanz09/healthy-and-bleached-corals-image-classification")
    print(f"Path to dataset files: {path}")
except Exception as e:
    print(f"FATAL ERROR: Kaggle download failed. Check your environment setup. Error: {e}")
    path = "/kaggle/input/healthy-and-bleached-corals-image-classification"


print("Collecting ALL available images...")
all_image_files = []
for root, dirs, files_list in os.walk(path):
    for file in files_list:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            all_image_files.append(os.path.join(root, file))

random.shuffle(all_image_files)
train_files, val_files = train_test_split(all_image_files, test_size=0.15, random_state=random_seed)

print(f"Total available images in dataset: {len(all_image_files)}.")
print(f"Training file paths: {len(train_files)}. Validation file paths: {len(val_files)}.")


# --- 4. POST-PREPROCESSING ---
def create_advanced_coral_mask(image_path):
    """Generates an initial mask using HSV color heuristics for training ground truth."""
    image = cv2.imread(image_path)
    if image is None: return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    acropora_lower1, acropora_upper1 = np.array([0, 30, 50]), np.array([20, 255, 255])
    acropora_lower2, acropora_upper2 = np.array([20, 30, 60]), np.array([35, 200, 255])
    brain_lower1, brain_upper1 = np.array([0, 50, 30]), np.array([10, 255, 200])
    brain_lower2, brain_upper2 = np.array([160, 50, 30]), np.array([180, 255, 200])
    coral_lower1, coral_upper1 = np.array([0, 40, 40]), np.array([45, 255, 255])
    coral_lower2, coral_upper2 = np.array([85, 40, 40]), np.array([140, 255, 255])
    acropora_mask = (cv2.inRange(hsv, acropora_lower1, acropora_upper1) + cv2.inRange(hsv, acropora_lower2, acropora_upper2))
    brain_mask = (cv2.inRange(hsv, brain_lower1, brain_upper1) + cv2.inRange(hsv, brain_lower2, brain_upper2))
    general_coral_mask = (cv2.inRange(hsv, coral_lower1, coral_upper1) + cv2.inRange(hsv, coral_lower2, coral_upper2))
    combined_mask = cv2.bitwise_or(acropora_mask, brain_mask)
    combined_mask = cv2.bitwise_or(combined_mask, general_coral_mask)
    kernel_medium = np.ones((5,5), np.uint8)
    cleaned_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel_medium)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel_medium)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_DILATE, np.ones((3,3), np.uint8))
    return cleaned_mask

def refine_coral_mask_advanced(pred_mask, min_area=150, min_solidity=0.4, min_extent=0.3):
    """Filters segmentation output using shape criteria for final cleanup (CCA)."""
    binary_mask = (pred_mask > 0.5).astype(np.uint8) * 255
    labeled_mask, num_labels = measure.label(binary_mask, connectivity=2, return_num=True)
    properties = measure.regionprops(labeled_mask)
    refined_mask = np.zeros_like(binary_mask)
    for prop in properties:
        keep_component = False
        if prop.area >= min_area:
            if hasattr(prop, 'solidity') and prop.solidity >= min_solidity:
                keep_component = True
            elif hasattr(prop, 'extent') and prop.extent >= min_extent:
                keep_component = True
            elif prop.area >= 500 and hasattr(prop, 'solidity') and prop.solidity >= 0.2:
                keep_component = True
        if keep_component:
            refined_mask[labeled_mask == prop.label] = 255
    kernel = np.ones((3,3), np.uint8)
    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, kernel)
    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_OPEN, kernel)
    return refined_mask

def create_augmentations():
    """Defines robust data augmentation for better model generalization."""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
    ])


# --- 5. DATA PREPARATION AND TRAINING (USING GENERATORS) ---

IMAGE_SIZE = 256
BATCH_SIZE = 2
AUGMENTOR = create_augmentations()

train_generator = CoralDataGenerator(
    image_filepaths=train_files,
    batch_size=BATCH_SIZE,
    image_size=IMAGE_SIZE,
    augmentor=AUGMENTOR,
    create_mask_fn=create_advanced_coral_mask
)

val_generator = CoralDataGenerator(
    image_filepaths=val_files,
    batch_size=BATCH_SIZE,
    image_size=IMAGE_SIZE,
    augmentor=AUGMENTOR,
    create_mask_fn=create_advanced_coral_mask
)

print(f"Training samples (batches * batch_size): {len(train_generator) * BATCH_SIZE}")
print(f"Validation samples (batches * batch_size): {len(val_generator) * BATCH_SIZE}")


print("\nBuilding Advanced U-Net model...")
model = build_advanced_unet(input_size=(IMAGE_SIZE, IMAGE_SIZE, 3))

#=========== TRAINING SETUP ==================
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
              loss='binary_crossentropy',
              metrics=['accuracy', 'precision', 'recall'])

callbacks_list = [
    callbacks.EarlyStopping(patience=15, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(factor=0.5, patience=5),
    callbacks.ModelCheckpoint('/content/best_unet_model.h5', save_best_only=True)
]

print("Training U-Net...")
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=100,
    callbacks=callbacks_list,
    verbose=1
)


model_save_path = f'/content/advanced_coral_segmentation_unet_seed_{random_seed}.h5'
model.save(model_save_path)
print(f"Advanced U-Net model saved as: {model_save_path}")


# --- . VISUALIZATION AND CORAL-ONLY OUTPUT ---

def save_advanced_segmentation_results(model, val_files, random_seed):
    """Generates the desired coral-only output using bitwise AND operation on a sample."""
    
    sample_files = val_files[:8]

    for count, filepath in enumerate(sample_files):
        try:
           
            image_raw = cv2.imread(filepath)
            if image_raw is None: continue
            test_image_display = cv2.resize(image_raw, (IMAGE_SIZE, IMAGE_SIZE))
            test_image_normalized = test_image_display / 255.0

            
            pred_mask = model.predict(np.expand_dims(test_image_normalized, axis=0), verbose=0)[0]
            refined_mask = refine_coral_mask_advanced(pred_mask[:,:,0])

     
            refined_mask_display = refined_mask.astype(np.uint8)

    
            refined_coral_only = cv2.bitwise_and(
                test_image_display, test_image_display, mask=refined_mask_display
            )

            filename = f"sample_{count+1:03d}_seed_{random_seed}"
            cv2.imwrite(f'/content/advanced_coral_segmentation/refined_coral_only/{filename}_refined_coral_only.jpg',
                        cv2.cvtColor(refined_coral_only, cv2.COLOR_RGB2BGR))

      
            fig, axes = plt.subplots(1, 4, figsize=(20, 5))
            test_image_rgb = cv2.cvtColor(test_image_display, cv2.COLOR_BGR2RGB)
            refined_coral_only_rgb = cv2.cvtColor(refined_coral_only, cv2.COLOR_BGR2RGB)

            axes[0].imshow(test_image_rgb); axes[0].set_title('Original Image'); axes[0].axis('off')
            axes[1].imshow((pred_mask > 0.5)[:,:,0], cmap='gray'); axes[1].set_title('U-Net Output'); axes[1].axis('off')
            axes[2].imshow(refined_mask, cmap='gray'); axes[2].set_title('Refined Mask'); axes[2].axis('off')
            axes[3].imshow(refined_coral_only_rgb); axes[3].set_title('FINAL RESULT (CORAL-ONLY)', fontweight='bold'); axes[3].axis('off')
            plt.tight_layout(); plt.show()
        except Exception as e:
            print(f"Error during visualization of {filepath}: {e}")
            continue

save_advanced_segmentation_results(model, val_files, random_seed)



plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
plt.title('Model Accuracy (U-Net)', fontweight='bold')
plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.title('Model Loss (U-Net)', fontweight='bold')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
plt.plot(history.history['precision'], label='Precision', linewidth=2)
plt.plot(history.history['recall'], label='Recall', linewidth=2)
plt.title('Precision & Recall (U-Net)', fontweight='bold')
plt.xlabel('Epoch'); plt.ylabel('Score'); plt.legend(); plt.grid(True, alpha=0.3)

plt.tight_layout(); plt.show()


training_summary = {
    "project": "Professional Coral Segmentation AI - U-Net",
    "random_seed": random_seed,
    "source_dataset": "vencerlanz09/healthy-and-bleached-corals-image-classification",
    "model_architecture": "Advanced U-Net (L2 Regularized & Data Generator)",
    "final_validation_accuracy": float(history.history['val_accuracy'][-1]),
    "final_validation_loss": float(history.history['val_loss'][-1]),
    "total_epochs_trained": len(history.history['accuracy']),
}

with open(f'/content/advanced_coral_segmentation/professional_summary_unet_seed_{random_seed}.json', 'w') as f:
    json.dump(training_summary, f, indent=2)

print("\n" + "="*70)
print("U-NET CORAL SEGMENTATION STARTED. FINAL MEMORY-STABLE SOLUTION.")
print("="*70)
print(f"Training is running on the full dataset using the Data Generator to prevent memory crash.")