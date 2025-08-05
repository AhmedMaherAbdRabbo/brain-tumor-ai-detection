"""## 1. import libraries"""

import os
import cv2
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from glob import glob
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import Sequence
import tensorflow.keras.backend as K
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

import warnings
warnings.filterwarnings("ignore")

"""## 2. Prepare data"""

def get_image_mask_pairs(base_path="/content/lgg"):
    print(f"Searching for data in: {base_path}")

    mask_paths = []
    for subdir in ['lgg-mri-segmentation', 'kaggle_3m']:
        full_path = os.path.join(base_path, subdir)
        if os.path.exists(full_path):
            masks = glob(f'{full_path}/**/*_mask*.tif', recursive=True)
            mask_paths.extend(masks)

    image_paths = []
    valid_pairs = []

    for mask_path in mask_paths:
        image_path = mask_path.replace('_mask', '')
        if os.path.exists(image_path) and os.path.exists(mask_path):
            valid_pairs.append({
                'image_path': image_path,
                'mask_path': mask_path
            })

    df = pd.DataFrame(valid_pairs)
    print(f"Total valid image-mask pairs: {len(df)}")
    return df

df = get_image_mask_pairs()

df

# Split data
train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

print(f"Train samples: {len(train_df)}")
print(f"Validation samples: {len(val_df)}")
print(f"Test samples: {len(test_df)}")

"""## 3. Data Generator"""

class BrainDataGenerator(Sequence):
    def __init__(self, df, batch_size=8, img_size=(128, 128), augment=False):
        self.df = df.reset_index(drop=True)
        self.batch_size = batch_size
        self.img_size = img_size
        self.augment = augment

    def __len__(self):
        return math.ceil(len(self.df) / self.batch_size)

    def __getitem__(self, index):
        batch = self.df.iloc[index * self.batch_size:(index + 1) * self.batch_size]
        X, y = [], []

        for _, row in batch.iterrows():
            img = cv2.imread(row['image_path'])
            mask = cv2.imread(row['mask_path'], cv2.IMREAD_GRAYSCALE)

            if img is None or mask is None:
                continue

            img = cv2.resize(img, self.img_size)
            mask = cv2.resize(mask, self.img_size)

            img = img.astype(np.float32) / 255.0
            mask = (mask > 127).astype(np.float32)[..., np.newaxis]

            if self.augment and np.random.rand() > 0.5:
                img = np.fliplr(img)
                mask = np.fliplr(mask)

            X.append(img)
            y.append(mask)

        return np.array(X), np.array(y)

# Create generators
train_gen = BrainDataGenerator(train_df, batch_size=8, augment=True)
val_gen = BrainDataGenerator(val_df, batch_size=8, augment=False)
test_gen = BrainDataGenerator(test_df, batch_size=8, augment=False)

"""## 4. U-Net Model"""

def conv_block(input_tensor, num_filters, dropout_rate=0.1):
    x = layers.Conv2D(num_filters, (3, 3), padding="same")(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(num_filters, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate)(x)

    return x

def build_unet(input_shape=(128, 128, 3)):
    inputs = layers.Input(input_shape)

    # Encoder
    c1 = conv_block(inputs, 32, 0.1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = conv_block(p1, 64, 0.1)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = conv_block(p2, 128, 0.2)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    # Bottleneck
    b = conv_block(p3, 256, 0.3)

    # Decoder
    u1 = layers.UpSampling2D((2, 2))(b)
    u1 = layers.concatenate([u1, c3])
    c4 = conv_block(u1, 128, 0.2)

    u2 = layers.UpSampling2D((2, 2))(c4)
    u2 = layers.concatenate([u2, c2])
    c5 = conv_block(u2, 64, 0.1)

    u3 = layers.UpSampling2D((2, 2))(c5)
    u3 = layers.concatenate([u3, c1])
    c6 = conv_block(u3, 32, 0.1)

    # Output
    outputs = layers.Conv2D(1, (1, 1), activation="sigmoid")(c6)

    model = models.Model(inputs, outputs, name="U-Net")
    return model

"""## 5. Build and Compile Model"""

model = build_unet()

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("Model compiled successfully!")

"""## 6. Training Setup"""

# Callbacks
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        mode='min',
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
]

"""## 7. Start Training

"""

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=5,
    callbacks=callbacks,
    verbose=1
)

"""## 8. Evaluation"""

test_scores = model.evaluate(test_gen, verbose=1)

print(f"FINAL TEST RESULTS:")
print(f"Test Loss: {test_scores[0]:.4f}")
print(f"Test Accuracy: {test_scores[1]:.4f}")

"""## 9. Visualization"""

def visualize_predictions(model, test_df, num_samples=6, model_input_size=(128, 128)):
    fig, axes = plt.subplots(num_samples, 3, figsize=(14, 4*num_samples))

    for i in range(num_samples):
        idx = np.random.randint(0, len(test_df))

        img_path = test_df.iloc[idx]['image_path']
        mask_path = test_df.iloc[idx]['mask_path']

        # Load original image
        image = cv2.imread(img_path)
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Load original mask
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:

                image_for_model = cv2.resize(image, model_input_size)
                img_input = image_for_model[np.newaxis, :, :, :] / 255.0

                prediction = model.predict(img_input, verbose=0)[0]
                pred_mask = (prediction > 0.5).astype(np.uint8) * 255

                display_size = (256, 256)

                image_display = cv2.resize(image, display_size)
                mask_display = cv2.resize(mask, display_size)
                pred_display = cv2.resize(pred_mask.squeeze(), display_size)

                # Plot results
                axes[i, 0].imshow(image_display)
                axes[i, 0].set_title(f'Original Image {i+1}')
                axes[i, 0].axis('off')

                axes[i, 1].imshow(mask_display, cmap='gray')
                axes[i, 1].set_title(f'Ground Truth {i+1}')
                axes[i, 1].axis('off')

                axes[i, 2].imshow(pred_display, cmap='gray')
                axes[i, 2].set_title(f'Prediction {i+1}')
                axes[i, 2].axis('off')

            else:
                print(f"Could not load mask: {mask_path}")
        else:
            print(f"Could not load image: {img_path}")

    plt.tight_layout()
    plt.show()

visualize_predictions(model, test_df, num_samples=6)

visualize_predictions(model, test_df, num_samples=6)

"""## 10. Save Model"""

model.save('brain_tumor_segmentation_unet.h5')
print("Model saved as 'brain_tumor_segmentation_unet.h5'")

