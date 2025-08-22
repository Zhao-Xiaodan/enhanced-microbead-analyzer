#!/usr/bin/env python
"""
Enhanced Streamlit Web App for Microbead Density Prediction
Deployed on Hugging Face Spaces with Intelligent Hybrid Analysis
"""

import streamlit as st
import os
import tempfile
import zipfile
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import io
import time
from pathlib import Path
import shutil
import re
from skimage.feature import blob_dog

# Page config
st.set_page_config(
    page_title="Enhanced Microbead Analyzer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================== UTILITY FUNCTIONS ==================

try:
    from natsort import natsorted
    NATSORT_AVAILABLE = True
except ImportError:
    NATSORT_AVAILABLE = False

def natural_sort_key(s):
    """Create a key for natural sorting"""
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split('([0-9]+)', str(s))]

def natural_sort(items, key_func=None):
    """Perform natural sorting on a list of items"""
    if NATSORT_AVAILABLE:
        if key_func:
            keys = [key_func(item) for item in items]
            return [items[i] for i in natsorted(range(len(items)), key=lambda i: keys[i])]
        else:
            return natsorted(items)
    else:
        if key_func:
            return sorted(items, key=lambda x: natural_sort_key(key_func(x)))
        else:
            return sorted(items, key=natural_sort_key)

def get_center_sampling_positions(grid_rows, grid_cols, sample_rows, sample_cols):
    """Get center sampling positions for grid"""
    start_row = (grid_rows - sample_rows) // 2
    start_col = (grid_cols - sample_cols) // 2
    positions = []
    for row in range(start_row, start_row + sample_rows):
        for col in range(start_col, start_col + sample_cols):
            if row < grid_rows and col < grid_cols:
                positions.append((row, col))
    return positions

def create_sampled_crops(image, grid_rows=4, grid_cols=8, sample_rows=3, sample_cols=4, crop_size=512):
    """Create sampled crops from image"""
    img_array = np.array(image)
    height, width = img_array.shape
    crops = []
    positions = []
    sample_positions = get_center_sampling_positions(grid_rows, grid_cols, sample_rows, sample_cols)
    for row, col in sample_positions:
        x = col * (width // grid_cols)
        y = row * (height // grid_rows)
        x_end = min(x + crop_size, width)
        y_end = min(y + crop_size, height)
        if x_end - x >= crop_size and y_end - y >= crop_size:
            crop = img_array[y:y_end, x:x_end]
            if np.mean(crop) > 10:
                crops.append(Image.fromarray(crop, mode='L'))
                positions.append({'row': row, 'col': col, 'x': x, 'y': y, 'width': crop_size, 'height': crop_size})
    return crops, positions

# ================== CNN MODEL ==================

class EnhancedDensityRegressionCNN(nn.Module):
    def __init__(self, filters=[64, 128, 256], input_size=512):
        super(EnhancedDensityRegressionCNN, self).__init__()
        self.filters = filters
        self.input_size = input_size

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, filters[0], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(filters[0]),
            nn.ReLU(inplace=True),
            nn.Conv2d(filters[0], filters[0], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(filters[0]),
            nn.ReLU(inplace=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(filters[0], filters[1], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(filters[1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(filters[1], filters[1], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(filters[1]),
            nn.ReLU(inplace=True)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(filters[1], filters[2], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(filters[2]),
            nn.ReLU(inplace=True),
            nn.Conv2d(filters[2], filters[2], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(filters[2]),
            nn.ReLU(inplace=True)
        )

        self.pool = nn.MaxPool2d(2, 2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((8, 8))

        self.fc_layers = nn.Sequential(
            nn.Linear(filters[2] * 64, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.pool(self.conv1(x))
        x = self.pool(self.conv2(x))
        x = self.pool(self.conv3(x))
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

# ================== BLOB DOG DETECTION ==================

def parse_radius_rules(radius_rules_str):
    """Parse radius rules string into list of tuples"""
    if not radius_rules_str:
        return []
    rules = []
    for rule in radius_rules_str.split(','):
        rule = rule.strip()
        if ':' not in rule:
            continue
        range_part, count_part = rule.split(':')
        count_value = int(count_part)
        if '+' in range_part:
            min_radius = float(range_part.replace('+', ''))
            max_radius = None
            rules.append((min_radius, max_radius, count_value))
        elif '-' in range_part:
            min_str, max_str = range_part.split('-')
            min_radius = float(min_str)
            max_radius = float(max_str)
            rules.append((min_radius, max_radius, count_value))
        else:
            radius_value = float(range_part)
            rules.append((radius_value, radius_value, count_value))
    rules.sort(key=lambda x: x[0])
    return rules

def get_bead_count_multi_level(radius, radius_rules, default_count=1):
    """Get bead count based on multi-level radius rules"""
    for min_radius, max_radius, count_value in radius_rules:
        if max_radius is None:
            if radius >= min_radius:
                return count_value
        else:
            if min_radius <= radius <= max_radius:
                return count_value
    return default_count

def get_color_for_bead_count(bead_count, max_count=7):
    """Get color for visualization based on bead count"""
    if bead_count == 1:
        return (0, 255, 255)  # Yellow for single beads
    elif bead_count == 3:
        return (0, 165, 255)  # Orange for medium clusters (3-5 radius)
    elif bead_count >= max_count:
        return (0, 0, 255)    # Red for large clusters (5+ radius)
    else:
        return (0, 255, 0)    # Green for other counts

def blob_dog_density_prediction_full_image(image, crop_info, sigma_value=8, threshold_value=0.02,
                                         radius_rules=None, um_per_pixel=1.5, enable_circle_labeling=False,
                                         enable_label_radius=True):
    """Enhanced blob detection with minimal circle outlines"""
    try:
        # Convert PIL to OpenCV format
        img_array = np.array(image)
        if len(img_array.shape) == 3:
            img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)

        height, width = img.shape[:2]

        # Process with inversion
        inverted_img = cv2.bitwise_not(img)
        blurred_img_invert = cv2.GaussianBlur(cv2.cvtColor(inverted_img, cv2.COLOR_BGR2GRAY), (5, 5), 3)

        # Enhanced blob detection
        blobs_dog_invert = blob_dog(blurred_img_invert, max_sigma=sigma_value, threshold=threshold_value)

        # Create labeled image
        labeled_image = None
        if enable_circle_labeling:
            labeled_image = img.copy()

        # Parse radius rules
        if radius_rules is None:
            radius_rules = parse_radius_rules("3-5:3,5+:7")

        # Analyze each crop region
        results = []
        for position in crop_info:
            x, y = position['x'], position['y']
            crop_size = position.get('width', 512)

            # Calculate physical area
            crop_width_um = crop_size * um_per_pixel
            crop_height_um = crop_size * um_per_pixel
            area_mm2 = (crop_width_um * crop_height_um) / 1000000

            # Find blobs within crop region
            total_bead_count = 0
            crop_blobs = []

            for blob in blobs_dog_invert:
                blob_y, blob_x, r = blob
                if x <= blob_x <= x + crop_size and y <= blob_y <= y + crop_size:
                    bead_count = get_bead_count_multi_level(r, radius_rules, default_count=1)
                    total_bead_count += bead_count
                    crop_blobs.append((blob_x, blob_y, r, bead_count))

            # Enhanced drawing with minimal interference
            if enable_circle_labeling and labeled_image is not None:
                # Draw crop boundary
                cv2.rectangle(labeled_image, (int(x), int(y)),
                            (int(x + crop_size), int(y + crop_size)), (255, 255, 255), 2)

                # Add crop label
                crop_label = f"r{position['row']}c{position['col']}"
                label_pos = (int(x + 5), int(y + 20))
                cv2.putText(labeled_image, crop_label, label_pos,
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.putText(labeled_image, crop_label, label_pos,
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

                # Draw blobs with minimal circle outlines
                for blob_x, blob_y, r, bead_count in crop_blobs:
                    color = get_color_for_bead_count(bead_count, max_count=7)

                    # Ultra-thin circles for all beads
                    circle_thickness = 1
                    cv2.circle(labeled_image, (int(blob_x), int(blob_y)), int(r), color, circle_thickness)

                    # Minimal radius labeling
                    if enable_label_radius:
                        label_x = int(blob_x + r + 5)
                        label_y = int(blob_y - r - 3)

                        # Keep labels within bounds
                        label_x = max(5, min(label_x, width - 60))
                        label_y = max(15, min(label_y, height - 5))

                        # Label format: radius(count)
                        label_text = f'{r:.1f}({bead_count})'

                        # Direct text with minimal outline
                        cv2.putText(labeled_image, label_text, (label_x, label_y),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
                        cv2.putText(labeled_image, label_text, (label_x, label_y),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

                    # Simple count labels for clusters
                    elif bead_count > 1:
                        text_pos = (int(blob_x-6), int(blob_y+2))
                        cv2.putText(labeled_image, str(bead_count), text_pos,
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
                        cv2.putText(labeled_image, str(bead_count), text_pos,
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

            # Calculate density
            density = total_bead_count / area_mm2

            results.append({
                'row': position['row'],
                'col': position['col'],
                'x': x,
                'y': y,
                'density': density,
                'bead_count': total_bead_count,
                'area_mm2': area_mm2,
                'blob_count': len(crop_blobs)
            })

        # Convert back to PIL
        if labeled_image is not None:
            labeled_image_rgb = cv2.cvtColor(labeled_image, cv2.COLOR_BGR2RGB)
            labeled_image = Image.fromarray(labeled_image_rgb)

        return results, labeled_image

    except Exception as e:
        st.error(f"Error in blob DoG detection: {str(e)}")
        return [], None

# ================== MODEL MANAGEMENT ==================

def detect_model_architecture(model_path):
    """Detect CNN model architecture from file"""
    try:
        state_dict = torch.load(model_path, map_location='cpu')
        conv1_filters = state_dict['conv1.0.weight'].shape[0]
        conv2_filters = state_dict['conv2.0.weight'].shape[0]
        conv3_filters = state_dict['conv3.0.weight'].shape[0]
        return [conv1_filters, conv2_filters, conv3_filters], 512
    except:
        return [64, 128, 256], 512

@st.cache_resource
def get_available_models():
    """Get available models with hybrid as default"""
    # Start with hybrid and blob DoG as primary options
    available_models = {
        "🧠 Intelligent Hybrid Analysis [CNN + Blob DoG] 🔥": "HYBRID",
        "🔬 Enhanced Blob DoG [σ=8, Rules: 3-5:3,5+:7, Circle Outlines]": "BLOB_DOG"
    }

    # Add CNN models from directories
    model_directories = [
        "./models/",
        "./",
        "/app/models/",
        os.getenv('MODEL_PATH', './models/')
    ]

    for model_dir in model_directories:
        if os.path.exists(model_dir):
            for file in os.listdir(model_dir):
                if file.endswith('.pth') and ('model' in file.lower() or 'best' in file.lower()):
                    full_path = os.path.join(model_dir, file)
                    try:
                        filters, _ = detect_model_architecture(full_path)
                        filter_str = f"[{','.join(map(str, filters))}]"
                    except:
                        filter_str = "[Unknown]"

                    base_name = file.replace('.pth', '').replace('_', ' ').title()
                    if 'best' in file.lower():
                        display_name = f"🏆 CNN-{base_name} {filter_str}"
                    else:
                        display_name = f"🤖 CNN-{base_name} {filter_str}"
                    available_models[display_name] = full_path

    return available_models

@st.cache_resource
def load_model(model_path):
    """Load CNN model or return None for special methods"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if model_path == "BLOB_DOG":
        return None, device, {"method": "Enhanced Blob DoG with Circle Outlines"}
    
    if model_path == "HYBRID":
        # For hybrid, find the first available CNN model
        available_models = get_available_models()
        cnn_models = {k: v for k, v in available_models.items() if v not in ["BLOB_DOG", "HYBRID"]}
        
        if not cnn_models:
            st.error("🚫 No CNN models found for hybrid analysis!")
            return None, device, None
        
        # Load the first available CNN model
        first_cnn_path = list(cnn_models.values())[0]
        first_cnn_name = list(cnn_models.keys())[0]
        
        # Recursive call to load the actual CNN model
        model, device, arch_info = load_model(first_cnn_path)
        if model is not None and arch_info is not None:
            arch_info["method"] = f"Intelligent Hybrid Analysis (CNN: {first_cnn_name})"
            arch_info["hybrid"] = True
            arch_info["cnn_model_path"] = first_cnn_path
        
        return model, device, arch_info

    # Standard CNN model loading
    if not os.path.exists(model_path):
        st.error(f"Model file not found: {model_path}")
        return None, device, None

    try:
        filters, input_size = detect_model_architecture(model_path)
        model = EnhancedDensityRegressionCNN(filters=filters, input_size=input_size)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()

        architecture_info = {
            'filters': filters,
            'input_size': input_size,
            'total_params': sum(p.numel() for p in model.parameters()),
            'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad)
        }
        return model, device, architecture_info
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, device, None

# ================== PREPROCESSING ==================

def polynomial_background_removal(image, degree=2, exclude_edges=True):
    """Polynomial background removal"""
    if isinstance(image, Image.Image):
        img = np.array(image).astype(np.float64)
    else:
        img = image.astype(np.float64)

    if img.max() > 1.0:
        img = img / 255.0

    h, w = img.shape
    x_norm = np.linspace(-1, 1, w)
    y_norm = np.linspace(-1, 1, h)
    X, Y = np.meshgrid(x_norm, y_norm)

    terms = []
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            if i + j <= degree:
                terms.append((X**i) * (Y**j))

    if exclude_edges:
        edge_size = min(h, w) // 20
        mask = np.ones((h, w), dtype=bool)
        mask[:edge_size, :] = False
        mask[-edge_size:, :] = False
        mask[:, :edge_size] = False
        mask[:, -edge_size:] = False

        fit_data = [term[mask].flatten() for term in terms]
        z_fit = img[mask].flatten()
    else:
        fit_data = [term.flatten() for term in terms]
        z_fit = img.flatten()

    A = np.column_stack(fit_data)

    try:
        coeffs, _, _, _ = np.linalg.lstsq(A, z_fit, rcond=None)
        poly_surface = sum(coeff * term for coeff, term in zip(coeffs, terms))
        corrected = img - poly_surface
        corrected = corrected - np.mean(corrected) + np.mean(img)
        return corrected
    except np.linalg.LinAlgError:
        return img

def apply_clahe_enhancement(corrected_image):
    """Apply CLAHE enhancement"""
    if corrected_image.max() <= 1.0:
        img_uint8 = (corrected_image * 255).astype(np.uint8)
    else:
        img_uint8 = corrected_image.astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img_uint8)
    return enhanced.astype(np.float32) / 255.0

def preprocess_image(image):
    """Full preprocessing pipeline"""
    original = np.array(image).astype(np.float64) / 255.0
    poly_corrected = polynomial_background_removal(original, degree=2)
    final_result = apply_clahe_enhancement(poly_corrected)
    final_uint8 = (final_result * 255).astype(np.uint8)
    return Image.fromarray(final_uint8, mode='L')

def predict_density(model, image, device):
    """Predict density for a single crop"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        prediction = model(image_tensor)

    return prediction.item()

# ================== VISUALIZATION ==================

def create_density_boxplots(results_df, method_name="Analysis"):
    """Create enhanced boxplots with natural sorting"""
    plt.style.use('default')

    positive_densities = results_df[results_df['density'] > 0]
    if len(positive_densities) == 0:
        st.warning("No positive density values found for plotting")
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Prepare data with natural sorting
    image_names = natural_sort(results_df['image_name'].unique())
    density_data = []
    labels = []

    for img_name in image_names:
        img_densities = results_df[results_df['image_name'] == img_name]['density'].values
        density_data.append(img_densities)
        short_name = img_name[:15] + "..." if len(img_name) > 18 else img_name
        labels.append(short_name)

    # Linear scale boxplot
    box1 = ax1.boxplot(density_data, labels=labels, patch_artist=True,
                       showmeans=True, meanline=True)
    ax1.set_title(f'{method_name} - Density Distribution (Linear Scale)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Image', fontweight='bold')
    ax1.set_ylabel('Density (beads/mm²)', fontweight='bold')
    ax1.grid(True, alpha=0.3)

    colors = plt.cm.Set3(np.linspace(0, 1, len(box1['boxes'])))
    for patch, color in zip(box1['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax1.tick_params(axis='x', rotation=45)

    # Log scale boxplot
    log_density_data = []
    log_labels = []

    for img_name in image_names:
        img_densities = positive_densities[positive_densities['image_name'] == img_name]['density'].values
        if len(img_densities) > 0:
            log_density_data.append(img_densities)
            short_name = img_name[:15] + "..." if len(img_name) > 18 else img_name
            log_labels.append(short_name)

    if log_density_data:
        box2 = ax2.boxplot(log_density_data, labels=log_labels, patch_artist=True,
                           showmeans=True, meanline=True)
        ax2.set_title(f'{method_name} - Density Distribution (Log Scale)', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Image', fontweight='bold')
        ax2.set_ylabel('Density (beads/mm²) - Log Scale', fontweight='bold')
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)

        colors = plt.cm.Set3(np.linspace(0, 1, len(box2['boxes'])))
        for patch, color in zip(box2['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax2.tick_params(axis='x', rotation=45)
    else:
        ax2.text(0.5, 0.5, 'No positive density values\nfor log scale',
                ha='center', va='center', transform=ax2.transAxes, fontsize=12)
        ax2.set_title(f'{method_name} - Log Scale (No Data)', fontsize=14, fontweight='bold')

    plt.tight_layout()
    return fig

def create_density_heatmap(results_df, method_name="Analysis"):
    """Create enhanced density heatmaps"""
    plt.style.use('default')

    image_names = natural_sort(results_df['image_name'].unique())
    if len(image_names) == 0:
        return None

    max_rows = results_df['row'].max() + 1
    max_cols = results_df['col'].max() + 1

    # Create subplots based on number of images
    cols_per_row = min(3, len(image_names))
    rows_needed = (len(image_names) + cols_per_row - 1) // cols_per_row
    
    fig, axes = plt.subplots(rows_needed, cols_per_row, figsize=(5*cols_per_row, 5*rows_needed))
    
    # Handle single subplot case
    if len(image_names) == 1:
        axes = [axes] if rows_needed == 1 else [[axes]]
    elif rows_needed == 1:
        axes = [axes]

    # Flatten axes for easier indexing
    axes_flat = []
    if rows_needed == 1:
        axes_flat = axes if isinstance(axes, list) else [axes]
    else:
        for row in axes:
            if isinstance(row, list):
                axes_flat.extend(row)
            else:
                axes_flat.append(row)

    for idx, img_name in enumerate(image_names):
        img_data = results_df[results_df['image_name'] == img_name]

        density_matrix = np.full((max_rows, max_cols), np.nan)

        for _, row in img_data.iterrows():
            density_matrix[row['row'], row['col']] = row['density']

        ax = axes_flat[idx]
        im = ax.imshow(density_matrix, cmap='viridis', aspect='auto')
        plt.colorbar(im, ax=ax, label='Density (beads/mm²)')

        short_name = img_name[:20] + "..." if len(img_name) > 23 else img_name
        ax.set_title(f'{short_name}', fontweight='bold')
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')

        ax.set_xticks(range(max_cols))
        ax.set_yticks(range(max_rows))
        ax.grid(True, alpha=0.3)

        # Add density values as text
        for i in range(max_rows):
            for j in range(max_cols):
                if not np.isnan(density_matrix[i, j]):
                    text_color = 'white' if density_matrix[i, j] > np.nanmean(density_matrix) else 'black'
                    ax.text(j, i, f'{density_matrix[i, j]:.1f}',
                           ha='center', va='center', color=text_color, fontweight='bold')

    # Hide extra subplots
    for idx in range(len(image_names), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.suptitle(f'{method_name} - Density Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    return fig

# ================== PROCESSING FUNCTIONS ==================

def process_images_hybrid(uploaded_files, model, device, progress_bar, status_text,
                         grid_rows, grid_cols, sample_rows, sample_cols,
                         selected_model_name, hybrid_threshold=800):
    """
    Intelligent Hybrid Analysis: CNN first, then Blob DoG for low-density regions
    """
    all_results = []
    all_labeled_images = []
    analysis_log = []

    for i, uploaded_file in enumerate(uploaded_files):
        status_text.text(f"🧠 Hybrid Analysis: {uploaded_file.name}...")
        progress_bar.progress((i + 1) / len(uploaded_files))

        try:
            image = Image.open(uploaded_file).convert('L')

            # Step 1: CNN Analysis
            processed_image = preprocess_image(image)
            crops, positions = create_sampled_crops(processed_image, grid_rows, grid_cols, sample_rows, sample_cols)

            cnn_predictions = []
            for crop in crops:
                density = predict_density(model, crop, device)
                cnn_predictions.append(density)

            # Calculate mean CNN density for this image
            mean_cnn_density = np.mean(cnn_predictions)

            # Step 2: Decision Logic
            use_blob_for_visualization = mean_cnn_density < hybrid_threshold

            decision_text = 'Blob DoG' if use_blob_for_visualization else 'CNN'

            log_entry = {
                'image_name': uploaded_file.name,
                'mean_cnn_density': mean_cnn_density,
                'threshold': hybrid_threshold,
                'decision': decision_text,
                'reason': f"Mean density {mean_cnn_density:.1f} {'<' if use_blob_for_visualization else '>='} {hybrid_threshold}"
            }
            analysis_log.append(log_entry)

            # Step 3: Store CNN results (always recorded)
            for position, density in zip(positions, cnn_predictions):
                all_results.append({
                    'image_name': uploaded_file.name,
                    'row': position['row'],
                    'col': position['col'],
                    'density_cnn': density,
                    'density_blob': None,
                    'density_final': None,
                    'x': position['x'],
                    'y': position['y'],
                    'analysis_method': 'CNN',
                    'hybrid_decision': log_entry['decision'],
                    'model_used': selected_model_name
                })

            # Step 4: Blob DoG analysis if needed
            if use_blob_for_visualization:
                status_text.text(f"🔬 Blob DoG refinement: {uploaded_file.name}...")

                # Prepare crop positions for blob analysis
                sample_positions = get_center_sampling_positions(grid_rows, grid_cols, sample_rows, sample_cols)
                height, width = np.array(image).shape
                crop_positions = []

                for row, col in sample_positions:
                    x = col * (width // grid_cols)
                    y = row * (height // grid_rows)
                    crop_size = 512
                    crop_positions.append({
                        'row': row, 'col': col, 'x': x, 'y': y,
                        'width': crop_size, 'height': crop_size
                    })

                # Enhanced blob detection parameters
                radius_rules = parse_radius_rules("3-5:3,5+:7")
                blob_results, labeled_image = blob_dog_density_prediction_full_image(
                    image, crop_positions,
                    sigma_value=8,
                    threshold_value=0.02,
                    radius_rules=radius_rules,
                    um_per_pixel=1.5,
                    enable_circle_labeling=True,
                    enable_label_radius=True
                )

                # Store labeled image
                if labeled_image:
                    all_labeled_images.append({
                        'image_name': uploaded_file.name,
                        'labeled_image': labeled_image,
                        'analysis_method': 'Hybrid (Blob DoG)'
                    })

                # Update results with blob data
                blob_dict = {(result['row'], result['col']): result for result in blob_results}

                for i, result in enumerate(all_results):
                    if result['image_name'] == uploaded_file.name:
                        key = (result['row'], result['col'])
                        if key in blob_dict:
                            blob_data = blob_dict[key]
                            all_results[i]['density_blob'] = blob_data['density']
                            all_results[i]['density_final'] = blob_data['density']
                            all_results[i]['bead_count'] = blob_data['bead_count']
                            all_results[i]['blob_count'] = blob_data['blob_count']
                        else:
                            all_results[i]['density_final'] = result['density_cnn']
            else:
                # Use CNN results for final density
                for i, result in enumerate(all_results):
                    if result['image_name'] == uploaded_file.name:
                        all_results[i]['density_final'] = result['density_cnn']

        except Exception as e:
            st.error(f"Error in hybrid analysis for {uploaded_file.name}: {str(e)}")

    return pd.DataFrame(all_results), all_labeled_images, analysis_log

def process_images_batch(uploaded_files, model, device, progress_bar, status_text,
                        grid_rows, grid_cols, sample_rows, sample_cols,
                        selected_model_name, is_blob_dog=False, is_hybrid=False,
                        hybrid_threshold=800):
    """Process batch of uploaded images with method selection"""

    if is_hybrid:
        return process_images_hybrid(uploaded_files, model, device, progress_bar, status_text,
                                   grid_rows, grid_cols, sample_rows, sample_cols,
                                   selected_model_name, hybrid_threshold)

    all_results = []
    all_labeled_images = []

    for i, uploaded_file in enumerate(uploaded_files):
        status_text.text(f"Processing {uploaded_file.name}...")
        progress_bar.progress((i + 1) / len(uploaded_files))

        try:
            image = Image.open(uploaded_file).convert('L')

            if is_blob_dog:
                sample_positions = get_center_sampling_positions(grid_rows, grid_cols, sample_rows, sample_cols)
                height, width = np.array(image).shape
                crop_positions = []

                for row, col in sample_positions:
                    x = col * (width // grid_cols)
                    y = row * (height // grid_rows)
                    crop_size = 512
                    crop_positions.append({
                        'row': row, 'col': col, 'x': x, 'y': y,
                        'width': crop_size, 'height': crop_size
                    })

                # Updated radius rules and parameters
                radius_rules = parse_radius_rules("3-5:3,5+:7")
                blob_results, labeled_image = blob_dog_density_prediction_full_image(
                    image, crop_positions,
                    sigma_value=8,
                    threshold_value=0.02,
                    radius_rules=radius_rules,
                    um_per_pixel=1.5,
                    enable_circle_labeling=True,
                    enable_label_radius=True
                )

                if labeled_image:
                    all_labeled_images.append({
                        'image_name': uploaded_file.name,
                        'labeled_image': labeled_image
                    })

                for result in blob_results:
                    all_results.append({
                        'image_name': uploaded_file.name,
                        'row': result['row'],
                        'col': result['col'],
                        'density': result['density'],
                        'x': result['x'],
                        'y': result['y'],
                        'bead_count': result['bead_count'],
                        'blob_count': result['blob_count'],
                        'model_used': selected_model_name
                    })

            else:
                processed_image = preprocess_image(image)
                crops, positions = create_sampled_crops(processed_image, grid_rows, grid_cols, sample_rows, sample_cols)

                predictions = []
                for crop in crops:
                    density = predict_density(model, crop, device)
                    predictions.append(density)

                for position, density in zip(positions, predictions):
                    all_results.append({
                        'image_name': uploaded_file.name,
                        'row': position['row'],
                        'col': position['col'],
                        'density': density,
                        'x': position['x'],
                        'y': position['y'],
                        'model_used': selected_model_name
                    })

        except Exception as e:
            st.error(f"Error processing {uploaded_file.name}: {str(e)}")

    return pd.DataFrame(all_results), all_labeled_images, []

# ================== DOWNLOAD AND REPORTING ==================

def create_download_package(results_df, labeled_images, method_name, is_blob_dog, summary_stats,
                          analysis_log=None, is_hybrid=False):
    """Create complete download package"""
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Results and summary
        csv_buffer = io.StringIO()
        results_df.to_csv(csv_buffer, index=False)
        zip_file.writestr(f"enhanced_results_{method_name.lower().replace(' ', '_')}.csv",
                         csv_buffer.getvalue())

        summary_buffer = io.StringIO()
        summary_stats.to_csv(summary_buffer, index=False)
        zip_file.writestr(f"enhanced_summary_{method_name.lower().replace(' ', '_')}.csv",
                         summary_buffer.getvalue())

        # Hybrid analysis log
        if is_hybrid and analysis_log:
            log_df = pd.DataFrame(analysis_log)
            log_buffer = io.StringIO()
            log_df.to_csv(log_buffer, index=False)
            zip_file.writestr(f"hybrid_analysis_log.csv", log_buffer.getvalue())

        # Enhanced labeled images with circle outlines
        if (is_blob_dog or is_hybrid) and labeled_images:
            for img_data in labeled_images:
                img_name = img_data['image_name']
                labeled_img = img_data['labeled_image']

                img_buffer = io.BytesIO()
                labeled_img.save(img_buffer, format='PNG')
                img_buffer.seek(0)

                base_name = os.path.splitext(img_name)[0]
                zip_file.writestr(f"circle_outline_labeled_images/{base_name}_circle_outlines.png",
                                img_buffer.getvalue())

        # Enhanced visualizations
        if is_hybrid and 'density_final' in results_df.columns:
            viz_df = results_df.copy()
            viz_df['density'] = viz_df['density_final']
        else:
            viz_df = results_df

        boxplot_fig = create_density_boxplots(viz_df, method_name)
        if boxplot_fig:
            plot_buffer = io.BytesIO()
            boxplot_fig.savefig(plot_buffer, format='png', dpi=300, bbox_inches='tight')
            plot_buffer.seek(0)
            zip_file.writestr(f"enhanced_visualizations/{method_name.lower().replace(' ', '_')}_enhanced_boxplots.png",
                            plot_buffer.getvalue())

        heatmap_fig = create_density_heatmap(viz_df, method_name)
        if heatmap_fig:
            heatmap_buffer = io.BytesIO()
            heatmap_fig.savefig(heatmap_buffer, format='png', dpi=300, bbox_inches='tight')
            heatmap_buffer.seek(0)
            zip_file.writestr(f"enhanced_visualizations/{method_name.lower().replace(' ', '_')}_enhanced_heatmaps.png",
                            heatmap_buffer.getvalue())

        # CNN vs Blob DoG comparison plot for hybrid analysis
        if is_hybrid and 'density_cnn' in results_df.columns and 'density_blob' in results_df.columns:
            comparison_data = []
            for _, row in results_df.iterrows():
                if pd.notna(row['density_blob']):
                    comparison_data.append({
                        'image': row['image_name'],
                        'CNN': row['density_cnn'],
                        'Blob_DoG': row['density_blob']
                    })

            if comparison_data:
                comp_df = pd.DataFrame(comparison_data)
                comparison_fig, ax = plt.subplots(1, 1, figsize=(10, 6))
                ax.scatter(comp_df['CNN'], comp_df['Blob_DoG'], alpha=0.6, s=50)

                # Add diagonal line
                min_val = min(comp_df['CNN'].min(), comp_df['Blob_DoG'].min())
                max_val = max(comp_df['CNN'].max(), comp_df['Blob_DoG'].max())
                ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.5, label='Equal Density')

                ax.set_xlabel('CNN Density (beads/mm²)')
                ax.set_ylabel('Blob DoG Density (beads/mm²)')
                ax.set_title('CNN vs Blob DoG Density Comparison (Low-Density Images)')
                ax.legend()
                ax.grid(True, alpha=0.3)

                comparison_buffer = io.BytesIO()
                comparison_fig.savefig(comparison_buffer, format='png', dpi=300, bbox_inches='tight')
                comparison_buffer.seek(0)
                zip_file.writestr(f"enhanced_visualizations/hybrid_cnn_vs_blob_comparison.png",
                                comparison_buffer.getvalue())
                plt.close(comparison_fig)

        # Enhanced analysis report
        report = f"""# Enhanced Microbead Density Analysis Report

## Analysis Details
- Method: {method_name}
- Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- Deployed on: Hugging Face Spaces

## 🔧 Enhanced Features
"""

        if is_hybrid:
            report += """
### 🧠 Intelligent Hybrid Analysis (CNN + Blob DoG)
- **Smart Decision Logic**: CNN first, then Blob DoG for low-density regions
- **Threshold**: 800 beads/mm² (configurable)
- **Dual Results**: Both CNN and Blob DoG results recorded in CSV
- **Visualization**: Uses optimal method results for plots
- **Efficiency**: Combines speed of CNN with accuracy of Blob DoG for sparse samples

#### Hybrid Workflow:
1. **CNN Analysis**: Fast initial density estimation for all regions
2. **Decision Point**: If mean density < 800 beads/mm², apply Blob DoG
3. **Blob DoG Refinement**: Enhanced detection for low-density regions
4. **Final Results**: Optimal method results used for visualization
5. **Complete Record**: Both methods' results stored in CSV for comparison

#### Benefits:
- ⚡ **Speed**: Fast CNN for high-density regions
- 🎯 **Accuracy**: Blob DoG precision for low-density regions
- 📊 **Comprehensive**: Both results available for analysis
- 🔍 **Intelligent**: Automatic method selection per image
"""
        elif is_blob_dog:
            report += """
### Enhanced Blob DoG Features
- ⭕ **Circle Outlines ONLY**: No solid fills for better bead visibility
- ✨ **Improved Detection**: Sigma = 8.0 (increased sensitivity)
- ✨ **Updated Radius Rules**: 3-5:3, 5+:7 (optimized counting)
- ✨ **Radius Labels**: Format 'radius(bead_count)' with minimal backgrounds
- ✨ **Crop Position Labels**: 'r0c0' format for grid reference
- ✨ **Better Readability**: Improved contrast and labeling
- 🛠 **Enhanced**: Consistent visualizations matching CNN style
- Threshold: 0.02 (optimized)
- Grid Coverage: Full analysis capability
"""
        else:
            report += """
### CNN Model Details
- Architecture: Deep Learning Convolutional Neural Network
- Preprocessing: Polynomial background removal + CLAHE enhancement
"""

        report += f"""
## Summary Statistics
- Images Processed: {len(results_df['image_name'].unique())}
- Total Regions Analyzed: {len(results_df)}
"""

        # Different stats for hybrid vs single method
        if is_hybrid and 'density_final' in results_df.columns:
            report += f"""- Average Final Density: {results_df['density_final'].mean():.2f} beads/mm²
- Standard Deviation: {results_df['density_final'].std():.2f} beads/mm²
- Min Density: {results_df['density_final'].min():.2f} beads/mm²
- Max Density: {results_df['density_final'].max():.2f} beads/mm²"""

            if analysis_log:
                cnn_decisions = sum(1 for log in analysis_log if log['decision'] == 'CNN')
                blob_decisions = sum(1 for log in analysis_log if log['decision'] == 'Blob DoG')
                report += f"""
- Images Analyzed with CNN: {cnn_decisions}
- Images Analyzed with Blob DoG: {blob_decisions}
- Hybrid Threshold: 800 beads/mm²"""
        else:
            report += f"""- Average Density: {results_df['density'].mean():.2f} beads/mm²
- Standard Deviation: {results_df['density'].std():.2f} beads/mm²
- Min Density: {results_df['density'].min():.2f} beads/mm²
- Max Density: {results_df['density'].max():.2f} beads/mm²"""

        if (is_blob_dog or is_hybrid) and 'bead_count' in results_df.columns:
            total_beads = results_df['bead_count'].sum()
            if not pd.isna(total_beads):
                report += f"\n- Total Estimated Beads: {int(total_beads):,}"

        report += f"""

## Files Included
- enhanced_results_{method_name.lower().replace(' ', '_')}.csv: Complete analysis results
- enhanced_summary_{method_name.lower().replace(' ', '_')}.csv: Summary statistics by image
- enhanced_visualizations/: Boxplots and heatmaps"""

        if is_hybrid:
            report += "\n- hybrid_analysis_log.csv: Decision log for each image"
            report += "\n- enhanced_visualizations/hybrid_cnn_vs_blob_comparison.png: CNN vs Blob DoG comparison plot"

        if (is_blob_dog or is_hybrid) and labeled_images:
            report += "\n- circle_outline_labeled_images/: Circle outline detection images"

        report += f"""
- analysis_report.md: This report

Generated by Enhanced Microbead Density Analyzer - Hugging Face Spaces (Hybrid Intelligence)
"""

        zip_file.writestr("analysis_report.md", report)

    zip_buffer.seek(0)
    return zip_buffer

# ================== MAIN APPLICATION ==================

def main():
    st.title("🔬 Enhanced Microbead Density Analyzer")
    st.markdown("### NUS Research Tool - Intelligent Hybrid Analysis")
    st.markdown("**🚀 Deployed on Hugging Face Spaces** | Enhanced with Hybrid Intelligence")

    # Sidebar
    st.sidebar.markdown("### 🎯 Enhanced Method Selection")

    available_models = get_available_models()

    if available_models:
        # Default to hybrid method (index 0)
        selected_model_name = st.sidebar.selectbox(
            "Choose Analysis Method:",
            list(available_models.keys()),
            index=0,
            help="🧠 Hybrid combines CNN speed with Blob DoG accuracy!"
        )

        selected_model_path = available_models[selected_model_name]
        is_blob_dog = selected_model_path == "BLOB_DOG"
        is_hybrid = selected_model_path == "HYBRID"

        # Method information
        if is_hybrid:
            method_info = f"""**Selected Method:**
🧠 Intelligent Hybrid Analysis (Default)

**🔥 Hybrid Features:**
• ⚡ **CNN First**: Fast initial analysis
• 🎯 **Smart Switch**: Blob DoG for density < 800
• 📊 **Dual Recording**: Both results in CSV
• 🔍 **Auto-Decision**: Per-image method selection
• ⭕ **Circle Outlines**: For low-density regions
• 📈 **Optimal Plots**: Best method for visualization"""

            # Hybrid threshold setting
            st.sidebar.markdown("### ⚙️ Hybrid Settings")
            hybrid_threshold = st.sidebar.number_input(
                "CNN→Blob DoG Threshold (beads/mm²)",
                min_value=100,
                max_value=2000,
                value=800,
                step=50,
                help="Switch to Blob DoG when mean CNN density is below this value"
            )

        elif is_blob_dog:
            method_info = f"""**Selected Method:**
🔬 Enhanced Blob DoG Detection

**🔧 Enhanced Features:**
• ⭕ Circle outlines ONLY (no solid fills)
• ✨ Sigma = 8 (improved detection sensitivity)
• ✨ Radius Rules: 3-5:3, 5+:7
• ✨ Radius labels: format 'radius(count)'
• ✨ Minimal interference design
• 🛠 Enhanced: Consistent with CNN visualizations"""
            hybrid_threshold = 800  # Default, not used
        else:
            method_info = f"""**Selected Method:**
{selected_model_name}

**Path:** `{os.path.basename(selected_model_path)}`
**Type:** Deep Learning CNN"""
            hybrid_threshold = 800  # Default, not used

        st.sidebar.info(method_info)

        if st.sidebar.button("🔄 Refresh Method List"):
            get_available_models.clear()
            st.rerun()
    else:
        st.sidebar.error("❌ No methods found!")
        return

    # Load model
    model, device, architecture_info = load_model(selected_model_path)
    if model is None and not (is_blob_dog or is_hybrid):
        return

    # Model status
    if is_blob_dog:
        st.sidebar.success("✅ **Enhanced Blob DoG Ready**\n🔬 Computer Vision Method\n⭕ Circle Outline Detection")
    elif is_hybrid:
        st.sidebar.success("✅ **Intelligent Hybrid Ready**\n🧠 CNN + Blob DoG\n🎯 Automatic Method Selection")
    else:
        status_text = f"✅ **Model Loaded**\n📱 Device: {device}"
        if architecture_info:
            filters_str = f"[{','.join(map(str, architecture_info['filters']))}]"
            params_str = f"{architecture_info['total_params']:,}"
            status_text += f"\n🗃️ Architecture: {filters_str}\n🔢 Parameters: {params_str}"
        st.sidebar.success(status_text)

    # Configuration
    st.sidebar.subheader("🎯 Sampling Settings")
    grid_rows = st.sidebar.slider("Total Grid Rows", 2, 4, 4)
    grid_cols = st.sidebar.slider("Total Grid Columns", 4, 8, 8)
    sample_rows = st.sidebar.slider("Sample Rows (center)", 1, grid_rows, grid_rows)
    sample_cols = st.sidebar.slider("Sample Columns (center)", 1, grid_cols, grid_cols)

    # Show sampling info
    total_possible = grid_rows * grid_cols
    total_sampled = sample_rows * sample_cols
    sampling_ratio = (total_sampled / total_possible) * 100

    st.sidebar.info(f"""
    **Sampling Info:**
    - Total grid: {grid_rows}×{grid_cols} = {total_possible} crops
    - Sampling: {sample_rows}×{sample_cols} = {total_sampled} crops
    - Ratio: {sampling_ratio:.1f}% of full grid
    """)

    # Main interface
    tab1, tab2 = st.tabs(["📤 Upload & Process", "📊 Enhanced Results"])

    with tab1:
        st.subheader("Upload Images for Analysis")

        uploaded_files = st.file_uploader(
            "Choose images to analyze",
            type=['png', 'jpg', 'jpeg', 'tif', 'tiff'],
            accept_multiple_files=True,
            help="Upload multiple microscopy images (PNG, JPG, TIF formats)"
        )

        if uploaded_files:
            st.success(f"📁 {len(uploaded_files)} files uploaded")

            # Show sampling strategy
            if is_hybrid:
                st.info(f"""
                **🧠 Hybrid Strategy:** Intelligent analysis combining CNN and Blob DoG
                - **Step 1**: CNN analysis for all {sample_rows}×{sample_cols} regions
                - **Step 2**: If mean density < {hybrid_threshold}, apply Blob DoG refinement
                - **Benefits**: Speed + Accuracy for all density ranges
                - **Model**: {selected_model_name}
                """)
            elif is_blob_dog:
                st.info(f"""
                **🔬 Enhanced Blob DoG Strategy:** Computer vision with circle outlines
                - Analyzing {sample_rows}×{sample_cols} regions with σ=8, rules: 3-5:3, 5+:7
                - Circle outlines for better bead visibility
                - Radius and count labeling for detailed analysis
                """)
            else:
                st.info(f"""
                **🎯 CNN Strategy:** Deep learning analysis of center {sample_rows}×{sample_cols} regions
                - Sampling ratio: {sampling_ratio:.1f}% of full grid
                - Model: {selected_model_name}
                """)

            # Processing button
            button_text = "🧠 Start Intelligent Hybrid Analysis" if is_hybrid else "🚀 Start Enhanced Analysis"

            if st.button(button_text, type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()

                start_time = time.time()

                if is_hybrid:
                    results_df, labeled_images, analysis_log = process_images_batch(
                        uploaded_files, model, device, progress_bar, status_text,
                        grid_rows, grid_cols, sample_rows, sample_cols,
                        selected_model_name, is_blob_dog=False, is_hybrid=True,
                        hybrid_threshold=hybrid_threshold
                    )
                    # Store additional hybrid data
                    st.session_state['analysis_log'] = analysis_log
                    st.session_state['hybrid_threshold'] = hybrid_threshold
                else:
                    results_df, labeled_images, analysis_log = process_images_batch(
                        uploaded_files, model, device, progress_bar, status_text,
                        grid_rows, grid_cols, sample_rows, sample_cols,
                        selected_model_name, is_blob_dog=is_blob_dog, is_hybrid=False,
                        hybrid_threshold=800
                    )
                    analysis_log = []

                processing_time = time.time() - start_time

                if not results_df.empty:
                    # Store results in session state
                    st.session_state['results_df'] = results_df
                    st.session_state['labeled_images'] = labeled_images
                    st.session_state['processing_time'] = processing_time
                    st.session_state['is_blob_dog'] = is_blob_dog
                    st.session_state['is_hybrid'] = is_hybrid
                    st.session_state['selected_model_name'] = selected_model_name

                    if is_hybrid:
                        method_name = "Intelligent Hybrid Analysis"
                    elif is_blob_dog:
                        method_name = "Enhanced Blob DoG (Circle Outlines)"
                    else:
                        method_name = "CNN"

                    st.session_state['method_name'] = method_name

                    status_text.text("✅ Enhanced analysis completed!")
                    st.success(f"Enhanced analysis completed in {processing_time:.1f} seconds!")

                    # Quick preview
                    st.subheader("Quick Preview")
                    if is_hybrid:
                        col1, col2, col3, col4, col5, col6 = st.columns(6)
                        with col1:
                            st.metric("Images", len(results_df['image_name'].unique()))
                        with col2:
                            st.metric("Regions", len(results_df))
                        with col3:
                            final_density = results_df['density_final'].mean() if 'density_final' in results_df.columns else 0
                            st.metric("Avg Density", f"{final_density:.1f}")
                        with col4:
                            st.metric("Method", "🧠 Hybrid")
                        with col5:
                            st.metric("Time", f"{processing_time:.1f}s")
                        with col6:
                            cnn_count = sum(1 for log in analysis_log if log['decision'] == 'CNN')
                            blob_count = sum(1 for log in analysis_log if log['decision'] == 'Blob DoG')
                            st.metric("CNN/Blob", f"{cnn_count}/{blob_count}")

                        # Show decision summary
                        if analysis_log:
                            st.info(f"🧠 Hybrid Decisions: {cnn_count} images → CNN, {blob_count} images → Blob DoG (threshold: {hybrid_threshold})")
                    else:
                        col1, col2, col3, col4, col5 = st.columns(5)
                        with col1:
                            st.metric("Images Processed", len(results_df['image_name'].unique()))
                        with col2:
                            st.metric("Regions Analyzed", len(results_df))
                        with col3:
                            st.metric("Avg Density", f"{results_df['density'].mean():.1f}")
                        with col4:
                            st.metric("Method", "Circle Outlines" if is_blob_dog else "CNN")
                        with col5:
                            st.metric("Processing Time", f"{processing_time:.1f}s")

                    st.info("💡 Switch to 'Enhanced Results' tab for detailed visualizations!")
                else:
                    st.error("No results generated. Please check your images.")

    with tab2:
        if 'results_df' in st.session_state:
            results_df = st.session_state['results_df']
            labeled_images = st.session_state.get('labeled_images', [])
            is_blob_dog = st.session_state.get('is_blob_dog', False)
            is_hybrid = st.session_state.get('is_hybrid', False)
            method_name = st.session_state.get('method_name', "Unknown")
            analysis_log = st.session_state.get('analysis_log', [])

            st.subheader("📊 Enhanced Analysis Results")

            # Hybrid-specific information panel
            if is_hybrid:
                with st.expander("🧠 Hybrid Analysis Summary", expanded=True):
                    if analysis_log:
                        log_df = pd.DataFrame(analysis_log)
                        col1, col2, col3 = st.columns(3)

                        with col1:
                            cnn_decisions = sum(1 for log in analysis_log if log['decision'] == 'CNN')
                            st.metric("CNN Analysis", f"{cnn_decisions} images",
                                    help="High-density images analyzed with CNN")

                        with col2:
                            blob_decisions = sum(1 for log in analysis_log if log['decision'] == 'Blob DoG')
                            st.metric("Blob DoG Analysis", f"{blob_decisions} images",
                                    help="Low-density images analyzed with Blob DoG")

                        with col3:
                            threshold = st.session_state.get('hybrid_threshold', 800)
                            st.metric("Threshold", f"{threshold} beads/mm²",
                                    help="Decision threshold for method selection")

                        # Decision details
                        st.markdown("**📋 Decision Log:**")
                        decision_display = log_df[['image_name', 'mean_cnn_density', 'decision', 'reason']].copy()
                        decision_display.columns = ['Image', 'CNN Mean Density', 'Final Method', 'Reason']
                        st.dataframe(decision_display, use_container_width=True)

            # Summary statistics - adjusted for hybrid
            if is_hybrid and 'density_final' in results_df.columns:
                # Use final density for summary
                summary_stats = results_df.groupby('image_name').agg(
                    mean_density=('density_final', 'mean'),
                    std_density=('density_final', 'std'),
                    min_density=('density_final', 'min'),
                    max_density=('density_final', 'max'),
                    crop_count=('density_final', 'count'),
                    mean_cnn_density=('density_cnn', 'mean'),
                    mean_blob_density=('density_blob', lambda x: x.dropna().mean() if not x.dropna().empty else None)
                ).reset_index()

                # Add method used for each image
                if analysis_log:
                    method_map = {log['image_name']: log['decision'] for log in analysis_log}
                    summary_stats['method_used'] = summary_stats['image_name'].map(method_map)

            else:
                # Standard summary for non-hybrid methods
                summary_stats = results_df.groupby('image_name').agg(
                    mean_density=('density', 'mean'),
                    std_density=('density', 'std'),
                    min_density=('density', 'min'),
                    max_density=('density', 'max'),
                    crop_count=('density', 'count')
                ).reset_index()

            st.dataframe(summary_stats, use_container_width=True)

            # Detailed results with hybrid columns
            with st.expander("📋 Detailed Results", expanded=False):
                if is_hybrid:
                    # Show all columns for hybrid analysis
                    display_cols = ['image_name', 'row', 'col', 'density_cnn', 'density_blob',
                                  'density_final', 'hybrid_decision', 'model_used']
                    if 'bead_count' in results_df.columns:
                        display_cols.insert(-1, 'bead_count')

                    display_df = results_df[display_cols].copy()
                    display_df.columns = ['Image', 'Row', 'Col', 'CNN Density', 'Blob Density',
                                        'Final Density', 'Method Used', 'Model'] + (['Bead Count'] if 'bead_count' in results_df.columns else [])
                else:
                    display_df = results_df.copy()

                st.dataframe(display_df, use_container_width=True)

            # Visualization tabs
            viz_tab1, viz_tab2, viz_tab3 = st.tabs(["📈 Distribution Plots", "🗺️ Density Heatmaps", "⭕ Labeled Images"])

            with viz_tab1:
                # Prepare data for visualization
                if is_hybrid and 'density_final' in results_df.columns:
                    viz_df = results_df.copy()
                    viz_df['density'] = viz_df['density_final']  # Use final density for plots
                else:
                    viz_df = results_df

                boxplot_fig = create_density_boxplots(viz_df, method_name)
                if boxplot_fig:
                    st.pyplot(boxplot_fig)

                # Additional hybrid comparison plot
                if is_hybrid and 'density_cnn' in results_df.columns and 'density_blob' in results_df.columns:
                    st.markdown("### 🔍 CNN vs Blob DoG Comparison")

                    # Create comparison plot
                    comparison_data = []
                    for _, row in results_df.iterrows():
                        if pd.notna(row['density_blob']):  # Only for images that had blob analysis
                            comparison_data.append({
                                'image': row['image_name'],
                                'CNN': row['density_cnn'],
                                'Blob_DoG': row['density_blob']
                            })

                    if comparison_data:
                        comp_df = pd.DataFrame(comparison_data)
                        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
                        ax.scatter(comp_df['CNN'], comp_df['Blob_DoG'], alpha=0.6, s=50)

                        # Add diagonal line
                        min_val = min(comp_df['CNN'].min(), comp_df['Blob_DoG'].min())
                        max_val = max(comp_df['CNN'].max(), comp_df['Blob_DoG'].max())
                        ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.5, label='Equal Density')

                        ax.set_xlabel('CNN Density (beads/mm²)')
                        ax.set_ylabel('Blob DoG Density (beads/mm²)')
                        ax.set_title('CNN vs Blob DoG Density Comparison (Low-Density Images)')
                        ax.legend()
                        ax.grid(True, alpha=0.3)

                        st.pyplot(fig)
                    else:
                        st.info("No Blob DoG analysis performed (all images above threshold)")

            with viz_tab2:
                # Use final density for heatmaps if hybrid
                if is_hybrid and 'density_final' in results_df.columns:
                    viz_df = results_df.copy()
                    viz_df['density'] = viz_df['density_final']
                else:
                    viz_df = results_df

                heatmap_fig = create_density_heatmap(viz_df, method_name)
                if heatmap_fig:
                    st.pyplot(heatmap_fig)

            with viz_tab3:
                if (is_blob_dog or is_hybrid) and labeled_images:
                    image_names = [img['image_name'] for img in labeled_images]
                    selected_image = st.selectbox("Select Labeled Image:", image_names)

                    if selected_image:
                        for img_data in labeled_images:
                            if img_data['image_name'] == selected_image:
                                st.image(img_data['labeled_image'],
                                       caption=f"Circle Outline Detection: {selected_image}",
                                       use_column_width=True)

                                # Show which method was used for this image
                                if is_hybrid and analysis_log:
                                    for log in analysis_log:
                                        if log['image_name'] == selected_image:
                                            if log['decision'] == 'Blob DoG':
                                                st.success(f"🔬 This image was analyzed with Blob DoG (mean CNN density: {log['mean_cnn_density']:.1f} < {log['threshold']})")
                                            else:
                                                st.info(f"ℹ️ This image was analyzed with CNN (no circle outlines generated)")
                                            break
                                break

                        st.info("⭕ Circle outlines show bead locations without obscuring internal structure")
                else:
                    if is_hybrid:
                        st.info("Circle outline labeled images are available only for images analyzed with Blob DoG in hybrid mode.")
                    else:
                        st.info("Circle outline labeled images are available for Enhanced Blob DoG method only.")

            # Download section
            st.subheader("📥 Download Results")

            col1, col2 = st.columns(2)

            with col1:
                csv_buffer = io.StringIO()
                results_df.to_csv(csv_buffer, index=False)

                # Different filename for hybrid
                if is_hybrid:
                    filename = f"hybrid_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    label = "📊 Download Hybrid Results CSV"
                else:
                    filename = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    label = "📊 Download Results CSV"

                st.download_button(
                    label=label,
                    data=csv_buffer.getvalue(),
                    file_name=filename,
                    mime="text/csv"
                )

            with col2:
                package_label = "🧠 Download Hybrid Package" if is_hybrid else "🎁 Download Complete Package"

                if st.button(package_label, type="primary"):
                    zip_buffer = create_download_package(
                        results_df, labeled_images, method_name,
                        is_blob_dog, summary_stats, analysis_log, is_hybrid
                    )

                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    if is_hybrid:
                        filename = f"hybrid_analysis_{timestamp}.zip"
                    else:
                        filename = f"enhanced_analysis_{timestamp}.zip"

                    st.download_button(
                        label=f"⬇️ Download {filename}",
                        data=zip_buffer.getvalue(),
                        file_name=filename,
                        mime="application/zip",
                        type="primary"
                    )

        else:
            st.info("No results available. Please upload and process images first.")

    # Footer
    st.markdown("---")
    footer_text = f"🛠️ **Enhanced Microbead Analyzer - Hugging Face Spaces**"
    if is_hybrid:
        footer_text += " | 🧠 Intelligent Hybrid Analysis"
    elif is_blob_dog:
        footer_text += " | ⭕ Enhanced Blob DoG with Circle Outlines"
    else:
        footer_text += " | 🤖 CNN Deep Learning"
    
    footer_text += f" | Device: {device if 'device' in locals() else 'Unknown'} | 🚀 Powered by Streamlit"
    st.markdown(footer_text)

if __name__ == "__main__":
    main()