#!/usr/bin/env python3
"""
Comprehensive Mammography Benchmark: Systematic Evaluation of Models,
Fusion Strategies, and Reporting Methodology on CMMD Dataset.

Evaluates 7 backbones x 3 fusion strategies = 21 model configurations with
5-fold stratified cross-validation, reporting both side-level and patient-level
metrics to study how reporting methodology influences perceived performance.

Backbones: ResNet-18, ResNet-50, EfficientNet-B0, DenseNet-121, ConvNeXt-Tiny, Swin-Tiny, ViT-B/16
Fusions:   concat (baseline), bilateral (asymmetry), crossview (spatial attention)
Tasks:     diagnosis (binary), birads (5-class)

Usage:
    # Full benchmark (~24-48h on single GPU)
    python benchmark_mammography.py --data_root ~/datasets/cmmd_data --epochs 50

    # Quick test
    python benchmark_mammography.py --data_root ~/datasets/cmmd_data --models resnet18 --fusions concat --epochs 2 --folds 2

    # Generate plots from saved results
    python benchmark_mammography.py --output_dir experiments/benchmark --plots_only
"""

import argparse
import copy
import csv
import json
import math
import os
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

try:
    import torchvision.transforms as T
    from torchvision.models import (
        ResNet18_Weights, ResNet50_Weights,
        EfficientNet_B0_Weights, DenseNet121_Weights,
        ConvNeXt_Tiny_Weights, Swin_T_Weights, ViT_B_16_Weights,
        resnet18, resnet50,
        efficientnet_b0, densenet121,
        convnext_tiny, swin_t, vit_b_16,
    )
    HAS_TORCHVISION = True
except ImportError:
    import torchvision.transforms as T
    from torchvision.models import resnet18, ResNet18_Weights
    HAS_TORCHVISION = False

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch

warnings.filterwarnings('ignore', category=UserWarning)


# =============================================================================
# Configuration
# =============================================================================

BIRADS_MAP = {'1': 0, '2': 1, '3': 2, '4': 3, '4A': 3, '4B': 3, '4C': 3, '5': 4}
BIRADS_NAMES = {0: 'BI-RADS 1', 1: 'BI-RADS 2', 2: 'BI-RADS 3', 3: 'BI-RADS 4', 4: 'BI-RADS 5'}
DIAG_LABEL_MAP = {'benign': 0, 'normal': 0, 'malignant': 1}
DIAG_NAMES = {0: 'Benign/Normal', 1: 'Malignant'}

ALL_BACKBONES = ['resnet18', 'resnet50', 'efficientnet_b0', 'densenet121',
                 'convnext_tiny', 'swin_tiny', 'vit_b16']
ALL_FUSIONS = ['concat', 'bilateral', 'crossview']

# Feature dimensions after GAP for each backbone
BACKBONE_FEAT_DIMS = {
    'resnet18': 512,
    'resnet50': 2048,
    'efficientnet_b0': 1280,
    'densenet121': 1024,
    'convnext_tiny': 768,
    'swin_tiny': 768,
    'vit_b16': 768,
}

# Intermediate feature dims (for crossview attention at penultimate layer)
BACKBONE_INTERMEDIATE_DIMS = {
    'resnet18': 256,       # layer3 output
    'resnet50': 1024,      # layer3 output
    'efficientnet_b0': 112,  # features.6 output
    'densenet121': 512,    # denseblock3 output
    'convnext_tiny': 384,  # features.5 output
    'swin_tiny': 384,      # features.5 output
    'vit_b16': 768,        # encoder layer 9 output
}


# =============================================================================
# Dataset
# =============================================================================

def _parse_side_label(
    info: Dict[str, str], side: str, task: str
) -> Tuple[Optional[int], Optional[str], Optional[str]]:
    """Parse one side's label without defaulting missing values to negative.

    Returns:
        Tuple of (parsed_class, issue_kind, raw_value), where issue_kind is
        None when valid, 'missing' when absent/blank, or 'invalid' when
        unrecognized.
    """
    key = f'{side}_label' if task == 'diagnosis' else f'{side}_birads'
    raw = info.get(key)
    if raw is None or not raw.strip():
        return None, 'missing', None

    cleaned = raw.strip()
    if task == 'diagnosis':
        parsed = DIAG_LABEL_MAP.get(cleaned.lower())
    else:
        parsed = BIRADS_MAP.get(cleaned.upper())

    if parsed is None:
        return None, 'invalid', cleaned
    return parsed, None, cleaned


def format_missing_label_report(report: dict) -> str:
    """Format a summary report of missing/invalid side labels in four-view cases."""
    lines = [
        (
            f"Label audit ({report['task']}): "
            f"{report['loaded_patients']}/{report['total_fourview_patients']} "
            f"four-view patients loaded, {report['excluded_patients']} excluded"
        ),
        (
            f"  Missing left only: {len(report['missing_left_patients'])} | "
            f"Missing right only: {len(report['missing_right_patients'])} | "
            f"Missing both: {len(report['missing_both_patients'])} | "
            f"Invalid values: {len(report['invalid_label_patients'])}"
        ),
    ]
    if report['affected_patient_ids']:
        lines.append(
            f"  Affected patient IDs: {', '.join(report['affected_patient_ids'])}"
        )
    return '\n'.join(lines)


def build_fourview_samples(
    data_root: Path, task: str = 'diagnosis', return_report: bool = False
):
    """Build patient-level samples requiring ALL 4 views and explicit left/right labels.

    Cases with missing, blank, or unrecognized side labels are excluded and
    reported rather than coerced to Normal or BI-RADS 1.
    """
    if task not in ('diagnosis', 'birads'):
        raise ValueError(f"Unsupported task '{task}'. Expected 'diagnosis' or 'birads'.")

    samples = []
    report = {
        'task': task,
        'total_fourview_patients': 0,
        'loaded_patients': 0,
        'excluded_patients': 0,
        'missing_left_patients': [],
        'missing_right_patients': [],
        'missing_both_patients': [],
        'invalid_label_patients': {},
        'affected_patient_ids': [],
    }

    for patient_dir in sorted(data_root.iterdir()):
        if not patient_dir.is_dir():
            continue

        views = {}
        all_exist = True
        for side in ['L', 'R']:
            for view_type in ['CC', 'MLO']:
                path = patient_dir / f'{side}_{view_type}.npy'
                if path.exists():
                    views[f'{side}_{view_type}'] = path
                else:
                    all_exist = False
        if not all_exist:
            continue

        report['total_fourview_patients'] += 1

        info = {}
        label_file = patient_dir / 'label.txt'
        if label_file.exists():
            with open(label_file) as f:
                for line in f:
                    line = line.strip()
                    if ':' not in line:
                        continue
                    key, value = line.split(':', 1)
                    info[key.strip().lower().replace(' ', '_')] = value.strip()

        left_label, left_issue, left_raw = _parse_side_label(info, 'left', task)
        right_label, right_issue, right_raw = _parse_side_label(info, 'right', task)

        if left_label is None or right_label is None:
            pid = patient_dir.name
            report['excluded_patients'] += 1
            report['affected_patient_ids'].append(pid)

            if left_issue == 'missing' and right_issue == 'missing':
                report['missing_both_patients'].append(pid)
            elif left_issue == 'missing':
                report['missing_left_patients'].append(pid)
            elif right_issue == 'missing':
                report['missing_right_patients'].append(pid)

            invalid_fields = {}
            label_suffix = 'label' if task == 'diagnosis' else 'birads'
            if left_issue == 'invalid' and left_raw is not None:
                invalid_fields[f'left_{label_suffix}'] = left_raw
            if right_issue == 'invalid' and right_raw is not None:
                invalid_fields[f'right_{label_suffix}'] = right_raw
            if invalid_fields:
                report['invalid_label_patients'][pid] = invalid_fields
            continue

        report['loaded_patients'] += 1
        samples.append({
            'patient_id': patient_dir.name,
            'views': views,
            'left_label': left_label,
            'right_label': right_label,
        })

    if report['excluded_patients'] > 0 and not return_report:
        warnings.warn(
            format_missing_label_report(report),
            RuntimeWarning,
            stacklevel=2,
        )

    if return_report:
        return samples, report
    return samples


class FourViewDataset(Dataset):
    """4-view mammography dataset: raw .npy -> [0,1] -> 384x384 -> repeat 3ch -> augment."""

    def __init__(self, samples, image_size=384, is_train=True):
        self.samples = samples
        self.resize = T.Resize((image_size, image_size))
        if is_train:
            self.aug = T.Compose([
                T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                T.RandomHorizontalFlip(p=0.5),
            ])
        else:
            self.aug = None

    def __len__(self):
        return len(self.samples)

    def _load_image(self, path):
        image = np.load(path)
        if image.ndim == 3:
            if image.shape[-1] in [1, 3]:
                image = image.mean(axis=-1)
            elif image.shape[0] in [1, 3]:
                image = image.mean(axis=0)
        if image.max() > 1:
            image = image / image.max()
        image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
        image = self.resize(image)
        image = image.repeat(3, 1, 1)
        if self.aug is not None:
            image = self.aug(image)
        return image

    def __getitem__(self, idx):
        sample = self.samples[idx]
        views = {name: self._load_image(path) for name, path in sample['views'].items()}
        targets = {
            'left_label': torch.tensor(sample['left_label'], dtype=torch.long),
            'right_label': torch.tensor(sample['right_label'], dtype=torch.long),
            'patient_id': sample['patient_id'],
        }
        return views, targets


def create_stratified_folds(samples, n_folds=5, seed=42):
    """Create stratified k-fold splits based on pathology pattern (left_label, right_label)."""
    patterns = [s['left_label'] * 100 + s['right_label'] for s in samples]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for train_idx, test_idx in skf.split(range(len(samples)), patterns):
        folds.append((train_idx.tolist(), test_idx.tolist()))
    return folds


def dataset_statistics(samples, task='diagnosis'):
    """Print comprehensive dataset statistics."""
    print(f"\n{'='*70}")
    print("DATASET STATISTICS")
    print(f"{'='*70}")
    print(f"Total 4-view patients: {len(samples)}")

    left_labels = [s['left_label'] for s in samples]
    right_labels = [s['right_label'] for s in samples]

    # Label distribution (side-level)
    all_labels = left_labels + right_labels
    dist = Counter(all_labels)
    print(f"\nSide-level label distribution ({len(all_labels)} sides):")
    for k in sorted(dist.keys()):
        name = DIAG_NAMES.get(k, f'Class {k}') if task == 'diagnosis' else BIRADS_NAMES.get(k, f'Class {k}')
        print(f"  {name}: {dist[k]} ({100*dist[k]/len(all_labels):.1f}%)")

    # Pathology patterns
    patterns = Counter()
    for s in samples:
        patterns[(s['left_label'], s['right_label'])] += 1
    print(f"\nPathology patterns (left, right):")
    for pat, count in sorted(patterns.items(), key=lambda x: -x[1]):
        print(f"  ({pat[0]}, {pat[1]}): {count} patients ({100*count/len(samples):.1f}%)")

    # Symmetry
    symmetric = sum(1 for s in samples if s['left_label'] == s['right_label'])
    print(f"\nSymmetric patients: {symmetric}/{len(samples)} ({100*symmetric/len(samples):.1f}%)")
    print(f"Asymmetric patients: {len(samples)-symmetric}/{len(samples)} ({100*(len(samples)-symmetric)/len(samples):.1f}%)")


# =============================================================================
# Backbone Factory
# =============================================================================

def get_backbone(name: str, pretrained: bool = True):
    """
    Create backbone and return (feature_extractor, final_block, feat_dim, intermediate_dim).

    For concat/bilateral: use full backbone -> GAP -> feat_dim vector.
    For crossview: split at penultimate layer for spatial attention.
    """
    if name == 'resnet18':
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        # Split: stem+layer1+layer2+layer3 | layer4
        stem = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool,
                             model.layer1, model.layer2, model.layer3)
        final = model.layer4
        return stem, final, 512, 256

    elif name == 'resnet50':
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = resnet50(weights=weights)
        stem = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool,
                             model.layer1, model.layer2, model.layer3)
        final = model.layer4
        return stem, final, 2048, 1024

    elif name == 'efficientnet_b0':
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        # features: 0-6 are the blocks, 7 is Conv2dNormActivation, 8 is the final
        stem = model.features[:7]   # up to block 6 (output: 112ch)
        final = model.features[7:]  # blocks 7-8 (output: 1280ch)
        return stem, final, 1280, 112

    elif name == 'densenet121':
        weights = DenseNet121_Weights.DEFAULT if pretrained else None
        model = densenet121(weights=weights)
        features = model.features
        # Split after denseblock3 (before transition3 -> denseblock4 -> norm5)
        stem = nn.Sequential(
            features.conv0, features.norm0, features.relu0, features.pool0,
            features.denseblock1, features.transition1,
            features.denseblock2, features.transition2,
            features.denseblock3, features.transition3,
        )
        final = nn.Sequential(features.denseblock4, features.norm5)
        return stem, final, 1024, 512

    elif name == 'convnext_tiny':
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = convnext_tiny(weights=weights)
        # features: stages 0-7. Split at stage 5 (after 3rd block)
        stem = model.features[:6]   # stages 0-5 (output: 384ch)
        final = model.features[6:]  # stages 6-7 (output: 768ch)
        return stem, final, 768, 384

    elif name == 'swin_tiny':
        weights = Swin_T_Weights.DEFAULT if pretrained else None
        model = swin_t(weights=weights)
        # features: list of sequential layers (patches, stages)
        stem = model.features[:6]   # up through stage 2 (384ch)
        final = model.features[6:]  # stage 3 (768ch)
        return stem, final, 768, 384

    elif name == 'vit_b16':
        weights = ViT_B_16_Weights.DEFAULT if pretrained else None
        model = vit_b_16(weights=weights)
        # ViT: we use the full encoder, split not straightforward
        # Return full model components; crossview will be handled specially
        return model, None, 768, 768

    else:
        raise ValueError(f"Unknown backbone: {name}")


# =============================================================================
# Cross-View Spatial Attention Module
# =============================================================================

class CrossViewAttention(nn.Module):
    """Multi-head cross-attention between mammographic views' spatial tokens."""

    def __init__(self, embed_dim=256, num_heads=2, key_dim=128):
        super().__init__()
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.head_dim = key_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, key_dim)
        self.k_proj = nn.Linear(embed_dim, key_dim)
        self.v_proj = nn.Linear(embed_dim, key_dim)
        self.out_proj = nn.Linear(key_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, spatial_maps: dict) -> dict:
        view_names = ['L_CC', 'L_MLO', 'R_CC', 'R_MLO']
        B, C, H, W = spatial_maps[view_names[0]].shape

        tokens = {}
        for name in view_names:
            t = spatial_maps[name].flatten(2).permute(0, 2, 1)  # (B, HW, C)
            tokens[name] = t

        N = H * W
        results = {}

        for query_name in view_names:
            q = self.q_proj(tokens[query_name])
            other_names = [n for n in view_names if n != query_name]
            other_tokens = torch.cat([tokens[n] for n in other_names], dim=1)
            k = self.k_proj(other_tokens)
            v = self.v_proj(other_tokens)

            q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, 3 * N, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, 3 * N, self.num_heads, self.head_dim).transpose(1, 2)

            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = F.softmax(attn, dim=-1)
            out = torch.matmul(attn, v)

            out = out.transpose(1, 2).contiguous().view(B, N, self.key_dim)
            out = self.out_proj(out)
            attended = self.norm(tokens[query_name] + out)
            results[query_name] = attended.permute(0, 2, 1).view(B, C, H, W)

        return results


# =============================================================================
# Unified Model
# =============================================================================

class UnifiedModel(nn.Module):
    """
    Unified 4-view mammography model supporting multiple backbones and fusion strategies.

    Args:
        backbone_name: One of ALL_BACKBONES
        fusion: One of ALL_FUSIONS ('concat', 'bilateral', 'crossview')
        num_classes: 2 (diagnosis) or 5 (birads)
        dropout: Dropout rate for classifier MLP
        pretrained: Use ImageNet pretrained weights
    """

    def __init__(self, backbone_name='resnet18', fusion='bilateral',
                 num_classes=2, dropout=0.3, pretrained=True):
        super().__init__()
        self.backbone_name = backbone_name
        self.fusion = fusion
        self.num_classes = num_classes

        feat_dim = BACKBONE_FEAT_DIMS[backbone_name]
        inter_dim = BACKBONE_INTERMEDIATE_DIMS[backbone_name]

        if backbone_name == 'vit_b16':
            # ViT special handling: no spatial feature maps in standard sense
            # Use full ViT as feature extractor, crossview degrades to bilateral
            self._init_vit(pretrained, feat_dim, dropout, num_classes)
        else:
            stem, final_block, _, _ = get_backbone(backbone_name, pretrained)
            self.stem = stem
            self.final_block = final_block
            self.pool = nn.AdaptiveAvgPool2d((1, 1))

            if fusion == 'crossview':
                # Cross-view attention at intermediate spatial feature maps
                self.cross_attn = CrossViewAttention(
                    embed_dim=inter_dim,
                    num_heads=max(2, inter_dim // 128),
                    key_dim=min(inter_dim, 256),
                )

        # Compute fused dimension
        if fusion == 'concat':
            fused_dim = feat_dim * 4  # 4 views concatenated
        elif fusion in ('bilateral', 'crossview'):
            fused_dim = feat_dim * 7  # 4 views + left_avg + right_avg + |diff|
        else:
            raise ValueError(f"Unknown fusion: {fusion}")

        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
        self.left_head = nn.Linear(256, num_classes)
        self.right_head = nn.Linear(256, num_classes)

    def _init_vit(self, pretrained, feat_dim, dropout, num_classes):
        """Initialize ViT backbone (special case: no spatial maps for crossview)."""
        weights = ViT_B_16_Weights.DEFAULT if pretrained else None
        vit = vit_b_16(weights=weights)

        self.vit_conv_proj = vit.conv_proj
        self.vit_encoder = vit.encoder
        self.vit_class_token = vit.class_token
        # Get the positional embedding
        self.vit_pos_embedding = nn.Parameter(vit.encoder.pos_embedding.data.clone())
        # Note: we only use the class token output
        self.vit_ln = vit.encoder.ln

    def _vit_encode(self, x):
        """ViT forward: image -> class token feature vector."""
        B = x.shape[0]
        x = self.vit_conv_proj(x)  # (B, hidden_dim, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, seq_len, hidden_dim)

        cls_token = self.vit_class_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)

        # Handle position embedding size mismatch (input might differ from pretrained)
        if x.shape[1] != self.vit_pos_embedding.shape[1]:
            # Interpolate positional embeddings
            pos_embed = self.vit_pos_embedding
            cls_pos = pos_embed[:, :1, :]
            patch_pos = pos_embed[:, 1:, :]
            n_patches = x.shape[1] - 1
            old_n = patch_pos.shape[1]
            old_h = old_w = int(old_n ** 0.5)
            new_h = new_w = int(n_patches ** 0.5)
            patch_pos = patch_pos.reshape(1, old_h, old_w, -1).permute(0, 3, 1, 2)
            patch_pos = F.interpolate(patch_pos, size=(new_h, new_w), mode='bilinear', align_corners=False)
            patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, pos_embed.shape[-1])
            pos_embed = torch.cat([cls_pos, patch_pos], dim=1)
            x = x + pos_embed
        else:
            x = x + self.vit_pos_embedding

        # Pass through encoder layers
        x = self.vit_encoder.dropout(x)
        for layer in self.vit_encoder.layers:
            x = layer(x)
        x = self.vit_ln(x)

        return x[:, 0]  # class token: (B, 768)

    def _cnn_encode_spatial(self, x):
        """CNN stem forward: image -> intermediate spatial features."""
        return self.stem(x)

    def _cnn_encode_final(self, spatial):
        """CNN final block: intermediate spatial -> GAP feature vector."""
        x = self.final_block(spatial)
        return self.pool(x).flatten(1)

    def _cnn_encode_full(self, x):
        """Full CNN encode: image -> feature vector."""
        spatial = self._cnn_encode_spatial(x)
        return self._cnn_encode_final(spatial)

    def encode_view(self, x):
        """Encode a single view to a feature vector (used for concat/bilateral)."""
        if self.backbone_name == 'vit_b16':
            return self._vit_encode(x)
        else:
            return self._cnn_encode_full(x)

    def _bilateral_fusion(self, f):
        """Apply bilateral fusion to 4 view features."""
        f_left = (f['L_CC'] + f['L_MLO']) / 2.0
        f_right = (f['R_CC'] + f['R_MLO']) / 2.0
        bilateral_diff = torch.abs(f_left - f_right)
        return torch.cat([
            f['L_CC'], f['L_MLO'], f['R_CC'], f['R_MLO'],
            f_left, f_right, bilateral_diff,
        ], dim=1)

    def forward(self, views):
        if self.fusion in ('concat', 'bilateral') or self.backbone_name == 'vit_b16':
            # Standard encoding: each view independently
            f = {name: self.encode_view(img) for name, img in views.items()}

            if self.fusion == 'concat':
                combined = torch.cat([f['L_CC'], f['L_MLO'], f['R_CC'], f['R_MLO']], dim=1)
            else:
                combined = self._bilateral_fusion(f)

        elif self.fusion == 'crossview':
            # Cross-view: encode to spatial maps, apply cross-attention, then final block
            spatial_maps = {name: self._cnn_encode_spatial(img) for name, img in views.items()}
            attended_maps = self.cross_attn(spatial_maps)
            f = {name: self._cnn_encode_final(attended_maps[name]) for name in views.keys()}
            combined = self._bilateral_fusion(f)

        features = self.classifier(combined)
        return {
            'left_label': self.left_head(features),
            'right_label': self.right_head(features),
        }


# =============================================================================
# Training & Evaluation
# =============================================================================

def train_epoch(model, loader, optimizer, device, num_classes=2):
    """Train for one epoch, return metrics."""
    model.train()
    total_loss = 0
    all_probs_left, all_probs_right = [], []
    all_labels_left, all_labels_right = [], []

    for views, targets in tqdm(loader, desc='Train', leave=False):
        views = {k: v.to(device) for k, v in views.items()}
        labels = {k: v.to(device) for k, v in targets.items() if k != 'patient_id'}

        optimizer.zero_grad()
        outputs = model(views)

        loss_left = F.cross_entropy(outputs['left_label'], labels['left_label'])
        loss_right = F.cross_entropy(outputs['right_label'], labels['right_label'])
        loss = loss_left + loss_right

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        all_probs_left.append(F.softmax(outputs['left_label'], dim=1).detach().cpu().numpy())
        all_probs_right.append(F.softmax(outputs['right_label'], dim=1).detach().cpu().numpy())
        all_labels_left.extend(labels['left_label'].cpu().numpy())
        all_labels_right.extend(labels['right_label'].cpu().numpy())

    all_probs = np.concatenate([np.concatenate(all_probs_left), np.concatenate(all_probs_right)])
    all_labels = np.array(all_labels_left + all_labels_right)
    all_preds = all_probs.argmax(axis=1)

    acc = accuracy_score(all_labels, all_preds)
    try:
        if num_classes == 2:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        else:
            auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
    except ValueError:
        auc = 0.0

    return {'loss': total_loss / len(loader), 'auc': auc, 'acc': acc}


@torch.no_grad()
def evaluate_fold(model, loader, device, num_classes=2):
    """
    Comprehensive evaluation returning side-level metrics, patient-level metrics,
    and per-case predictions.
    """
    model.eval()
    all_probs_left, all_probs_right = [], []
    all_labels_left, all_labels_right = [], []
    patient_ids = []

    for views, targets in tqdm(loader, desc='Eval', leave=False):
        views = {k: v.to(device) for k, v in views.items()}
        outputs = model(views)

        all_probs_left.append(F.softmax(outputs['left_label'], dim=1).cpu().numpy())
        all_probs_right.append(F.softmax(outputs['right_label'], dim=1).cpu().numpy())
        all_labels_left.extend(targets['left_label'].numpy())
        all_labels_right.extend(targets['right_label'].numpy())
        patient_ids.extend(targets['patient_id'])

    probs_left = np.concatenate(all_probs_left)
    probs_right = np.concatenate(all_probs_right)
    labels_left = np.array(all_labels_left)
    labels_right = np.array(all_labels_right)
    preds_left = probs_left.argmax(axis=1)
    preds_right = probs_right.argmax(axis=1)

    # === Side-level metrics (pool left + right as 2N independent predictions) ===
    side_probs = np.concatenate([probs_left, probs_right])
    side_labels = np.concatenate([labels_left, labels_right])
    side_preds = np.concatenate([preds_left, preds_right])

    side_metrics = compute_metrics(side_labels, side_preds, side_probs, num_classes)

    # === Patient-level metrics ===
    patient_correct = (preds_left == labels_left) & (preds_right == labels_right)
    patient_acc = patient_correct.mean()

    # Patient-level AUC: use max(left_prob, right_prob) for positive class
    if num_classes == 2:
        patient_scores = np.maximum(probs_left[:, 1], probs_right[:, 1])
        patient_labels = np.maximum(labels_left, labels_right)  # malignant if either side
        try:
            patient_auc = roc_auc_score(patient_labels, patient_scores)
        except ValueError:
            patient_auc = 0.0
    else:
        # Multi-class: average side probabilities
        patient_probs = (probs_left + probs_right) / 2.0
        patient_labels = np.where(labels_left >= labels_right, labels_left, labels_right)
        patient_preds = patient_probs.argmax(axis=1)
        try:
            patient_auc = roc_auc_score(patient_labels, patient_probs, multi_class='ovr', average='macro')
        except ValueError:
            patient_auc = 0.0
        patient_correct_multi = (patient_preds == patient_labels)
        patient_acc = patient_correct_multi.mean()

    # Patient-level preds for F1/Sens/Spec
    if num_classes == 2:
        patient_preds_binary = (patient_scores >= 0.5).astype(int)
        patient_metrics_dict = compute_metrics(patient_labels, patient_preds_binary,
                                                np.column_stack([1-patient_scores, patient_scores]),
                                                num_classes)
    else:
        patient_metrics_dict = compute_metrics(patient_labels, patient_preds, patient_probs, num_classes)

    patient_metrics_dict['acc'] = float(patient_acc)
    patient_metrics_dict['auc'] = float(patient_auc)

    # Per-case predictions
    predictions = []
    for i in range(len(patient_ids)):
        predictions.append({
            'patient_id': patient_ids[i],
            'true_left': int(labels_left[i]),
            'pred_left': int(preds_left[i]),
            'true_right': int(labels_right[i]),
            'pred_right': int(preds_right[i]),
            'prob_left': probs_left[i].tolist(),
            'prob_right': probs_right[i].tolist(),
            'left_correct': bool(preds_left[i] == labels_left[i]),
            'right_correct': bool(preds_right[i] == labels_right[i]),
            'patient_correct': bool(preds_left[i] == labels_left[i] and preds_right[i] == labels_right[i]),
        })

    return side_metrics, patient_metrics_dict, predictions


def compute_metrics(labels, preds, probs, num_classes):
    """Compute standard classification metrics."""
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='macro', zero_division=0)
    precision = precision_score(labels, preds, average='macro', zero_division=0)

    try:
        if num_classes == 2:
            auc = roc_auc_score(labels, probs[:, 1])
        else:
            auc = roc_auc_score(labels, probs, multi_class='ovr', average='macro')
    except ValueError:
        auc = 0.0

    if num_classes == 2:
        tn = ((preds == 0) & (labels == 0)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()
        tp = ((preds == 1) & (labels == 1)).sum()
        sensitivity = float(tp / (tp + fn + 1e-8))
        specificity = float(tn / (tn + fp + 1e-8))
    else:
        sensitivity = recall_score(labels, preds, average='macro', zero_division=0)
        spec_per_class = []
        for c in range(num_classes):
            tn_c = ((preds != c) & (labels != c)).sum()
            fp_c = ((preds == c) & (labels != c)).sum()
            spec_per_class.append(tn_c / (tn_c + fp_c + 1e-8))
        specificity = float(np.mean(spec_per_class))

    return {
        'auc': float(auc),
        'acc': float(acc),
        'f1': float(f1),
        'sensitivity': float(sensitivity),
        'specificity': float(specificity),
        'precision': float(precision),
    }


# =============================================================================
# Single Configuration Runner
# =============================================================================

def train_one_fold(model, train_samples, val_samples, args, device, fold_idx, config_name):
    """Train model for one fold with early stopping on val AUC."""
    num_classes = model.num_classes

    train_ds = FourViewDataset(train_samples, image_size=args.image_size, is_train=True)
    val_ds = FourViewDataset(val_samples, image_size=args.image_size, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_auc = 0
    best_model_state = None
    epochs_no_improve = 0
    history = defaultdict(list)

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(model, train_loader, optimizer, device, num_classes)
        val_metrics_simple = evaluate_simple(model, val_loader, device, num_classes)
        scheduler.step()

        history['train_loss'].append(train_metrics['loss'])
        history['train_auc'].append(train_metrics['auc'])
        history['val_auc'].append(val_metrics_simple['auc'])
        history['val_acc'].append(val_metrics_simple['acc'])

        if val_metrics_simple['auc'] > best_val_auc:
            best_val_auc = val_metrics_simple['auc']
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            marker = " *"
        else:
            epochs_no_improve += 1
            marker = ""

        if epoch % 10 == 0 or epoch == 1 or marker:
            print(f"    [{config_name} F{fold_idx}] Ep {epoch:>3d}: "
                  f"Loss={train_metrics['loss']:.4f} AUC={train_metrics['auc']:.4f} | "
                  f"Val AUC={val_metrics_simple['auc']:.4f} ACC={val_metrics_simple['acc']:.4f}{marker}")

        if epochs_no_improve >= args.patience:
            print(f"    [{config_name} F{fold_idx}] Early stop at epoch {epoch}")
            break

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, dict(history), best_val_auc


@torch.no_grad()
def evaluate_simple(model, loader, device, num_classes=2):
    """Quick evaluation returning just AUC and ACC (for val during training)."""
    model.eval()
    all_probs_left, all_probs_right = [], []
    all_labels_left, all_labels_right = [], []

    for views, targets in loader:
        views = {k: v.to(device) for k, v in views.items()}
        outputs = model(views)
        all_probs_left.append(F.softmax(outputs['left_label'], dim=1).cpu().numpy())
        all_probs_right.append(F.softmax(outputs['right_label'], dim=1).cpu().numpy())
        all_labels_left.extend(targets['left_label'].numpy())
        all_labels_right.extend(targets['right_label'].numpy())

    all_probs = np.concatenate([np.concatenate(all_probs_left), np.concatenate(all_probs_right)])
    all_labels = np.array(all_labels_left + all_labels_right)
    all_preds = all_probs.argmax(axis=1)

    acc = accuracy_score(all_labels, all_preds)
    try:
        if num_classes == 2:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        else:
            auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
    except ValueError:
        auc = 0.0

    return {'auc': auc, 'acc': acc}


def run_single_config(backbone_name, fusion, task, samples, folds, args, device, output_dir):
    """Run all folds for one model configuration."""
    config_name = f"{backbone_name}_{fusion}"
    num_classes = 2 if task == 'diagnosis' else 5

    print(f"\n{'='*60}")
    print(f"CONFIG: {config_name} | TASK: {task} | {num_classes} classes")
    print(f"{'='*60}")

    fold_results = []
    n_params = 0  # will be set on first successful fold

    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        print(f"\n  --- Fold {fold_idx + 1}/{len(folds)} ---")

        try:
            train_all = [samples[i] for i in train_idx]
            test_samples = [samples[i] for i in test_idx]

            # Split train into train/val (80/20) for early stopping
            n_val = max(1, int(len(train_all) * 0.2))
            rng = np.random.RandomState(42 + fold_idx)
            perm = rng.permutation(len(train_all))
            val_samples = [train_all[i] for i in perm[:n_val]]
            train_samples = [train_all[i] for i in perm[n_val:]]

            print(f"  Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}")

            # Create model
            model = UnifiedModel(
                backbone_name=backbone_name,
                fusion=fusion,
                num_classes=num_classes,
                dropout=0.3,
                pretrained=True,
            ).to(device)

            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if fold_idx == 0:
                print(f"  Parameters: {n_params:,} ({n_params/1e6:.2f}M)")

            # Train
            model, history, best_val_auc = train_one_fold(
                model, train_samples, val_samples, args, device, fold_idx + 1, config_name
            )

            # Test (comprehensive)
            test_ds = FourViewDataset(test_samples, image_size=args.image_size, is_train=False)
            test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                     num_workers=args.num_workers, pin_memory=True)

            side_metrics, patient_metrics, predictions = evaluate_fold(model, test_loader, device, num_classes)

            print(f"  Fold {fold_idx+1} Results:")
            print(f"    Side-level:    AUC={side_metrics['auc']:.4f} ACC={side_metrics['acc']:.4f} "
                  f"F1={side_metrics['f1']:.4f}")
            print(f"    Patient-level: AUC={patient_metrics['auc']:.4f} ACC={patient_metrics['acc']:.4f} "
                  f"F1={patient_metrics['f1']:.4f}")

            fold_results.append({
                'fold': fold_idx,
                'side_metrics': side_metrics,
                'patient_metrics': patient_metrics,
                'predictions': predictions,
                'history': history,
                'best_val_auc': best_val_auc,
                'n_params': n_params,
            })

            # Save fold checkpoint
            fold_dir = output_dir / config_name / task / f'fold_{fold_idx}'
            fold_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'fold_idx': fold_idx,
                'side_metrics': side_metrics,
                'patient_metrics': patient_metrics,
            }, fold_dir / 'checkpoint.pt')

        except Exception as e:
            print(f"\n  WARNING: Fold {fold_idx+1} failed for {config_name}: {e}")
            import traceback
            traceback.print_exc()
            print(f"  Skipping fold {fold_idx+1}, continuing to next fold...")

        finally:
            # Free GPU memory regardless of success/failure
            try:
                del model
            except NameError:
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not fold_results:
        print(f"\n  ERROR: ALL folds failed for {config_name}_{task}. Skipping this config.")
        return None

    if len(fold_results) < len(folds):
        print(f"\n  WARNING: Only {len(fold_results)}/{len(folds)} folds completed for {config_name}_{task}")

    return fold_results


# =============================================================================
# Results Aggregation
# =============================================================================

def aggregate_results(all_results):
    """Aggregate per-fold results into mean +/- std summary."""
    summary = {}
    for config_key, config_results in all_results.items():
        backbone, fusion, task = config_key

        side_metrics_list = [r['side_metrics'] for r in config_results]
        patient_metrics_list = [r['patient_metrics'] for r in config_results]

        metric_names = ['auc', 'acc', 'f1', 'sensitivity', 'specificity', 'precision']

        side_summary = {}
        patient_summary = {}
        for m in metric_names:
            vals = [r[m] for r in side_metrics_list]
            side_summary[m] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals)),
                               'values': vals}
            vals = [r[m] for r in patient_metrics_list]
            patient_summary[m] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals)),
                                   'values': vals}

        summary[config_key] = {
            'backbone': backbone,
            'fusion': fusion,
            'task': task,
            'n_params': config_results[0]['n_params'],
            'side_metrics': side_summary,
            'patient_metrics': patient_summary,
        }

    return summary


# =============================================================================
# Statistical Tests
# =============================================================================

def bootstrap_auc_ci(labels, scores, n_bootstrap=1000, ci=0.95, seed=42):
    """Compute bootstrap confidence interval for AUC."""
    rng = np.random.RandomState(seed)
    aucs = []
    n = len(labels)
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        try:
            if scores.ndim == 1:
                auc = roc_auc_score(labels[idx], scores[idx])
            else:
                auc = roc_auc_score(labels[idx], scores[idx], multi_class='ovr', average='macro')
            aucs.append(auc)
        except ValueError:
            continue
    if not aucs:
        return 0.0, 0.0, 0.0
    aucs = sorted(aucs)
    alpha = (1 - ci) / 2
    lo = aucs[int(alpha * len(aucs))]
    hi = aucs[int((1 - alpha) * len(aucs))]
    return float(np.mean(aucs)), lo, hi


def delong_test(y_true, scores_a, scores_b):
    """
    Simplified DeLong test for comparing two AUCs.
    Uses the method from Sun & Xu (2014) via fast implementation.
    Returns z-statistic and p-value.
    """
    try:
        auc_a = roc_auc_score(y_true, scores_a)
        auc_b = roc_auc_score(y_true, scores_b)
    except ValueError:
        return 0.0, 1.0

    n1 = (y_true == 1).sum()
    n0 = (y_true == 0).sum()
    if n1 < 2 or n0 < 2:
        return 0.0, 1.0

    # Placement values
    pos_scores_a = scores_a[y_true == 1]
    neg_scores_a = scores_a[y_true == 0]
    pos_scores_b = scores_b[y_true == 1]
    neg_scores_b = scores_b[y_true == 0]

    # V10 and V01 for each model
    v10_a = np.array([np.mean(neg_scores_a < s) + 0.5 * np.mean(neg_scores_a == s) for s in pos_scores_a])
    v01_a = np.array([np.mean(pos_scores_a > s) + 0.5 * np.mean(pos_scores_a == s) for s in neg_scores_a])
    v10_b = np.array([np.mean(neg_scores_b < s) + 0.5 * np.mean(neg_scores_b == s) for s in pos_scores_b])
    v01_b = np.array([np.mean(pos_scores_b > s) + 0.5 * np.mean(pos_scores_b == s) for s in neg_scores_b])

    # Variance components
    s10_a = np.var(v10_a, ddof=1)
    s01_a = np.var(v01_a, ddof=1)
    s10_b = np.var(v10_b, ddof=1)
    s01_b = np.var(v01_b, ddof=1)

    # Covariance
    s10_ab = np.cov(v10_a, v10_b, ddof=1)[0, 1] if len(v10_a) > 1 else 0
    s01_ab = np.cov(v01_a, v01_b, ddof=1)[0, 1] if len(v01_a) > 1 else 0

    # Combined variance of AUC difference
    var = (s10_a + s10_b - 2 * s10_ab) / n1 + (s01_a + s01_b - 2 * s01_ab) / n0

    if var <= 0:
        return 0.0, 1.0

    z = (auc_a - auc_b) / np.sqrt(var)
    p = 2 * (1 - stats.norm.cdf(abs(z)))

    return float(z), float(p)


def run_statistical_tests(all_results, summary):
    """Run pairwise statistical tests between all model configs."""
    stat_results = []
    config_keys = list(summary.keys())

    for i in range(len(config_keys)):
        for j in range(i + 1, len(config_keys)):
            key_a, key_b = config_keys[i], config_keys[j]
            sa, sb = summary[key_a], summary[key_b]

            # Only compare within same task
            if sa['task'] != sb['task']:
                continue

            name_a = f"{sa['backbone']}_{sa['fusion']}"
            name_b = f"{sb['backbone']}_{sb['fusion']}"

            # Wilcoxon signed-rank test on per-fold AUCs (side-level)
            auc_vals_a = sa['side_metrics']['auc']['values']
            auc_vals_b = sb['side_metrics']['auc']['values']

            try:
                w_stat, w_pval = stats.wilcoxon(auc_vals_a, auc_vals_b)
            except ValueError:
                w_stat, w_pval = 0.0, 1.0

            stat_results.append({
                'task': sa['task'],
                'model_a': name_a,
                'model_b': name_b,
                'metric': 'side_auc',
                'test': 'wilcoxon',
                'statistic': float(w_stat),
                'p_value': float(w_pval),
                'significant_005': w_pval < 0.05,
                'mean_a': sa['side_metrics']['auc']['mean'],
                'mean_b': sb['side_metrics']['auc']['mean'],
            })

            # Same for patient-level
            auc_vals_a_p = sa['patient_metrics']['auc']['values']
            auc_vals_b_p = sb['patient_metrics']['auc']['values']
            try:
                w_stat_p, w_pval_p = stats.wilcoxon(auc_vals_a_p, auc_vals_b_p)
            except ValueError:
                w_stat_p, w_pval_p = 0.0, 1.0

            stat_results.append({
                'task': sa['task'],
                'model_a': name_a,
                'model_b': name_b,
                'metric': 'patient_auc',
                'test': 'wilcoxon',
                'statistic': float(w_stat_p),
                'p_value': float(w_pval_p),
                'significant_005': w_pval_p < 0.05,
                'mean_a': sa['patient_metrics']['auc']['mean'],
                'mean_b': sb['patient_metrics']['auc']['mean'],
            })

    return stat_results


# =============================================================================
# Plotting Functions
# =============================================================================

COLORS = {
    'concat': '#2196F3',
    'bilateral': '#FF9800',
    'crossview': '#4CAF50',
}

BACKBONE_SHORT = {
    'resnet18': 'RN18',
    'resnet50': 'RN50',
    'efficientnet_b0': 'EffB0',
    'densenet121': 'DN121',
    'convnext_tiny': 'CNX-T',
    'swin_tiny': 'Swin-T',
    'vit_b16': 'ViT-B',
}


def plot_grouped_bars(summary, task, output_dir):
    """Plot 1: Grouped bar chart — AUC by backbone, grouped by fusion, side vs patient."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax_idx, (level, level_key) in enumerate([('Side-Level', 'side_metrics'),
                                                   ('Patient-Level', 'patient_metrics')]):
        ax = axes[ax_idx]
        backbones = [b for b in ALL_BACKBONES]
        fusions = ALL_FUSIONS
        x = np.arange(len(backbones))
        width = 0.25

        for f_idx, fusion in enumerate(fusions):
            means, stds = [], []
            for backbone in backbones:
                key = (backbone, fusion, task)
                if key in summary:
                    means.append(summary[key][level_key]['auc']['mean'])
                    stds.append(summary[key][level_key]['auc']['std'])
                else:
                    means.append(0)
                    stds.append(0)

            ax.bar(x + f_idx * width, means, width, yerr=stds,
                   label=fusion.capitalize(), color=COLORS[fusion],
                   capsize=3, alpha=0.85, edgecolor='white', linewidth=0.5)

        ax.set_xlabel('Backbone')
        ax.set_ylabel('AUC')
        ax.set_title(f'{level} AUC — {task.capitalize()}')
        ax.set_xticks(x + width)
        ax.set_xticklabels([BACKBONE_SHORT[b] for b in backbones], rotation=45, ha='right')
        ax.legend()
        ax.set_ylim(0.5, 1.0)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / f'plot1_grouped_bars_{task}.pdf', bbox_inches='tight', dpi=150)
    plt.savefig(output_dir / f'plot1_grouped_bars_{task}.png', bbox_inches='tight', dpi=150)
    plt.close()


def plot_radar(summary, task, output_dir):
    """Plot 2: Radar/spider plot for top-5 models (multi-metric comparison)."""
    # Get top-5 by side-level AUC
    task_configs = {k: v for k, v in summary.items() if v['task'] == task}
    sorted_configs = sorted(task_configs.items(),
                            key=lambda x: x[1]['side_metrics']['auc']['mean'], reverse=True)[:5]

    metrics = ['auc', 'acc', 'f1', 'sensitivity', 'specificity', 'precision']
    n_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    colors = plt.cm.Set2(np.linspace(0, 1, 5))
    for idx, (key, cfg) in enumerate(sorted_configs):
        values = [cfg['side_metrics'][m]['mean'] for m in metrics]
        values += values[:1]
        name = f"{BACKBONE_SHORT[cfg['backbone']]}_{cfg['fusion']}"
        ax.plot(angles, values, 'o-', linewidth=2, label=name, color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.capitalize() for m in metrics])
    ax.set_ylim(0.5, 1.0)
    ax.set_title(f'Top-5 Models — {task.capitalize()} (Side-Level)', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    plt.tight_layout()
    plt.savefig(output_dir / f'plot2_radar_{task}.pdf', bbox_inches='tight', dpi=150)
    plt.savefig(output_dir / f'plot2_radar_{task}.png', bbox_inches='tight', dpi=150)
    plt.close()


def plot_boxplots(summary, task, output_dir):
    """Plot 3: Box plots — AUC distribution across folds for each config."""
    task_configs = {k: v for k, v in summary.items() if v['task'] == task}
    sorted_configs = sorted(task_configs.items(),
                            key=lambda x: x[1]['side_metrics']['auc']['mean'], reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(18, max(6, len(sorted_configs) * 0.4)))

    for ax_idx, (level, level_key) in enumerate([('Side-Level', 'side_metrics'),
                                                   ('Patient-Level', 'patient_metrics')]):
        ax = axes[ax_idx]
        labels = []
        data = []
        colors_list = []

        for key, cfg in sorted_configs:
            name = f"{BACKBONE_SHORT[cfg['backbone']]}_{cfg['fusion']}"
            labels.append(name)
            data.append(cfg[level_key]['auc']['values'])
            colors_list.append(COLORS[cfg['fusion']])

        bp = ax.boxplot(data, vert=False, labels=labels, patch_artist=True, widths=0.6)
        for patch, color in zip(bp['boxes'], colors_list):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        ax.set_xlabel('AUC')
        ax.set_title(f'{level} AUC Distribution — {task.capitalize()}')
        ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / f'plot3_boxplots_{task}.pdf', bbox_inches='tight', dpi=150)
    plt.savefig(output_dir / f'plot3_boxplots_{task}.png', bbox_inches='tight', dpi=150)
    plt.close()


def plot_heatmap(summary, task, output_dir):
    """Plot 4: Heatmap — all models x all metrics, color-coded."""
    task_configs = {k: v for k, v in summary.items() if v['task'] == task}
    sorted_configs = sorted(task_configs.items(),
                            key=lambda x: x[1]['side_metrics']['auc']['mean'], reverse=True)

    metrics = ['auc', 'acc', 'f1', 'sensitivity', 'specificity', 'precision']
    model_names = []
    data_matrix = []

    for key, cfg in sorted_configs:
        name = f"{BACKBONE_SHORT[cfg['backbone']]}_{cfg['fusion']}"
        model_names.append(name)
        row = [cfg['side_metrics'][m]['mean'] for m in metrics]
        data_matrix.append(row)

    data_matrix = np.array(data_matrix)

    fig, ax = plt.subplots(figsize=(10, max(6, len(model_names) * 0.5)))
    im = ax.imshow(data_matrix, cmap='YlOrRd', aspect='auto', vmin=0.5, vmax=1.0)

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m.capitalize() for m in metrics], rotation=45, ha='right')
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names)

    # Annotate cells
    for i in range(len(model_names)):
        for j in range(len(metrics)):
            ax.text(j, i, f'{data_matrix[i, j]:.3f}',
                    ha='center', va='center', fontsize=8,
                    color='white' if data_matrix[i, j] > 0.8 else 'black')

    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(f'Side-Level Metrics Heatmap — {task.capitalize()}')

    plt.tight_layout()
    plt.savefig(output_dir / f'plot4_heatmap_{task}.pdf', bbox_inches='tight', dpi=150)
    plt.savefig(output_dir / f'plot4_heatmap_{task}.png', bbox_inches='tight', dpi=150)
    plt.close()


def plot_confusion_matrices(all_results, summary, task, output_dir):
    """Plot 5: Confusion matrices for best model per fusion strategy."""
    num_classes = 2 if task == 'diagnosis' else 5
    class_names = list(DIAG_NAMES.values()) if task == 'diagnosis' else list(BIRADS_NAMES.values())

    # Find best model per fusion (by side AUC mean)
    best_per_fusion = {}
    for key, cfg in summary.items():
        if cfg['task'] != task:
            continue
        fusion = cfg['fusion']
        auc_mean = cfg['side_metrics']['auc']['mean']
        if fusion not in best_per_fusion or auc_mean > best_per_fusion[fusion][1]:
            best_per_fusion[fusion] = (key, auc_mean)

    n_fusions = len(best_per_fusion)
    fig, axes = plt.subplots(1, n_fusions, figsize=(6 * n_fusions, 5))
    if n_fusions == 1:
        axes = [axes]

    for idx, (fusion, (key, _)) in enumerate(sorted(best_per_fusion.items())):
        ax = axes[idx]
        cfg = summary[key]

        # Aggregate predictions from all folds
        config_results = all_results[key]
        all_true, all_pred = [], []
        for fold_res in config_results:
            for pred in fold_res['predictions']:
                all_true.extend([pred['true_left'], pred['true_right']])
                all_pred.extend([pred['pred_left'], pred['pred_right']])

        cm = confusion_matrix(all_true, all_pred, labels=range(num_classes))
        # Normalize
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

        im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
        ax.set_xticks(range(num_classes))
        ax.set_yticks(range(num_classes))
        ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')

        name = f"{BACKBONE_SHORT[cfg['backbone']]}_{fusion}"
        ax.set_title(f'{name}\nAUC={cfg["side_metrics"]["auc"]["mean"]:.4f}')

        for i in range(num_classes):
            for j in range(num_classes):
                ax.text(j, i, f'{cm[i, j]}\n({cm_norm[i, j]:.2f})',
                        ha='center', va='center', fontsize=7,
                        color='white' if cm_norm[i, j] > 0.5 else 'black')

    plt.suptitle(f'Confusion Matrices — Best Model per Fusion ({task.capitalize()})', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / f'plot5_confusion_{task}.pdf', bbox_inches='tight', dpi=150)
    plt.savefig(output_dir / f'plot5_confusion_{task}.png', bbox_inches='tight', dpi=150)
    plt.close()


def plot_side_vs_patient(summary, task, output_dir):
    """
    Plot 6: KEY PLOT — Scatter of side-level AUC vs patient-level AUC.
    Shows how reporting methodology inflates performance.
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    task_configs = {k: v for k, v in summary.items() if v['task'] == task}

    for key, cfg in task_configs.items():
        side_auc = cfg['side_metrics']['auc']['mean']
        patient_auc = cfg['patient_metrics']['auc']['mean']
        side_std = cfg['side_metrics']['auc']['std']
        patient_std = cfg['patient_metrics']['auc']['std']

        color = COLORS[cfg['fusion']]
        marker = {'resnet18': 'o', 'resnet50': 's', 'efficientnet_b0': '^',
                  'densenet121': 'D', 'convnext_tiny': 'v', 'swin_tiny': 'p',
                  'vit_b16': '*'}.get(cfg['backbone'], 'o')

        ax.errorbar(side_auc, patient_auc, xerr=side_std, yerr=patient_std,
                    fmt=marker, color=color, markersize=10, capsize=3, alpha=0.8,
                    label=f"{BACKBONE_SHORT[cfg['backbone']]}_{cfg['fusion']}")

    # Diagonal reference line (y=x)
    lim = [0.5, 1.0]
    ax.plot(lim, lim, '--', color='gray', alpha=0.5, label='y=x (no gap)')

    ax.set_xlabel('Side-Level AUC (mean ± std)', fontsize=12)
    ax.set_ylabel('Patient-Level AUC (mean ± std)', fontsize=12)
    ax.set_title(f'Side-Level vs Patient-Level AUC — {task.capitalize()}', fontsize=14)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)

    # Legend outside
    ax.legend(fontsize=7, loc='lower right', ncol=2)

    plt.tight_layout()
    plt.savefig(output_dir / f'plot6_side_vs_patient_{task}.pdf', bbox_inches='tight', dpi=150)
    plt.savefig(output_dir / f'plot6_side_vs_patient_{task}.png', bbox_inches='tight', dpi=150)
    plt.close()


def plot_training_curves(all_results, summary, task, output_dir):
    """Plot 7: Training curves (loss/AUC) for one representative model per backbone."""
    # Pick bilateral fusion as representative
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    backbones_with_results = []
    for backbone in ALL_BACKBONES:
        key = (backbone, 'bilateral', task)
        if key in all_results and len(all_results[key]) > 0:
            backbones_with_results.append(backbone)

    colors = plt.cm.tab10(np.linspace(0, 1, len(backbones_with_results)))

    for idx, backbone in enumerate(backbones_with_results):
        key = (backbone, 'bilateral', task)
        # Use fold 0 history
        history = all_results[key][0].get('history', {})
        if not history:
            continue

        epochs = range(1, len(history.get('train_loss', [])) + 1)
        name = BACKBONE_SHORT[backbone]

        if 'train_loss' in history:
            axes[0].plot(epochs, history['train_loss'], '-', color=colors[idx], label=name, alpha=0.8)
        if 'val_auc' in history:
            axes[1].plot(epochs, history['val_auc'], '-', color=colors[idx], label=name, alpha=0.8)

    axes[0].set_ylabel('Train Loss')
    axes[0].set_title(f'Training Curves — Bilateral Fusion ({task.capitalize()})')
    axes[0].legend(ncol=4, fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Val AUC')
    axes[1].legend(ncol=4, fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / f'plot7_training_curves_{task}.pdf', bbox_inches='tight', dpi=150)
    plt.savefig(output_dir / f'plot7_training_curves_{task}.png', bbox_inches='tight', dpi=150)
    plt.close()


def plot_significance_matrix(stat_results, task, output_dir):
    """Plot 8: Significance matrix heatmap — pairwise p-values."""
    # Filter for side_auc wilcoxon tests in this task
    relevant = [r for r in stat_results if r['task'] == task and r['metric'] == 'side_auc']
    if not relevant:
        return

    # Get unique model names
    models = sorted(set([r['model_a'] for r in relevant] + [r['model_b'] for r in relevant]))
    n = len(models)
    model_idx = {m: i for i, m in enumerate(models)}

    # Build p-value matrix
    pval_matrix = np.ones((n, n))
    for r in relevant:
        i, j = model_idx[r['model_a']], model_idx[r['model_b']]
        pval_matrix[i, j] = r['p_value']
        pval_matrix[j, i] = r['p_value']

    fig, ax = plt.subplots(figsize=(max(8, n * 0.6), max(6, n * 0.5)))

    # Use log scale for better visualization
    with np.errstate(divide='ignore'):
        log_pvals = -np.log10(pval_matrix + 1e-10)

    im = ax.imshow(log_pvals, cmap='YlOrRd', aspect='auto')

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(models, rotation=90, fontsize=7)
    ax.set_yticklabels(models, fontsize=7)

    # Annotate with p-values and stars
    for i in range(n):
        for j in range(n):
            if i != j:
                p = pval_matrix[i, j]
                stars = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
                ax.text(j, i, f'{p:.3f}\n{stars}', ha='center', va='center', fontsize=6,
                        color='white' if log_pvals[i, j] > 1.5 else 'black')

    plt.colorbar(im, ax=ax, label='-log10(p-value)', shrink=0.8)
    ax.set_title(f'Pairwise Significance (Wilcoxon, Side AUC) — {task.capitalize()}')

    plt.tight_layout()
    plt.savefig(output_dir / f'plot8_significance_{task}.pdf', bbox_inches='tight', dpi=150)
    plt.savefig(output_dir / f'plot8_significance_{task}.png', bbox_inches='tight', dpi=150)
    plt.close()


def generate_all_plots(all_results, summary, stat_results, tasks, output_dir):
    """Generate all 8 plot types for each task."""
    plot_dir = output_dir / 'plots'
    plot_dir.mkdir(parents=True, exist_ok=True)

    for task in tasks:
        print(f"\n  Generating plots for {task}...")
        try:
            plot_grouped_bars(summary, task, plot_dir)
            print(f"    [1/8] Grouped bars")
        except Exception as e:
            print(f"    [1/8] Grouped bars FAILED: {e}")

        try:
            plot_radar(summary, task, plot_dir)
            print(f"    [2/8] Radar plot")
        except Exception as e:
            print(f"    [2/8] Radar FAILED: {e}")

        try:
            plot_boxplots(summary, task, plot_dir)
            print(f"    [3/8] Box plots")
        except Exception as e:
            print(f"    [3/8] Box plots FAILED: {e}")

        try:
            plot_heatmap(summary, task, plot_dir)
            print(f"    [4/8] Heatmap")
        except Exception as e:
            print(f"    [4/8] Heatmap FAILED: {e}")

        try:
            plot_confusion_matrices(all_results, summary, task, plot_dir)
            print(f"    [5/8] Confusion matrices")
        except Exception as e:
            print(f"    [5/8] Confusion matrices FAILED: {e}")

        try:
            plot_side_vs_patient(summary, task, plot_dir)
            print(f"    [6/8] Side vs Patient scatter")
        except Exception as e:
            print(f"    [6/8] Side vs Patient FAILED: {e}")

        try:
            plot_training_curves(all_results, summary, task, plot_dir)
            print(f"    [7/8] Training curves")
        except Exception as e:
            print(f"    [7/8] Training curves FAILED: {e}")

        try:
            plot_significance_matrix(stat_results, task, plot_dir)
            print(f"    [8/8] Significance matrix")
        except Exception as e:
            print(f"    [8/8] Significance matrix FAILED: {e}")


# =============================================================================
# Export Functions
# =============================================================================

def export_summary_csv(summary, output_dir):
    """Export summary_results.csv: model, fusion, task, metric, mean, std."""
    filepath = output_dir / 'summary_results.csv'
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['backbone', 'fusion', 'task', 'level', 'metric', 'mean', 'std', 'n_params'])

        for key, cfg in sorted(summary.items()):
            for level, level_key in [('side', 'side_metrics'), ('patient', 'patient_metrics')]:
                for metric in ['auc', 'acc', 'f1', 'sensitivity', 'specificity', 'precision']:
                    writer.writerow([
                        cfg['backbone'], cfg['fusion'], cfg['task'], level, metric,
                        f"{cfg[level_key][metric]['mean']:.6f}",
                        f"{cfg[level_key][metric]['std']:.6f}",
                        cfg['n_params'],
                    ])
    print(f"  Saved: {filepath}")


def export_per_fold_csv(all_results, output_dir):
    """Export per_fold_results.csv with all metrics for each fold."""
    filepath = output_dir / 'per_fold_results.csv'
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['backbone', 'fusion', 'task', 'fold', 'level',
                         'auc', 'acc', 'f1', 'sensitivity', 'specificity', 'precision'])

        for key, config_results in sorted(all_results.items()):
            backbone, fusion, task = key
            for fold_res in config_results:
                for level, level_key in [('side', 'side_metrics'), ('patient', 'patient_metrics')]:
                    m = fold_res[level_key]
                    writer.writerow([
                        backbone, fusion, task, fold_res['fold'], level,
                        f"{m['auc']:.6f}", f"{m['acc']:.6f}", f"{m['f1']:.6f}",
                        f"{m['sensitivity']:.6f}", f"{m['specificity']:.6f}",
                        f"{m['precision']:.6f}",
                    ])
    print(f"  Saved: {filepath}")


def export_predictions_csv(all_results, output_dir):
    """Export per_case_predictions.csv with all individual predictions."""
    filepath = output_dir / 'per_case_predictions.csv'
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['backbone', 'fusion', 'task', 'fold', 'patient_id',
                         'true_left', 'pred_left', 'true_right', 'pred_right',
                         'left_correct', 'right_correct', 'patient_correct',
                         'prob_left', 'prob_right'])

        for key, config_results in sorted(all_results.items()):
            backbone, fusion, task = key
            for fold_res in config_results:
                for pred in fold_res['predictions']:
                    writer.writerow([
                        backbone, fusion, task, fold_res['fold'], pred['patient_id'],
                        pred['true_left'], pred['pred_left'],
                        pred['true_right'], pred['pred_right'],
                        pred['left_correct'], pred['right_correct'], pred['patient_correct'],
                        json.dumps(pred['prob_left']),
                        json.dumps(pred['prob_right']),
                    ])
    print(f"  Saved: {filepath}")


def export_statistical_tests_csv(stat_results, output_dir):
    """Export statistical_tests.csv."""
    filepath = output_dir / 'statistical_tests.csv'
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['task', 'model_a', 'model_b', 'metric', 'test',
                         'statistic', 'p_value', 'significant_005', 'mean_a', 'mean_b'])
        for r in stat_results:
            writer.writerow([
                r['task'], r['model_a'], r['model_b'], r['metric'], r['test'],
                f"{r['statistic']:.6f}", f"{r['p_value']:.6f}", r['significant_005'],
                f"{r['mean_a']:.6f}", f"{r['mean_b']:.6f}",
            ])
    print(f"  Saved: {filepath}")


def export_json_results(all_results, summary, stat_results, output_dir):
    """Export complete results as JSON for programmatic access."""
    # Convert tuple keys to strings for JSON serialization
    json_summary = {}
    for key, val in summary.items():
        str_key = f"{key[0]}_{key[1]}_{key[2]}"
        json_summary[str_key] = val

    json_all = {}
    for key, val in all_results.items():
        str_key = f"{key[0]}_{key[1]}_{key[2]}"
        # Remove non-serializable items
        clean_val = []
        for fold_res in val:
            clean_fold = {k: v for k, v in fold_res.items() if k != 'model'}
            clean_val.append(clean_fold)
        json_all[str_key] = clean_val

    result = {
        'summary': json_summary,
        'statistical_tests': stat_results,
        'per_fold': json_all,
    }

    filepath = output_dir / 'benchmark_results.json'
    with open(filepath, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    print(f"  Saved: {filepath}")


def print_summary_table(summary, task):
    """Print a formatted comparison table."""
    task_configs = {k: v for k, v in summary.items() if v['task'] == task}
    sorted_configs = sorted(task_configs.items(),
                            key=lambda x: x[1]['side_metrics']['auc']['mean'], reverse=True)

    print(f"\n{'='*100}")
    print(f"BENCHMARK RESULTS — {task.upper()}")
    print(f"{'='*100}")

    header = (f"{'Model':<25} {'Fusion':<12} "
              f"{'Side AUC':>12} {'Side ACC':>12} {'Side F1':>12} "
              f"{'Pat AUC':>12} {'Pat ACC':>12} {'Params':>12}")
    print(header)
    print('-' * 100)

    for key, cfg in sorted_configs:
        sm = cfg['side_metrics']
        pm = cfg['patient_metrics']
        name = BACKBONE_SHORT[cfg['backbone']]
        print(f"{name:<25} {cfg['fusion']:<12} "
              f"{sm['auc']['mean']:>5.4f}±{sm['auc']['std']:.3f} "
              f"{sm['acc']['mean']:>5.4f}±{sm['acc']['std']:.3f} "
              f"{sm['f1']['mean']:>5.4f}±{sm['f1']['std']:.3f} "
              f"{pm['auc']['mean']:>5.4f}±{pm['auc']['std']:.3f} "
              f"{pm['acc']['mean']:>5.4f}±{pm['acc']['std']:.3f} "
              f"{cfg['n_params']:>12,}")


# =============================================================================
# Main Pipeline
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Comprehensive Mammography Benchmark')
    parser.add_argument('--data_root', type=str, default=None, help='Path to cmmd_data directory')
    parser.add_argument('--output_dir', type=str, default='./experiments/benchmark',
                        help='Output directory for results')
    parser.add_argument('--models', type=str, default='all',
                        help='Comma-separated backbones or "all"')
    parser.add_argument('--fusions', type=str, default='all',
                        help='Comma-separated fusions or "all"')
    parser.add_argument('--tasks', type=str, default='both',
                        choices=['diagnosis', 'birads', 'both'],
                        help='Task(s) to evaluate')
    parser.add_argument('--folds', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--epochs', type=int, default=50, help='Max epochs per fold')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--patience', type=int, default=15, help='Early stopping patience')
    parser.add_argument('--image_size', type=int, default=384, help='Input image size')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--plots_only', action='store_true',
                        help='Only generate plots from saved results')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from saved results, skip completed configs')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse model/fusion selections
    if args.models == 'all':
        backbones = ALL_BACKBONES
    else:
        backbones = [b.strip() for b in args.models.split(',')]
        for b in backbones:
            assert b in ALL_BACKBONES, f"Unknown backbone: {b}. Choose from: {ALL_BACKBONES}"

    if args.fusions == 'all':
        fusions = ALL_FUSIONS
    else:
        fusions = [f.strip() for f in args.fusions.split(',')]
        for f in fusions:
            assert f in ALL_FUSIONS, f"Unknown fusion: {f}. Choose from: {ALL_FUSIONS}"

    if args.tasks == 'both':
        tasks = ['diagnosis', 'birads']
    else:
        tasks = [args.tasks]

    # Plots-only mode
    if args.plots_only:
        print("Loading saved results for plot generation...")
        results_file = output_dir / 'benchmark_results.json'
        if not results_file.exists():
            print(f"ERROR: {results_file} not found. Run benchmark first.")
            return

        with open(results_file) as f:
            saved = json.load(f)

        # Reconstruct summary and all_results with tuple keys
        summary = {}
        for str_key, val in saved['summary'].items():
            parts = str_key.rsplit('_', 2)
            # Handle backbone names with underscores
            task = parts[-1]
            fusion = parts[-2]
            backbone = '_'.join(parts[:-2])
            summary[(backbone, fusion, task)] = val

        all_results = {}
        for str_key, val in saved.get('per_fold', {}).items():
            parts = str_key.rsplit('_', 2)
            task = parts[-1]
            fusion = parts[-2]
            backbone = '_'.join(parts[:-2])
            all_results[(backbone, fusion, task)] = val

        stat_results = saved.get('statistical_tests', [])

        generate_all_plots(all_results, summary, stat_results, tasks, output_dir)
        print("\nPlots generated!")
        return

    # Full benchmark mode
    if args.data_root is None:
        print("ERROR: --data_root is required for training. Use --plots_only to generate plots.")
        return

    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    device = args.device

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 70)
    print("COMPREHENSIVE MAMMOGRAPHY BENCHMARK")
    print("=" * 70)
    print(f"Backbones: {backbones}")
    print(f"Fusions:   {fusions}")
    print(f"Tasks:     {tasks}")
    print(f"Folds:     {args.folds}")
    print(f"Epochs:    {args.epochs}")
    print(f"Image:     {args.image_size}×{args.image_size}")
    print(f"Recipe:    AdamW(lr={args.lr}, wd=0.1), CosineAnnealing, plain CE")
    print(f"Output:    {output_dir}")
    print("=" * 70)

    # Total configurations
    configs = []
    for backbone in backbones:
        for fusion in fusions:
            # ViT + crossview degrades to bilateral (no spatial maps)
            if backbone == 'vit_b16' and fusion == 'crossview':
                print(f"  NOTE: {backbone}+crossview will use bilateral fusion (ViT has no spatial maps)")
            configs.append((backbone, fusion))

    total_runs = len(configs) * len(tasks) * args.folds
    print(f"\nTotal training runs: {len(configs)} configs × {len(tasks)} tasks × {args.folds} folds = {total_runs}")

    # Load existing results if resuming
    existing_results = {}
    if args.resume:
        results_file = output_dir / 'benchmark_results.json'
        if results_file.exists():
            with open(results_file) as f:
                saved = json.load(f)
            for str_key, val in saved.get('per_fold', {}).items():
                parts = str_key.rsplit('_', 2)
                task_name = parts[-1]
                fusion_name = parts[-2]
                backbone_name = '_'.join(parts[:-2])
                existing_results[(backbone_name, fusion_name, task_name)] = val
            print(f"  Loaded {len(existing_results)} existing config results")

    all_results = {}

    failed_configs = []
    skipped_configs = []

    for task in tasks:
        print(f"\n{'#'*70}")
        print(f"# TASK: {task.upper()}")
        print(f"{'#'*70}")

        try:
            # Build samples for this task
            data_root = Path(args.data_root)
            samples, load_report = build_fourview_samples(
                data_root, task=task, return_report=True
            )
            print(f"\nLoaded {len(samples)} patients with all 4 views")
            print(format_missing_label_report(load_report))
            dataset_statistics(samples, task)

            if len(samples) == 0:
                print(f"\n  ERROR: No samples found for task '{task}'. Skipping entire task.")
                failed_configs.extend([(b, f, task) for b, f in configs])
                continue

            # Create folds (same for all configs within a task)
            folds = create_stratified_folds(samples, n_folds=args.folds, seed=args.seed)
            print(f"\n{args.folds}-Fold CV splits:")
            for i, (train_idx, test_idx) in enumerate(folds):
                print(f"  Fold {i+1}: {len(train_idx)} train / {len(test_idx)} test")

        except Exception as e:
            print(f"\n  ERROR: Failed to prepare data for task '{task}': {e}")
            import traceback
            traceback.print_exc()
            print(f"  Skipping entire task '{task}', moving to next task...")
            failed_configs.extend([(b, f, task) for b, f in configs])
            continue

        # Run each configuration
        for backbone, fusion in configs:
            config_key = (backbone, fusion, task)

            # Skip if already completed (resume mode)
            if config_key in existing_results:
                print(f"\n  SKIP: {backbone}_{fusion}_{task} (already completed)")
                all_results[config_key] = existing_results[config_key]
                skipped_configs.append(config_key)
                continue

            try:
                fold_results = run_single_config(
                    backbone, fusion, task, samples, folds, args, device, output_dir
                )
                if fold_results is not None:
                    all_results[config_key] = fold_results
                else:
                    print(f"\n  WARNING: {backbone}_{fusion}_{task} returned no results (all folds failed)")
                    failed_configs.append(config_key)
            except Exception as e:
                print(f"\n  ERROR: {backbone}_{fusion}_{task} failed: {e}")
                import traceback
                traceback.print_exc()
                failed_configs.append(config_key)
                # Clean up GPU memory after failure
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            # Save intermediate results after each config (so we never lose progress)
            try:
                interim_summary = aggregate_results(all_results)
                export_json_results(all_results, interim_summary, [], output_dir)
                print(f"  [Checkpoint saved: {len(all_results)} configs completed so far]")
            except Exception:
                pass

    # === Final Analysis (protected against partial failures) ===
    if not all_results:
        print(f"\n{'='*70}")
        print("ERROR: No configurations completed successfully. Nothing to report.")
        print(f"{'='*70}")
        return

    print(f"\n\n{'='*70}")
    print("AGGREGATING RESULTS")
    print(f"{'='*70}")
    print(f"  Successful configs: {len(all_results)}")
    if failed_configs:
        print(f"  Failed configs: {len(failed_configs)}")
        for fc in failed_configs:
            print(f"    - {fc[0]}_{fc[1]}_{fc[2]}")

    try:
        summary = aggregate_results(all_results)
    except Exception as e:
        print(f"  ERROR aggregating results: {e}")
        # Try to at least save raw results
        try:
            export_json_results(all_results, {}, [], output_dir)
            print(f"  Raw results saved to {output_dir}/benchmark_results.json")
        except Exception:
            pass
        return

    # Print summary tables
    for task in tasks:
        try:
            print_summary_table(summary, task)
        except Exception as e:
            print(f"  ERROR printing summary for {task}: {e}")

    # Statistical tests
    print(f"\n{'='*70}")
    print("STATISTICAL TESTS")
    print(f"{'='*70}")
    try:
        stat_results = run_statistical_tests(all_results, summary)
        sig_count = sum(1 for r in stat_results if r['significant_005'])
        print(f"  {len(stat_results)} pairwise tests, {sig_count} significant at p<0.05")
    except Exception as e:
        print(f"  ERROR in statistical tests: {e}")
        stat_results = []

    # Export (each export is independent — if one fails, others still run)
    print(f"\n{'='*70}")
    print("EXPORTING RESULTS")
    print(f"{'='*70}")

    for export_fn, export_name in [
        (lambda: export_summary_csv(summary, output_dir), 'summary_results.csv'),
        (lambda: export_per_fold_csv(all_results, output_dir), 'per_fold_results.csv'),
        (lambda: export_predictions_csv(all_results, output_dir), 'per_case_predictions.csv'),
        (lambda: export_statistical_tests_csv(stat_results, output_dir), 'statistical_tests.csv'),
        (lambda: export_json_results(all_results, summary, stat_results, output_dir), 'benchmark_results.json'),
    ]:
        try:
            export_fn()
        except Exception as e:
            print(f"  ERROR exporting {export_name}: {e}")

    # Generate plots
    print(f"\n{'='*70}")
    print("GENERATING PLOTS")
    print(f"{'='*70}")
    try:
        generate_all_plots(all_results, summary, stat_results, tasks, output_dir)
    except Exception as e:
        print(f"  ERROR generating plots: {e}")
        import traceback
        traceback.print_exc()

    # Final summary
    print(f"\n{'='*70}")
    print("BENCHMARK COMPLETE")
    print(f"{'='*70}")
    print(f"Results saved to: {output_dir}")
    print(f"  Successful: {len(all_results)} configs")
    if failed_configs:
        print(f"  Failed:     {len(failed_configs)} configs")
    if skipped_configs:
        print(f"  Skipped:    {len(skipped_configs)} configs (resumed)")
    print(f"  Files:")
    print(f"    - summary_results.csv")
    print(f"    - per_fold_results.csv")
    print(f"    - per_case_predictions.csv")
    print(f"    - statistical_tests.csv")
    print(f"    - benchmark_results.json")
    print(f"    - plots/ (8 plot types × {len(tasks)} tasks)")


if __name__ == '__main__':
    main()
