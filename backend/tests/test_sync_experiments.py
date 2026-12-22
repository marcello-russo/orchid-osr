"""Test for sync_experiments._is_essential — filters files for HF sync."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.hf.sync import _is_essential


def test_essential_json():
    """results.json must be synced."""
    assert _is_essential("exp3_sphor_resnet18/results.json") is True


def test_essential_config_json():
    """config.json must be synced."""
    assert _is_essential("exp3_sphor_resnet18/config.json") is True


def test_essential_ncd_results():
    """ncd_results.json must be synced."""
    assert _is_essential("exp3_sphor_resnet18/ncd_results.json") is True


def test_essential_osr_results():
    """osr_results.json must be synced."""
    assert _is_essential("exp3_sphor_resnet18/osr_results.json") is True


def test_essential_embeddings_npy():
    """Embedding .npy files must be synced (needed for latent space viewer)."""
    assert _is_essential("exp3_sphor_resnet18/embeddings/tsne_2d.npy") is True


def test_essential_embeddings_labels():
    """Embedding labels.npy must be synced."""
    assert _is_essential("exp3_sphor_resnet18/embeddings/labels.npy") is True


def test_essential_embeddings_metadata():
    """Embedding metadata.json must be synced."""
    assert _is_essential("exp3_sphor_resnet18/embeddings/metadata.json") is True


def test_best_fold_pt_weights():
    """Best-fold serving weights ARE synced (classify needs them on VPS)."""
    assert _is_essential("exp3_sphor_resnet18/best_fold_0.pt") is True
    assert _is_essential("exp3_sphor_resnet18/last_ckpt.pt") is False


def test_adapter_safetensors():
    """LoRA adapter files ARE synced (needed to load DINOv2 serving weights)."""
    assert _is_essential("exp3_sphor_resnet18/best_fold_0_adapter/adapter_model.safetensors") is True


def test_skip_ncd_figures():
    """PNG figures from NCD analysis must NOT be synced."""
    assert _is_essential("exp3_sphor_resnet18/ncd_figures/tsne.png") is False


def test_skip_old_prefix():
    """Files under 'old/' prefix must NOT be synced."""
    assert _is_essential("old/exp1_ce/results.json") is False


def test_skip_cache_dir():
    """Files under '.cache/' must NOT be synced."""
    assert _is_essential("exp3_sphor_resnet18/.cache/something.json") is False


def test_ncd_comparison_json():
    """Root-level ncd_comparison.json must be synced."""
    assert _is_essential("ncd_comparison.json") is True


@pytest.mark.parametrize(
    "path",
    [
        "exp6_ce/exp6_clean_split_resnet18/results.json",
        "exp7_supcon/exp7_supcon_dinov2_small/best_fold_4.pt",
        "exp8_sphor/exp8_sphor_convnext_tiny/config.json",
        "exp9_ncd/exp9_ncd_resnet18/ncd_results.json",
        "legacy/exp5_sphor_ncd/exp5_sphor_ncd_dinov2_small/results.json",
    ],
)
def test_skip_legacy_roots(path):
    """Le radici legacy si appiattiscono in cartelle che l'API non espone mai."""
    assert _is_essential(path) is False


def test_current_roots_are_still_synced():
    """exp4/exp5 del repo modelli hanno nomi correnti e restano essenziali."""
    assert _is_essential("exp5_sphor_ncd/exp5_sphor_ncd_dinov2_small/results.json") is True
    assert _is_essential("exp4_sphor_ncd/exp4_sphor_ncd_dinov2_small/config.json") is True
