"""Tests for NOETOME bounded local transformer pruning / surgery pass."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "bin" / "noetome.py"


def _has_torch_and_transformers() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def _run_cli(*args: str) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(LAUNCHER), *args],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc.returncode, json.loads(proc.stdout)


def _create_tiny_qwen2(model_dir: Path) -> Path:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    model.save_pretrained(str(model_dir), safe_serialization=True)
    return model_dir


def test_surgery_validate_rejects_remote_uri_without_torch(tmp_path: Path):
    spec = tmp_path / "bad.json"
    spec.write_text(json.dumps({
        "operation": "prune_layers",
        "model_dir": "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "drop_layers": [1],
    }), encoding="utf-8")
    code, res = _run_cli("surgery", "validate", "--spec", str(spec))
    assert code == 2
    assert res["schema"] == "noetome.error.v1"
    assert "remote URI forbidden" in res["error"]["message"]


def test_surgery_validate_offline_stdlib_only(tmp_path: Path):
    model_dir = tmp_path / "fake_hf"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen2",
        "num_hidden_layers": 4,
        "intermediate_size": 64,
    }), encoding="utf-8")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({
        "operation": "prune_mlp_channels",
        "model_dir": str(model_dir),
        "target_intermediate_size": 48,
    }), encoding="utf-8")
    code, res = _run_cli("surgery", "validate", "--spec", str(spec))
    assert code == 0
    assert res["schema"] == "noetome.surgery-validation.v1"
    assert res["valid"] is True
    assert res["execution_performed"] is False
    assert res["num_hidden_layers"] == 4
    assert res["intermediate_size"] == 64


@pytest.mark.skipif(not _has_torch_and_transformers(), reason="torch/transformers not installed")
def test_prune_layers_and_reload(tmp_path: Path):
    import torch
    from transformers import AutoModelForCausalLM

    model_dir = _create_tiny_qwen2(tmp_path / "base_model")
    spec = tmp_path / "prune_layers.json"
    spec.write_text(json.dumps({
        "operation": "prune_layers",
        "model_dir": str(model_dir),
        "drop_count": 1,
        "calibration_token_ids": [[1, 2, 3, 4, 5], [6, 7, 8, 9]],
        "cpu_threads": 2,
    }), encoding="utf-8")

    out_dir = tmp_path / "run_layers"
    code, res = _run_cli("surgery", "run", "--spec", str(spec), "--output-dir", str(out_dir))
    assert code == 0, res
    assert res["status"] == "completed"
    surgery = res["surgery"]
    assert surgery["details"]["layers_before"] == 4
    assert surgery["details"]["layers_after"] == 3
    assert surgery["params_after"] < surgery["params_before"]
    assert (out_dir / "result.json").is_file()

    reloaded = AutoModelForCausalLM.from_pretrained(surgery["output_model_dir"], local_files_only=True)
    assert reloaded.config.num_hidden_layers == 3
    with torch.no_grad():
        logits = reloaded(input_ids=torch.tensor([[1, 2, 3]])).logits
    assert tuple(logits.shape) == (1, 3, 128)


@pytest.mark.skipif(not _has_torch_and_transformers(), reason="torch/transformers not installed")
def test_prune_mlp_channels_and_screen_and_prune(tmp_path: Path):
    import torch
    from transformers import AutoModelForCausalLM

    model_dir = _create_tiny_qwen2(tmp_path / "base_model")

    # 1. Structured MLP channel width pruning (64 -> 48)
    spec_mlp = tmp_path / "prune_mlp.json"
    spec_mlp.write_text(json.dumps({
        "operation": "prune_mlp_channels",
        "model_dir": str(model_dir),
        "target_intermediate_size": 48,
        "calibration_token_ids": [[1, 2, 3, 4], [5, 6, 7, 8]],
        "cpu_threads": 2,
    }), encoding="utf-8")
    out_mlp = tmp_path / "run_mlp"
    code, res = _run_cli("surgery", "run", "--spec", str(spec_mlp), "--output-dir", str(out_mlp))
    assert code == 0, res
    assert res["status"] == "completed"
    assert res["surgery"]["details"]["intermediate_after"] == 48
    assert res["surgery"]["params_after"] < res["surgery"]["params_before"]

    reloaded_mlp = AutoModelForCausalLM.from_pretrained(res["surgery"]["output_model_dir"], local_files_only=True)
    assert reloaded_mlp.config.intermediate_size == 48
    with torch.no_grad():
        logits = reloaded_mlp(input_ids=torch.tensor([[1, 2, 3]])).logits
    assert tuple(logits.shape) == (1, 3, 128)

    # 2. NOETOME KEEP/DROP contrast screening + MLP pruning (64 -> 56)
    spec_screen = tmp_path / "screen_prune.json"
    spec_screen.write_text(json.dumps({
        "operation": "screen_and_prune_mlp",
        "model_dir": str(model_dir),
        "keep_token_ids": [[1, 2, 3, 4], [2, 4, 6, 8]],
        "drop_token_ids": [[10, 20, 30, 40], [11, 21, 31, 41]],
        "drop_channels_per_layer": 8,
        "cpu_threads": 2,
    }), encoding="utf-8")
    out_screen = tmp_path / "run_screen"
    code2, res2 = _run_cli("surgery", "run", "--spec", str(spec_screen), "--output-dir", str(out_screen))
    assert code2 == 0, res2
    assert res2["status"] == "completed"
    assert res2["surgery"]["details"]["intermediate_after"] == 56
    assert len(res2["surgery"]["details"]["per_layer"]) == 4

    reloaded_screen = AutoModelForCausalLM.from_pretrained(res2["surgery"]["output_model_dir"], local_files_only=True)
    assert reloaded_screen.config.intermediate_size == 56
    with torch.no_grad():
        logits2 = reloaded_screen(input_ids=torch.tensor([[4, 5, 6]])).logits
    assert tuple(logits2.shape) == (1, 3, 128)


def test_kp15_noetome_bridge_surgery_validate_and_run(tmp_path: Path):
    kp15_root = ROOT.parents[1]
    if not (kp15_root / "bridge" / "engine_bridge.py").is_file():
        pytest.skip("KP15-SUITE parent bridge not present")
    if str(kp15_root) not in sys.path:
        sys.path.insert(0, str(kp15_root))
    from bridge.engine_bridge import NoetomeBridge

    bridge = NoetomeBridge(timeout=60)
    fake_hf = tmp_path / "fake_hf"
    fake_hf.mkdir()
    (fake_hf / "config.json").write_text(json.dumps({
        "model_type": "qwen2",
        "num_hidden_layers": 4,
        "intermediate_size": 64,
    }), encoding="utf-8")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({
        "operation": "prune_mlp_channels",
        "model_dir": str(fake_hf),
        "target_intermediate_size": 48,
    }), encoding="utf-8")
    v = bridge.surgery_validate(spec)
    assert v["schema"] == "noetome.surgery-validation.v1"
    assert v["valid"] is True

    if _has_torch_and_transformers():
        real_hf = _create_tiny_qwen2(tmp_path / "real_hf")
        run_spec = tmp_path / "run_spec.json"
        run_spec.write_text(json.dumps({
            "operation": "prune_mlp_channels",
            "model_dir": str(real_hf),
            "target_intermediate_size": 48,
            "cpu_threads": 2,
        }), encoding="utf-8")
        res = bridge.surgery_run(run_spec, tmp_path / "bridge_out", timeout_seconds=120.0)
        assert res["schema"] == "noetome.surgery-result.v1"
        assert res["status"] == "completed"
        assert res["surgery"]["details"]["intermediate_after"] == 48
