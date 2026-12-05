import hashlib
from pathlib import Path

import pytest

from service import models


def test_bundled_opengost_weights_match_runtime_checksum():
    filename, expected = models.OPENGOST_REC
    asset = Path(__file__).resolve().parents[2] / "models" / filename
    assert models.digest(asset) == expected


def test_select_opengost_and_verify_its_own_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    assets = {"det": "det", "rec": "rec", "cls": "cls"}
    monkeypatch.setattr(models, "MODEL_FILES", {
        k: (name, hashlib.sha256(name.encode()).hexdigest()) for k, name in assets.items()
    })
    for name in assets.values():
        (tmp_path / name).write_bytes(name.encode())
    (tmp_path / models.DICT_NAME).write_text("Я\n")
    monkeypatch.setattr(models, "OPENGOST_REC", ("font.onnx", hashlib.sha256(b"trained").hexdigest()))
    monkeypatch.setenv("RAPIDOCR_RECOGNIZER", "opengost")
    assert models.manifest_path() == tmp_path / "manifest.opengost.json"
    with pytest.raises(FileNotFoundError):
        models.rapidocr_params()
    (tmp_path / "font.onnx").write_bytes(b"trained")
    assert models.rapidocr_params()["Rec.model_path"] == str(tmp_path / "font.onnx")
    (tmp_path / "font.onnx").write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA256"):
        models.rapidocr_params()
    monkeypatch.delenv("RAPIDOCR_RECOGNIZER")
    assert models.rapidocr_params()["Rec.model_path"] == str(tmp_path / "rec")
    assert models.manifest_path() == tmp_path / "manifest.local.json"
    monkeypatch.setenv("RAPIDOCR_RECOGNIZER", "typo")
    with pytest.raises(ValueError, match="Unknown"):
        models.paths()
