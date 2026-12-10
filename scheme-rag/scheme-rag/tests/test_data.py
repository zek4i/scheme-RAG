import json
import shutil

import pytest

from schemerag.config import SCHEMES_DIR, SECTIONS
from schemerag.data import load_chunks


def test_bundled_corpus_is_complete():
    chunks = load_chunks()
    schemes = {c.scheme_id for c in chunks}
    langs = {c.lang for c in chunks}
    assert len(chunks) == len(schemes) * len(langs) * len(SECTIONS)
    assert len({c.id for c in chunks}) == len(chunks)
    assert langs == {"en", "hi", "te"}


def test_missing_section_is_rejected(tmp_path):
    shutil.copy(SCHEMES_DIR / "apy.json", tmp_path / "apy.json")
    raw = json.loads((tmp_path / "apy.json").read_text(encoding="utf-8"))
    del raw["languages"]["hi"]["documents"]
    (tmp_path / "apy.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="missing 'documents'"):
        load_chunks(tmp_path)


def test_empty_directory_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path)
