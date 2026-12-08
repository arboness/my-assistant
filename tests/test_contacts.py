import json
from pathlib import Path

import pytest

from my_assistant.contacts import ContactBook, normalize_name

EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "contacts.example.json"


def test_normalize_name():
    assert normalize_name("a mi Mamá") == "mama"
    assert normalize_name("  Lucía. ") == "lucia"
    assert normalize_name("al jefe") == "jefe"


def test_example_book_finds_by_name_alias_and_accents():
    book = ContactBook.load(EXAMPLE)
    assert len(book) >= 3
    assert book.find("mamá").email == "mama@example.com"
    assert book.find("mi madre").name == "Mamá"
    assert book.find("LUCIA").name == "Lucía"
    assert book.find("el jefe").name == "Pedro"
    assert book.find("desconocido") is None
    assert book.find("") is None


def test_load_uses_fallback_then_empty(tmp_path):
    missing = tmp_path / "no.json"
    assert len(ContactBook.load(missing, fallback=EXAMPLE)) > 0
    assert len(ContactBook.load(missing)) == 0


def test_load_rejects_bad_format(tmp_path):
    bad = tmp_path / "contacts.json"
    bad.write_text(json.dumps([{"name": "x"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        ContactBook.load(bad)
