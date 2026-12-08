from datetime import date

import pytest

from my_assistant.assistant.fields import is_email, normalize_phone, parse_date, parse_time, prepare_fields
from my_assistant.contacts import Contact, ContactBook

TODAY = date(2026, 12, 8)  # martes


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hoy", "2026-12-08"),
        ("mañana", "2026-12-09"),
        ("pasado mañana", "2026-12-10"),
        ("mañana por la mañana", "2026-12-09"),
        ("el viernes", "2026-12-11"),
        ("el próximo martes", "2026-12-15"),  # mismo día de la semana -> la semana siguiente
        ("15 de diciembre", "2026-12-15"),
        ("3 de enero", "2027-01-03"),  # ya pasó este año -> el siguiente
        ("1 de marzo de 2027", "2027-03-01"),
        ("15/12", "2026-12-15"),
        ("1/1/2027", "2027-01-01"),
        ("2026-12-20", "2026-12-20"),
        ("dentro de 3 días", "2026-12-11"),
        ("la semana que viene", "2026-12-15"),
        ("este fin de semana", "2026-12-12"),
    ],
)
def test_parse_date(text, expected):
    assert parse_date(text, TODAY) == expected


@pytest.mark.parametrize("text", ["", "cuando puedas", "31/02", "30 de febrero"])
def test_parse_date_invalid(text):
    assert parse_date(text, TODAY) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a las cinco", "17:00"),  # 1-7 sin «de la mañana» -> tarde
        ("a las 5", "17:00"),
        ("a las cinco y media", "17:30"),
        ("a las tres y cuarto", "15:15"),
        ("a las ocho menos cuarto", "07:45"),
        ("a las 10 de la mañana", "10:00"),
        ("a las 7 de la mañana", "07:00"),
        ("a las 9 de la noche", "21:00"),
        ("a las once", "11:00"),
        ("17:30", "17:30"),
        ("05:00", "05:00"),  # HH:MM es explícito (lo que envía <input type=time>)
        ("las 18h", "18:00"),
        ("mediodía", "12:00"),
    ],
)
def test_parse_time(text, expected):
    assert parse_time(text) == expected


@pytest.mark.parametrize("text", ["", "pronto", "a las 25:00"])
def test_parse_time_invalid(text):
    assert parse_time(text) is None


def test_email_and_phone():
    assert is_email("ana.lopez+trabajo@empresa.es")
    assert not is_email("ana")
    assert not is_email("ana@")
    assert normalize_phone("600 11 22 33") == "34600112233"
    assert normalize_phone("+34 600-112-233") == "34600112233"
    assert normalize_phone("0034 600112233") == "34600112233"
    assert normalize_phone("123") is None


@pytest.fixture()
def book():
    return ContactBook([
        Contact("Mamá", "mama@example.com", "+34 600 000 001", ("madre",)),
        Contact("Lucía", "", "600000005"),
        Contact("Pedro", "pedro@example.com", ""),
    ])


def test_email_resolves_contact(book):
    p = prepare_fields("send_email", {"to": "mi madre", "subject": "cena", "body": ""}, book, TODAY)
    assert p.fields["to"] == "mama@example.com"
    assert p.fields["to_name"] == "Mamá"
    assert p.missing == []


def test_email_unknown_contact_is_missing(book):
    p = prepare_fields("send_email", {"to": "rosa", "subject": "hola", "body": ""}, book, TODAY)
    assert p.fields["to"] == "" and p.fields["to_name"] == "rosa"
    assert p.missing == ["to"]
    assert any("rosa" in w for w in p.warnings)


def test_email_keeps_valid_address_and_strips_header_newlines(book):
    p = prepare_fields("send_email", {"to": "x@y.com", "subject": "a\nBcc: z@z.com", "body": "b"}, book, TODAY)
    assert p.fields["to"] == "x@y.com"
    assert "\n" not in p.fields["subject"]


def test_event_normalizes_date_and_time(book):
    p = prepare_fields("create_event", {"title": "dentista", "date": "mañana", "time": "a las cinco"}, book, TODAY)
    assert p.fields == {"title": "dentista", "date": "2026-12-09", "time": "17:00"}
    assert p.missing == [] and p.warnings == []


def test_event_is_idempotent(book):
    once = prepare_fields("create_event", {"title": "x", "date": "el viernes", "time": "a las 9"}, book, TODAY)
    twice = prepare_fields("create_event", once.fields, book, TODAY)
    assert twice.fields == once.fields


def test_event_bad_date_is_missing(book):
    p = prepare_fields("create_event", {"title": "cena", "date": "cuando puedas", "time": ""}, book, TODAY)
    assert p.missing == ["date"]
    assert p.warnings


def test_event_past_date_warns(book):
    p = prepare_fields("create_event", {"title": "cena", "date": "2026-12-01", "time": ""}, book, TODAY)
    assert any("pasado" in w for w in p.warnings)


def test_whatsapp_resolves_phone(book):
    p = prepare_fields("send_whatsapp", {"to": "lucía", "message": "ya voy"}, book, TODAY)
    assert p.fields == {"to": "Lucía", "phone": "34600000005", "message": "ya voy"}
    assert p.missing == []


def test_whatsapp_accepts_phone_as_recipient(book):
    p = prepare_fields("send_whatsapp", {"to": "611 22 33 44", "message": "hola"}, book, TODAY)
    assert p.fields["phone"] == "34611223344"


def test_whatsapp_without_phone_still_valid_but_warns(book):
    p = prepare_fields("send_whatsapp", {"to": "pedro", "message": "hola"}, book, TODAY)
    assert p.fields["phone"] == ""
    assert p.missing == []
    assert p.warnings


def test_whatsapp_without_message_is_missing(book):
    assert prepare_fields("send_whatsapp", {"to": "mamá", "message": ""}, book, TODAY).missing == ["message"]
