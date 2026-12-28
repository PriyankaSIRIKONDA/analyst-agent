"""Find and mask personal data in values.

Two signals, used together by policy.py:

* the column: its name is on the personal-data list (``email``, ``phone``, ``iban``...), and
* the value: a text that looks like an email address, a phone number, an IBAN or a card number.

Only text is scanned. Numbers and dates are left alone, so totals and order numbers survive.
Names of people are not masked by default ("our 5 best customers" is a normal question): add the
column to PII_COLUMNS to hide them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

DEFAULT_PII_COLUMNS = frozenset({
    "email", "email_address", "e_mail", "mail", "phone", "phone_number", "telephone", "mobile",
    "address", "street", "street_address", "postal_address", "iban", "bic", "card_number",
    "credit_card", "ssn", "social_security_number", "passport", "passport_number", "tax_id",
    "birth_date", "birthdate", "date_of_birth", "dob", "ip_address", "password", "password_hash",
})

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
_CARD = re.compile(r"(?<![\w.,])\d(?:[ -]?\d){12,18}(?![\w.,]?\d)")
# International (+33 6 12 34 56 78) or a national number starting with 0 and at least 9 digits.
_PHONE = re.compile(
    r"(?<![\w.,+-])(?:\+\d{1,3}[ .-]?(?:\(0\)[ .-]?)?|0)\d(?:[ .-]?\d){7,11}(?![\w-])"
)


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def _iban_ok(text: str) -> bool:
    compact = text.replace(" ", "")
    if not 15 <= len(compact) <= 34:
        return False
    moved = compact[4:] + compact[:4]
    return int("".join(str(int(c, 36)) for c in moved)) % 97 == 1


def mask_text(text: str) -> str:
    """Replace every personal value found in a text by its kind: '[email]', '[phone]', ..."""
    text = _EMAIL.sub("[email]", text)
    text = _IBAN.sub(lambda m: "[iban]" if _iban_ok(m.group()) else m.group(), text)
    text = _CARD.sub(
        lambda m: "[card]" if _luhn(re.sub(r"\D", "", m.group())) else m.group(), text
    )
    return _PHONE.sub("[phone]", text)


def has_pii(value) -> bool:
    return isinstance(value, str) and mask_text(value) != value


def mask_rows(rows: Iterable[list], hidden: set[int]) -> list[list]:
    """Rows with the columns at the `hidden` positions replaced, and every other text scanned."""
    out = []
    for row in rows:
        out.append([
            None if v is None
            else "[hidden]" if i in hidden
            else mask_text(v) if isinstance(v, str)
            else v
            for i, v in enumerate(row)
        ])
    return out


def mask_any(data):
    """Mask every string inside nested lists and dicts (used for traces and the audit log)."""
    if isinstance(data, str):
        return mask_text(data)
    if isinstance(data, dict):
        return {k: mask_any(v) for k, v in data.items()}
    if isinstance(data, list | tuple):
        return [mask_any(v) for v in data]
    return data
