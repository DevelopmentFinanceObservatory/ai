from __future__ import annotations

_CURRENCY_NAMES = {"USD": "US dollars", "EUR": "euros", "GBP": "pounds sterling"}


def price_basis_reading(
    *,
    currency: str,
    prices: str,
    base_year: int | str | None,
    deflation_basis: str | None = None,
) -> str:
    """Such as "current prices, US dollars" or "constant 2024 prices, NGN, donor prices".

    The frame grammar states a deflation basis only at constant prices, so a current one names none.
    """
    if prices == "current":
        return f"current prices, {_CURRENCY_NAMES.get(currency, currency)}"
    basis = "constant prices" if base_year is None else f"constant {base_year} prices"
    reading = f"{basis}, {_CURRENCY_NAMES.get(currency, currency)}"
    return reading if deflation_basis is None else f"{reading}, {deflation_basis} prices"
