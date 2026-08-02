"""
tools.py — Інструменти (tools) для ReAct-агента у доменній задачі
«Туристичний планувальник».

Кожен tool:
  - має Pydantic v2 схему параметрів (BaseModel + Field(description=...));
  - має field_validator для перевірки коректності вхідних даних;
  - має детальний docstring, який LLM використовує для вибору tool
    (коли і навіщо його викликати).

Реалізовано 4 інструменти:
  1. get_weather          — прогноз погоди для міста.
  2. convert_currency      — конвертація валют.
  3. find_attractions      — пошук туристичних атракцій у місті.
  4. estimate_trip_budget  — орієнтовний бюджет подорожі.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator
from langchain_core.tools import tool

# Дозволені міста для mock-даних (у реальному проєкті тут був би виклик
# зовнішнього API, наприклад OpenWeatherMap, Amadeus тощо).
_SUPPORTED_CITIES = {
    "kyiv": {"temp": 15, "condition": "Хмарно"},
    "lviv": {"temp": 12, "condition": "Дощ"},
    "odesa": {"temp": 18, "condition": "Сонячно"},
    "kharkiv": {"temp": 14, "condition": "Мінлива хмарність"},
    "paris": {"temp": 20, "condition": "Сонячно"},
    "rome": {"temp": 24, "condition": "Ясно"},
    "barcelona": {"temp": 23, "condition": "Сонячно"},
}

_EXCHANGE_RATES_TO_UAH = {
    "UAH": 1.0,
    "USD": 41.5,
    "EUR": 45.0,
    "GBP": 52.5,
    "PLN": 10.4,
}

_ATTRACTIONS = {
    "kyiv": {
        "history": ["Києво-Печерська лавра", "Софійський собор", "Золоті ворота"],
        "nature": ["Гідропарк", "Ботанічний сад ім. Гришка"],
        "food": ["Ринок Бессарабка", "Andriyivsky Uzvіz кафе"],
    },
    "lviv": {
        "history": ["Площа Ринок", "Латинський собор", "Личаківський цвинтар"],
        "nature": ["Парк Стрийський", "Знесіння"],
        "food": ["Копальня кави", "Дім Легенд"],
    },
    "paris": {
        "history": ["Лувр", "Нотр-Дам", "Пантеон"],
        "nature": ["Люксембурзький сад", "Булонський ліс"],
        "food": ["Le Marais бістро", "Ринок Marché Bastille"],
    },
    "rome": {
        "history": ["Колізей", "Форум", "Пантеон"],
        "nature": ["Вілла Боргезе"],
        "food": ["Трастевере трат"],
    },
}


# ══════════════════════════════════════════════════════════════════
# 1. get_weather
# ══════════════════════════════════════════════════════════════════
class WeatherInput(BaseModel):
    """Параметри для запиту прогнозу погоди."""

    model_config = ConfigDict(str_strip_whitespace=True)

    city: str = Field(description='Назва міста латиницею, наприклад "Kyiv" або "Paris"')
    days: int = Field(default=1, description="Кількість днів прогнозу (від 1 до 7)")

    @field_validator("city")
    @classmethod
    def city_not_empty(cls, v: str) -> str:
        if not v or len(v.strip()) < 2:
            raise ValueError('Назва міста повинна містити мінімум 2 символи, отримано: "%s"' % v)
        return v.strip()

    @field_validator("days")
    @classmethod
    def days_in_range(cls, v: int) -> int:
        if not 1 <= v <= 7:
            raise ValueError(f"Кількість днів прогнозу має бути від 1 до 7, отримано: {v}")
        return v


@tool(args_schema=WeatherInput)
def get_weather(city: str, days: int = 1) -> str:
    """Отримати прогноз погоди для міста на задану кількість днів.

    Використовуйте цей інструмент, коли користувач питає про погоду,
    температуру, чи варто брати парасольку/теплий одяг, або коли потрібна
    погода як вхідні дані для планування речей у подорож (packing list,
    вибір активностей на вулиці тощо).

    Args:
        city: Назва міста (латиницею).
        days: Кількість днів прогнозу (1-7).

    Returns:
        Рядок з описом температури та погодних умов.
    """
    key = city.strip().lower()
    data = _SUPPORTED_CITIES.get(key, {"temp": 20, "condition": "Ясно (дані приблизні)"})
    return f'{city}: {data["temp"]}°C, {data["condition"]} (прогноз на {days} дн.)'


# ══════════════════════════════════════════════════════════════════
# 2. convert_currency
# ══════════════════════════════════════════════════════════════════
class CurrencyInput(BaseModel):
    """Параметри для конвертації валют."""

    model_config = ConfigDict(str_strip_whitespace=True)

    amount: float = Field(description="Сума для конвертації, повинна бути більшою за 0")
    from_currency: str = Field(description='Код валюти-джерела, напр. "USD", "EUR", "UAH"')
    to_currency: str = Field(description='Код цільової валюти, напр. "UAH", "EUR"')

    @field_validator("amount")
    @classmethod
    def amount_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Сума повинна бути більшою за 0, отримано: {v}")
        return v

    @field_validator("from_currency", "to_currency")
    @classmethod
    def currency_supported(cls, v: str) -> str:
        v_upper = v.strip().upper()
        if v_upper not in _EXCHANGE_RATES_TO_UAH:
            raise ValueError(
                f'Валюта "{v}" не підтримується. Доступні: '
                f"{', '.join(_EXCHANGE_RATES_TO_UAH.keys())}"
            )
        return v_upper


@tool(args_schema=CurrencyInput)
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Конвертувати суму грошей з однієї валюти в іншу.

    Використовуйте цей інструмент, коли користувач питає про вартість
    у іншій валюті, порівнює ціни, або коли потрібно перевести орієнтовний
    бюджет подорожі у зручну для нього валюту.

    Args:
        amount: Сума для конвертації.
        from_currency: Код валюти-джерела (USD, EUR, UAH, GBP, PLN).
        to_currency: Код цільової валюти.

    Returns:
        Рядок з результатом конвертації.
    """
    amount_in_uah = amount * _EXCHANGE_RATES_TO_UAH[from_currency]
    result = amount_in_uah / _EXCHANGE_RATES_TO_UAH[to_currency]
    return f"{amount:.2f} {from_currency} ≈ {result:.2f} {to_currency}"


# ══════════════════════════════════════════════════════════════════
# 3. find_attractions
# ══════════════════════════════════════════════════════════════════
class AttractionsInput(BaseModel):
    """Параметри для пошуку туристичних атракцій."""

    model_config = ConfigDict(str_strip_whitespace=True)

    city: str = Field(description='Назва міста латиницею, наприклад "Kyiv"')
    category: str = Field(
        default="history",
        description='Категорія атракцій: "history" (історія), "nature" (природа) або "food" (їжа)',
    )

    @field_validator("city")
    @classmethod
    def city_not_empty(cls, v: str) -> str:
        if not v or len(v.strip()) < 2:
            raise ValueError("Назва міста повинна містити мінімум 2 символи")
        return v.strip()

    @field_validator("category")
    @classmethod
    def category_allowed(cls, v: str) -> str:
        allowed = {"history", "nature", "food"}
        v_lower = v.strip().lower()
        if v_lower not in allowed:
            raise ValueError(f"Категорія має бути однією з {allowed}, отримано: {v}")
        return v_lower


@tool(args_schema=AttractionsInput)
def find_attractions(city: str, category: str = "history") -> str:
    """Знайти туристичні атракції у місті за категорією.

    Використовуйте цей інструмент, коли користувач хоче знати, що подивитися
    або куди піти в місті — історичні пам'ятки, природні локації чи місця,
    де поїсти.

    Args:
        city: Назва міста (латиницею).
        category: Категорія — "history", "nature" або "food".

    Returns:
        Рядок зі списком атракцій.
    """
    key = city.strip().lower()
    city_data = _ATTRACTIONS.get(key)
    if not city_data:
        return f"Для міста {city} немає даних про атракції у базі (mock-дані обмежені)."
    items = city_data.get(category, [])
    if not items:
        return f"Для {city} немає атракцій у категорії '{category}'."
    return f"{city} ({category}): " + ", ".join(items)


# ══════════════════════════════════════════════════════════════════
# 4. estimate_trip_budget
# ══════════════════════════════════════════════════════════════════
class BudgetInput(BaseModel):
    """Параметри для орієнтовної оцінки бюджету подорожі."""

    model_config = ConfigDict(str_strip_whitespace=True)

    city: str = Field(description='Назва міста латиницею, наприклад "Paris"')
    days: int = Field(description="Кількість днів подорожі (1-30)")
    budget_level: str = Field(
        default="mid",
        description='Рівень бюджету: "budget" (економний), "mid" (середній), "luxury" (розкішний)',
    )

    @field_validator("days")
    @classmethod
    def days_in_range(cls, v: int) -> int:
        if not 1 <= v <= 30:
            raise ValueError(f"Кількість днів має бути від 1 до 30, отримано: {v}")
        return v

    @field_validator("budget_level")
    @classmethod
    def level_allowed(cls, v: str) -> str:
        allowed = {"budget", "mid", "luxury"}
        v_lower = v.strip().lower()
        if v_lower not in allowed:
            raise ValueError(f"Рівень бюджету має бути одним із {allowed}, отримано: {v}")
        return v_lower


_DAILY_COST_UAH = {"budget": 1200, "mid": 3000, "luxury": 9000}


@tool(args_schema=BudgetInput)
def estimate_trip_budget(city: str, days: int, budget_level: str = "mid") -> str:
    """Оцінити орієнтовний бюджет подорожі (проживання + харчування + активності).

    Використовуйте цей інструмент, коли користувач хоче спланувати витрати
    на подорож — скільки грошей взяти на задану кількість днів у місті.

    Args:
        city: Назва міста.
        days: Кількість днів подорожі (1-30).
        budget_level: Рівень витрат — "budget", "mid" або "luxury".

    Returns:
        Рядок з орієнтовним бюджетом у гривнях.
    """
    total = _DAILY_COST_UAH[budget_level] * days
    return (
        f"Орієнтовний бюджет на {days} дн. у {city} ({budget_level}): "
        f"{total:,} UAH (без авіаквитків)".replace(",", " ")
    )


# Список усіх tools для реєстрації в агенті
ALL_TOOLS = [get_weather, convert_currency, find_attractions, estimate_trip_budget]


# ══════════════════════════════════════════════════════════════════
# Unit-тести (запуск: python tools.py)
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=== Unit-тести tools.py ===\n")

    # --- get_weather ---
    print("[get_weather] успішний виклик:")
    print(" ", get_weather.invoke({"city": "Kyiv", "days": 3}))

    print("[get_weather] невалідний виклик (порожнє місто):")
    try:
        WeatherInput(city="", days=1)
    except Exception as e:
        print("  Validation error (очікувано):", e.errors()[0]["msg"] if hasattr(e, "errors") else e)

    print("[get_weather] невалідний виклик (days поза межами):")
    try:
        WeatherInput(city="Kyiv", days=15)
    except Exception as e:
        print("  Validation error (очікувано):", e.errors()[0]["msg"] if hasattr(e, "errors") else e)

    # --- convert_currency ---
    print("\n[convert_currency] успішний виклик:")
    print(" ", convert_currency.invoke({"amount": 100, "from_currency": "USD", "to_currency": "UAH"}))

    print("[convert_currency] невалідний виклик (від'ємна сума):")
    try:
        CurrencyInput(amount=-50, from_currency="USD", to_currency="UAH")
    except Exception as e:
        print("  Validation error (очікувано):", e.errors()[0]["msg"] if hasattr(e, "errors") else e)

    print("[convert_currency] невалідний виклик (невідома валюта):")
    try:
        CurrencyInput(amount=50, from_currency="XYZ", to_currency="UAH")
    except Exception as e:
        print("  Validation error (очікувано):", e.errors()[0]["msg"] if hasattr(e, "errors") else e)

    # --- find_attractions ---
    print("\n[find_attractions] успішний виклик:")
    print(" ", find_attractions.invoke({"city": "Lviv", "category": "food"}))

    print("[find_attractions] невалідний виклик (погана категорія):")
    try:
        AttractionsInput(city="Lviv", category="shopping")
    except Exception as e:
        print("  Validation error (очікувано):", e.errors()[0]["msg"] if hasattr(e, "errors") else e)

    # --- estimate_trip_budget ---
    print("\n[estimate_trip_budget] успішний виклик:")
    print(" ", estimate_trip_budget.invoke({"city": "Rome", "days": 5, "budget_level": "luxury"}))

    print("[estimate_trip_budget] невалідний виклик (days=0):")
    try:
        BudgetInput(city="Rome", days=0, budget_level="mid")
    except Exception as e:
        print("  Validation error (очікувано):", e.errors()[0]["msg"] if hasattr(e, "errors") else e)

    print("\n=== Усі тести завершено ===")
