"""One-off: rename notebook, clear outputs, fix stale text and pip cells."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLD = ROOT / "notebooks" / "Модель_прогнозирования_стоимости_жилья_для_аг.ipynb"
NEW = ROOT / "notebooks" / "housing_price_prediction.ipynb"

REPLACEMENTS: list[tuple[str, str]] = [
    (
        "# **Модель прогнозирования стоимости жилья для агентства недвижимости**",
        "# Housing Price Prediction (US Real Estate)",
    ),
    (
        "**Цель проекта:** разработать и оценить модель машинного обучения, которая предсказывает рыночную стоимость объектов недвижимости и помогает агентству ускорить анализ объявлений, повысить скорость реакции риелторов и увеличить прибыль.",
        "**Цель проекта:** построить и оценить модель регрессии для прогноза рыночной стоимости жилья по характеристикам объявления и развернуть REST API для батчевых предсказаний.",
    ),
    (
        "119 621 объектов), оставшиеся 30 % равномерно разделены между валидационной (`valid`, 25 633 объектов) и тестовой (`test`, 25 634 объекта) выборками.",
        "234 145 объектов), оставшиеся 30 % равномерно разделены между валидационной (`valid`, 50 174 объекта) и тестовой (`test`, 50 175 объектов) выборками.",
    ),
    (
        "(`train`, 119 621 объектов)",
        "(`train`, 234 145 объектов)",
    ),
    (
        "(`valid`, 25 633 объектов)",
        "(`valid`, 50 174 объекта)",
    ),
    (
        "(`test`, 25 634 объекта)",
        "(`test`, 50 175 объектов)",
    ),
    (
        "финальные матрицы признаков имеют размерность 4871 столбец: `X_train_final` — 119 621 объекта, `X_valid_final` — 25 633 объекта, `X_test_final` — 25 634 объекта.",
        "промежуточный эксперимент с полным OHE (включая высококардинальные признаки) давал тысячи столбцов и не использовался для финального обучения; актуальная размерность — **64** признака (см. ниже).",
    ),
    (
        "имеют по 55 столбцов, что существенно уменьшает размерность",
        "имеют по **64** столбца (19 исходных + OHE по `state`, `property_type_main`, `status_norm`), что существенно уменьшает размерность",
    ),
    (
        "проводим её оценку на тестовой выборке для получения непредвзятой оценки обобщающей способности.ить независимую итоговую характеристику",
        "проводим её оценку на тестовой выборке для получения непредвзятой оценки обобщающей способности — независимую итоговую характеристику",
    ),
    (
        "=== Рекомендации для агентства ===",
        "=== Рекомендации по использованию модели ===",
    ),
    (
        "print(\"\\n=== Рекомендации для агентства ===\")",
        "print(\"\\n=== Рекомендации по использованию модели ===\")",
    ),
    (
        "Анализ важности признаков позволяет понять, какие факторы оказывают наибольшее влияние на прогноз цены. Это ценно как для интерпретации модели, так и для бизнес-понимания ценообразования на рынке недвижимости.",
        "Анализ важности признаков показывает, какие факторы сильнее всего влияют на прогноз цены — полезно для интерпретации модели и анализа рынка.",
    ),
]

PIP_MARKDOWN = (
    "Зависимости (`optuna`, `lightgbm` и др.) устанавливаются из корня проекта:\n"
    "`pip install -r requirements.txt` (или `pip install -r requirements-dev.txt` для Jupyter)."
)


def _join(source: list[str]) -> str:
    return "".join(source)


def _split(text: str) -> list[str]:
    if not text:
        return []
    lines = text.splitlines(keepends=True)
    if text.endswith("\n") or not lines:
        return lines
    return lines


def process_cell(cell: dict) -> None:
    src = cell.get("source", [])
    text = _join(src)

    if "%pip install" in text:
        cell["cell_type"] = "markdown"
        cell["source"] = _split(PIP_MARKDOWN)
        cell.pop("outputs", None)
        cell.pop("execution_count", None)
        return

    for old, new in REPLACEMENTS:
        text = text.replace(old, new)
    cell["source"] = _split(text)


def main() -> None:
    path = OLD if OLD.exists() else NEW
    if not path.exists():
        raise SystemExit(f"Notebook not found: {path}")

    nb = json.loads(path.read_text(encoding="utf-8"))

    for cell in nb.get("cells", []):
        cell["outputs"] = []
        cell["execution_count"] = None
        process_cell(cell)

    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
    }

    NEW.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    if path != NEW and OLD.exists():
        OLD.unlink()
    print(f"Saved: {NEW}")


if __name__ == "__main__":
    main()
