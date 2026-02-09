import csv
from pathlib import Path

from gigachat_client import get_gigachat


def load_reviews_from_csv(csv_file="reviews.csv"):
    """Загружает отзывы из CSV файла."""
    reviews = []
    try:
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("Review_Text"):
                    reviews.append(row["Review_Text"])
        return reviews
    except FileNotFoundError:
        print(f"Ошибка: файл {csv_file} не найден.")
        return []
    except Exception as e:
        print(f"Ошибка при чтении файла {csv_file}: {e}")
        return []


def format_reviews_for_prompt(reviews):
    """Форматирует список отзывов для передачи в промпт."""
    total_count = len(reviews)
    formatted = f"Отзывы (всего {total_count}):\n"
    for i, review in enumerate(reviews, 1):
        formatted += f"Отзыв {i}: '{review}'\n"
    formatted += f"\nКРИТИЧЕСКИ ВАЖНО: Проанализируй ВСЕ {total_count} отзывов из списка выше (от Отзыв 1 до Отзыв {total_count}).\n"
    formatted += f"Каждый отзыв должен быть учтен в итоговой статистике.\n"
    formatted += f"ПРОВЕРКА: Сумма всех трех категорий в строке 'Итого' должна равняться {total_count}.\n"
    formatted += f"Если сумма не равна {total_count}, значит ты пропустил отзывы - найди их и проанализируй!\n"
    return formatted


def get_user_prompt():
    # Загрузка отзывов из CSV файла
    csv_path = Path(__file__).parent / "reviews.csv"
    reviews = load_reviews_from_csv(str(csv_path))

    if not reviews:
        print("Нет отзывов для обработки.")
        exit(1)

    # Форматирование отзывов для промпта
    user_prompt = format_reviews_for_prompt(reviews)
    return user_prompt


def execute_prompt_with_report(
    system_prompt: str,
    user_prompt, 
    max_tokens=5000,
    *,
    traced=False,
):
    with get_gigachat(traced=traced) as giga:
        try:
            # Выполнение запроса с разделением на системный и 
            # пользовательский промпты
            response = giga.chat({
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                # "temperature": TEMPERATURE,
                # "max_tokens": MAX_TOKENS
                "temperature": 0.5,
                "top_p": 1,
                "max_tokens": max_tokens,
                "profanity_check": True,
            })
            
            # Вывод результата
            # print("Результат анализа тональности (few-shot-prompting):")
            print(response.choices[0].message.content)
            
            # Вывод расхода токенов
            if hasattr(response, 'usage'):
                usage = response.usage
                if hasattr(usage, 'prompt_tokens'):
                    print("\n" + "=" * 80)
                    print("Расход токенов:")
                    print(f"  Промпт (входные): {usage.prompt_tokens}")
                    if hasattr(usage, 'completion_tokens'):
                        print(f"  Ответ (выходные): {usage.completion_tokens}")
                    if hasattr(usage, 'total_tokens'):
                        print(f"  Всего: {usage.total_tokens}")
                elif isinstance(usage, dict):
                    print("\n" + "=" * 80)
                    print("Расход токенов:")
                    print(f"  Промпт (входные): {usage.get('prompt_tokens', 'N/A')}")
                    print(f"  Ответ (выходные): {usage.get('completion_tokens', 'N/A')}")
                    print(f"  Всего: {usage.get('total_tokens', 'N/A')}")
        except Exception as e:
            print(f"Ошибка при выполнении запроса: {e}")
