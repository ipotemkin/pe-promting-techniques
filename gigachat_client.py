from contextlib import contextmanager
import os

from dotenv import load_dotenv

from gigachat import GigaChat


load_dotenv()

# Инициализация клиента GigaChat
# Требуется установить переменные окружения или передать credentials
# Пример: export GIGACHAT_CREDENTIALS="path/to/credentials.json"
CREDENTIALS = os.getenv("GIGACHAT_CLIENT_SECRET")


@contextmanager
def get_gigachat(credentials=CREDENTIALS, verify_ssl_certs=False):
    try:
        giga = GigaChat(
            credentials=credentials,
            verify_ssl_certs=verify_ssl_certs,
        )
        yield giga
    except Exception as e:
        print(f"Ошибка инициализации GigaChat: {e}")
        print("Убедитесь, что установлены учетные данные.")
        exit(1)
