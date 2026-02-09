from contextlib import contextmanager
import os
import time
from typing import Any, Optional

from dotenv import load_dotenv
from langfuse import Langfuse

from gigachat import GigaChat
from gigachat.models import Chat, ChatCompletion


load_dotenv()

# Инициализация клиента GigaChat
# Требуется установить переменные окружения или передать credentials
# Пример: export GIGACHAT_CREDENTIALS="path/to/credentials.json"
CREDENTIALS = os.getenv("GIGACHAT_CLIENT_SECRET")


@contextmanager
def get_gigachat(credentials=CREDENTIALS, verify_ssl_certs=False, *, traced=False):
    try:
        if traced:
            giga = GigaChatTracedWithLangfuse(
                credentials=credentials,
                verify_ssl_certs=verify_ssl_certs,
            )
        else:
            giga = GigaChat(
                credentials=credentials,
                verify_ssl_certs=verify_ssl_certs,
            )
        yield giga
    except Exception as e:
        print(f"Ошибка инициализации GigaChat: {e}")
        print("Убедитесь, что установлены учетные данные.")
        exit(1)



class GigaChatTracedWithLangfuse(GigaChat):
    def __init__(self, credentials=None, verify_ssl_certs=False, langfuse_client: Optional[Langfuse] = None):
        super().__init__(credentials=credentials, verify_ssl_certs=verify_ssl_certs)
        self.langfuse = langfuse_client or Langfuse()

    def chat(self, payload: Chat | dict[str, Any] | str) -> ChatCompletion:
        """
        Выполняет запрос к GigaChat с автоматическим трейсингом через Langfuse.
        """
        # Извлекаем messages из payload для логирования
        if isinstance(payload, dict):
            messages = payload.get("messages", [])
            input_text = self._extract_messages_text(messages)
            metadata = {
                "provider": "gigachat",
                "temperature": payload.get("temperature"),
                "max_tokens": payload.get("max_tokens"),
            }
        elif isinstance(payload, str):
            input_text = payload
            metadata = {"provider": "gigachat"}
        else:
            # Chat object
            input_text = str(payload)
            metadata = {"provider": "gigachat"}

        # Создаем trace через start_span (автоматически создает trace)
        trace = self.langfuse.start_span(
            name="gigachat-chat",
            input=input_text,
            metadata=metadata,
        )

        start_time = time.time()
        response = None
        usage_details = None
        cost_details = None  # Можно вычислить на основе usage_details, если известны тарифы
        model_name = None
        answer = None
        
        try:
            # Выполняем запрос к родительскому классу
            response = super().chat(payload)

            latency = time.time() - start_time
            answer = response.choices[0].message.content
            model_name = getattr(response, "model", None)

            # Извлекаем информацию о токенах из response
            usage_details = self._extract_usage_details(response)

        except Exception as e:
            # Если response был получен, пытаемся извлечь токены даже при ошибке
            if response is not None:
                usage_details = self._extract_usage_details(response)
                model_name = getattr(response, "model", None)
                if answer is None:
                    try:
                        answer = response.choices[0].message.content if hasattr(response, "choices") and response.choices else str(e)
                    except:
                        answer = str(e)
            
            # Обновляем trace с ошибкой, но сохраняем usage если есть
            trace.update(
                output=str(e) if answer is None else answer,
                level="ERROR",
                model=model_name,
                usage_details=usage_details,
                cost_details=cost_details,
            )
            raise
        else:
            # Успешное выполнение
            latency = time.time() - start_time
            
            # Создаем вложенный generation для API вызова (start_generation поддерживает model, usage_details, cost_details)
            api_generation = trace.start_generation(
                name="gigachat-api-call",
                input=input_text,
                output=answer,
                model=model_name,
                usage_details=usage_details,
                cost_details=cost_details,
                metadata={
                    "latency_s": latency,
                },
            )
            api_generation.end()

            # Обновляем основной trace с результатом и usage
            trace.update(
                output=answer,
                model=model_name,
                usage_details=usage_details,
                cost_details=cost_details,
            )

            return response
        finally:
            trace.end()

    def _extract_usage_details(self, response) -> Optional[dict]:
        """
        Извлекает информацию о токенах из response GigaChat.
        """
        if not hasattr(response, "usage") or not response.usage:
            return None
        
        usage = response.usage
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        
        # Обрабатываем usage как объект с атрибутами
        if hasattr(usage, "prompt_tokens"):
            prompt_tokens = usage.prompt_tokens
            completion_tokens = getattr(usage, "completion_tokens", getattr(usage, "output_tokens", 0))
            total_tokens = getattr(usage, "total_tokens", prompt_tokens + completion_tokens)
        # Обрабатываем usage как объект с input_tokens/output_tokens (альтернативные названия)
        elif hasattr(usage, "input_tokens"):
            prompt_tokens = usage.input_tokens
            completion_tokens = getattr(usage, "output_tokens", getattr(usage, "completion_tokens", 0))
            total_tokens = getattr(usage, "total_tokens", prompt_tokens + completion_tokens)
        # Обрабатываем usage как словарь
        elif isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens", 0))
            completion_tokens = usage.get("completion_tokens", usage.get("output_tokens", 0))
            total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)
        else:
            # Пытаемся преобразовать в словарь
            try:
                usage_dict = dict(usage) if hasattr(usage, "__dict__") else {}
                prompt_tokens = usage_dict.get("prompt_tokens", usage_dict.get("input_tokens", 0))
                completion_tokens = usage_dict.get("completion_tokens", usage_dict.get("output_tokens", 0))
                total_tokens = usage_dict.get("total_tokens", prompt_tokens + completion_tokens)
            except:
                return None
        
        if total_tokens > 0:
            return {
                "input": prompt_tokens,
                "output": completion_tokens,
                "total": total_tokens,
            }
        
        return None

    def _extract_messages_text(self, messages: list) -> str:
        """
        Извлекает текст из списка messages для логирования.
        """
        if not messages:
            return ""
        
        text_parts = []
        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get("role", "")
                content = msg.get("content", "")
                text_parts.append(f"{role}: {content}")
            else:
                text_parts.append(str(msg))
        
        return "\n".join(text_parts)

        
