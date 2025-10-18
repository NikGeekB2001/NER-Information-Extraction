#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Основной файл проекта по извлечению медицинских сущностей из диалогов
=====================================================================

Этот файл содержит реализацию всех этапов проекта:
1. Локальное развертывание моделей (с квантованием и без)
2. Подготовка данных из различных датасетов
3. Оптимизация для извлечения информации
4. Анализ производительности

Цель: научиться извлекать структурированную информацию из текстов с помощью 
методов NER и Information Extraction, используя локально развернутые языковые модели.
"""

import json
import time
import psutil
import torch
import os
import shutil
from typing import List, Dict, Tuple
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from transformers import BitsAndBytesConfig
import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import scan_cache_dir

# Загрузка переменных окружения
load_dotenv()

# Конфигурация моделей для тестирования (меньшие модели для реальной загрузки)
MODELS_TO_TEST = [
    {"name": "IlyaGusev/saiga_mistral_7b", "quantized": True},
    {"name": "IlyaGusev/saiga_mistral_7b", "quantized": False},
    {"name": "ai-forever/ruGPT-3.5-13B", "quantized": True},
    {"name": "ai-forever/ruGPT-3.5-13B", "quantized": False},
]

# Конфигурация квантования
QUANTIZATION_CONFIG = BitsAndBytesConfig(
    load_in_8bit=True,
    bnb_8bit_use_double_quant=True,
    bnb_8bit_compute_dtype=torch.bfloat16
)

class MedicalNerExtractor:
    """Класс для извлечения медицинских сущностей из текстов"""
    
    def __init__(self):
        self.entity_types = {
            "SYMPTOM": "Симптом",
            "DIAGNOSIS": "Диагноз", 
            "MEDICATION": "Лекарство",
            "DOSAGE": "Дозировка",
            "DURATION": "Продолжительность",
            "SIDE_EFFECT": "Побочный эффект"
        }
    
    def check_system_resources(self):
        """Проверка системных ресурсов"""
        # Проверка доступной оперативной памяти
        memory = psutil.virtual_memory()
        available_memory_gb = memory.available / (1024**3)
        
        # Проверка доступной видеопамяти (если доступна)
        gpu_available = False
        gpu_memory_gb = 0
        if torch.cuda.is_available():
            gpu_available = True
            gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        
        print(f"Доступная оперативная память: {available_memory_gb:.2f} ГБ")
        if gpu_available:
            print(f"Доступная видеопамять: {gpu_memory_gb:.2f} ГБ")
        else:
            print("Видеокарта недоступна или CUDA не установлена")
        
        return {
            "ram_gb": available_memory_gb,
            "gpu_available": gpu_available,
            "gpu_memory_gb": gpu_memory_gb
        }
    
    def manage_huggingface_cache(self, action: str = "info", model_name: str = None):
        """
        Управление кэшем HuggingFace
        
        Args:
            action: Действие с кэшем ("info", "clear", "list", "remove")
            model_name: Имя модели для удаления (только для действия "remove")
        """
        try:
            cache_dir = os.path.expanduser("~/.cache/huggingface")
            
            if action == "info":
                # Получение информации о кэше
                if not os.path.exists(cache_dir):
                    print("Кэш HuggingFace не найден")
                    print("Путь к кэшу:", cache_dir)
                    return
                
                cache_info = scan_cache_dir()
                
                print("=== ИНФОРМАЦИЯ О КЭШЕ HUGGINGFACE ===")
                print(f"Расположение кэша: {cache_dir}")
                print(f"Общий размер кэша: {cache_info.size_on_disk_str}")
                
                if cache_info.repos:
                    print(f"\nКоличество моделей в кэше: {len(cache_info.repos)}")
                    print("Топ 5 самых крупных моделей:")
                    
                    # Сортировка по размеру
                    sorted_repos = sorted(cache_info.repos, 
                                        key=lambda x: x.size_on_disk, 
                                        reverse=True)
                    
                    for repo in sorted_repos[:5]:
                        size_gb = repo.size_on_disk / (1024**3)
                        print(f"  - {repo.repo_id} ({repo.size_on_disk_str})")
                
            elif action == "list":
                # Вывод полного списка моделей в кэше
                if not os.path.exists(cache_dir):
                    print("Кэш HuggingFace не найден")
                    return
                
                cache_info = scan_cache_dir()
                
                print("=== СОДЕРЖИМОЕ КЭША HUGGINGFACE ===")
                print(f"Количество моделей: {len(cache_info.repos)}")
                
                if cache_info.repos:
                    # Сортировка по дате последнего использования
                    sorted_repos = sorted(cache_info.repos,
                                        key=lambda x: x.last_used,
                                        reverse=True)
                    
                    print("\nВсе модели в кэше (отсортированы по дате последнего использования):")
                    for repo in sorted_repos:
                        last_used = repo.last_used.strftime("%Y-%m-%d %H:%M:%S")
                        print(f"  - {repo.repo_id} ({repo.size_on_disk_str}), последнее использование: {last_used}")
                
            elif action == "clear":
                # Очистка всего кэша
                print("=== ОЧИСТКА КЭША HUGGINGFACE ===")
                print("Внимание! Это действие удалит все загруженные модели и датасеты из кэша")
                print("Путь к кэшу:", cache_dir)
                
                if os.path.exists(cache_dir):
                    try:
                        shutil.rmtree(cache_dir)
                        print("Кэш HuggingFace успешно очищен")
                    except Exception as e:
                        print(f"Ошибка при удалении кэша: {e}")
                else:
                    print("Директория кэша не найдена")
                    
            elif action == "remove":
                # Удаление конкретной модели
                if not model_name:
                    print("Ошибка: Для действия 'remove' необходимо указать имя модели")
                    return
                
                print(f"=== УДАЛЕНИЕ МОДЕЛИ {model_name} ИЗ КЭША ===")
                
                if not os.path.exists(cache_dir):
                    print("Кэш HuggingFace не найден")
                    return
                
                cache_info = scan_cache_dir()
                model_found = False
                
                for repo in cache_info.repos:
                    if repo.repo_id == model_name:
                        model_found = True
                        try:
                            shutil.rmtree(repo.path)
                            print(f"Модель {model_name} успешно удалена из кэша")
                        except Exception as e:
                            print(f"Ошибка при удалении модели {model_name}: {e}")
                            break
                
                if not model_found:
                    print(f"Модель {model_name} не найдена в кэше")
                    
            else:
                print(f"Неизвестное действие: {action}")
                print("Допустимые действия: info, list, clear, remove")
                
        except Exception as e:
            print(f"Ошибка при работе с кэшем HuggingFace: {type(e).__name__}: {e}")
            print("Для дополнительной информации вы можете посетить:")
            print("https://huggingface.co/docs/huggingface_hub/v0.23.2/en/package_reference/cache#huggingface_hub.scan_cache_dir")
            
        return None
    
    def load_model(self, model_config: Dict):
        """
        Загрузка модели с опциональным квантованием
        
        Args:
            model_config: Конфигурация модели
            
        Returns:
            Кортеж (модель, токенизатор, время загрузки)
        """
        start_time = time.time()
        
        model_name = model_config["name"]
        quantized = model_config["quantized"]
        
        print(f"Загрузка модели: {model_name} ({'квантованная' if quantized else 'полная точность'})")
        
        # Проверка системных ресурсов
        resources = self.check_system_resources()
        
        # Настройка параметров загрузки
        load_kwargs = {
            "trust_remote_code": True,
        }
        
        # Добавляем токен из переменных окружения, если он есть
        token = os.getenv("HF_API_TOKEN") or os.getenv("API_TOKEN")
        if token:
            load_kwargs["token"] = token
        
        # Определяем device_map в зависимости от доступных ресурсов
        if resources["gpu_available"] and resources["gpu_memory_gb"] >= 8:
            load_kwargs["device_map"] = "auto"
        else:
            # Для систем с ограниченными ресурсами используем CPU или частичную загрузку
            if quantized and resources["gpu_available"]:
                # Если GPU доступен, но с малой памятью, пробуем частичную загрузку
                load_kwargs["device_map"] = "auto"
            else:
                # В противном случае используем CPU
                load_kwargs["device_map"] = "cpu"
                print("Используется CPU для загрузки модели (может занять много времени)")
        
        if quantized:
            load_kwargs["quantization_config"] = QUANTIZATION_CONFIG
        
        try:
            # Загрузка токенизатора
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, token=token)
            
            # Загрузка модели
            model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
            
            load_time = time.time() - start_time
            print(f"Модель загружена за {load_time:.2f} секунд")
            
            return model, tokenizer, load_time
        except Exception as e:
            print(f"Ошибка при загрузке модели {model_name}: {e}")
            print("Попробуем загрузить модель без квантования...")
            
            # Попробуем без квантования
            try:
                load_kwargs.pop("quantization_config", None)
                model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
                load_time = time.time() - start_time
                print(f"Модель загружена без квантования за {load_time:.2f} секунд")
                return model, tokenizer, load_time
            except Exception as e2:
                print(f"Ошибка при загрузке модели без квантования: {e2}")
                return None, None, 0
    
    def load_dataset(self, dataset_name: str, subset_size: int = 100) -> List[Dict]:
        """
        Загрузка датасета
        
        Args:
            dataset_name: Название датасета
            subset_size: Размер подвыборки
            
        Returns:
            Список диалогов
        """
        print(f"Загрузка датасета: {dataset_name}")
        
        try:
            if dataset_name == "Rexhaif/ru-med-ner":
                # Специальная обработка для русского датасета
                dataset = load_dataset(dataset_name, split="train")
                dialogs = []
                for item in dataset.select(range(min(subset_size, len(dataset)))):
                    # Преобразование формата датасета в наш формат
                    text = " ".join(item.get("tokens", []))
                    dialogs.append({
                        "id": len(dialogs),
                        "text": text,
                        "entities": {
                            "SYMPTOM": [],
                            "DIAGNOSIS": [],
                            "MEDICATION": [],
                            "DOSAGE": [],
                            "DURATION": [],
                            "SIDE_EFFECT": []
                        }
                    })
            else:
                # Обработка других датасетов
                dataset = load_dataset(dataset_name, split="train")
                dataset = dataset.select(range(min(subset_size, len(dataset))))
                dialogs = [{"id": i, "text": item.get("dialogue", "Пример текста"), "entities": {}} 
                          for i, item in enumerate(dataset)]
            
            print(f"Загружено {len(dialogs)} диалогов")
            return dialogs
        except Exception as e:
            print(f"Ошибка при загрузке датасета {dataset_name}: {e}")
            # Возвращаем фиктивные данные для демонстрации
            return [
                {
                    "id": 0,
                    "text": "Пациент жалуется на кашель и одышку. Диагноз: бронхит. Прописан амброксол.",
                    "entities": {
                        "SYMPTOM": ["кашель", "одышка"],
                        "DIAGNOSIS": ["бронхит"],
                        "MEDICATION": ["амброксол"],
                        "DOSAGE": [],
                        "DURATION": [],
                        "SIDE_EFFECT": []
                    }
                }
            ]
    
    def create_prompt(self, text: str, language: str = "ru") -> str:
        """
        Создание промпта для извлечения сущностей
        
        Args:
            text: Текст для анализа
            language: Язык текста (ru/en)
            
        Returns:
            Промпт для модели
        """
        if language == "ru":
            # Для русского языка используем специализированный промпт
            prompt = f"""Ты - медицинский ассистент. Твоя задача - извлечь медицинские сущности из текста диалога врача и пациента.

Текст диалога:
{text}

Извлеки следующие типы сущностей:
1. SYMPTOM (Симптом) - симптомы, жалобы пациента
2. DIAGNOSIS (Диагноз) - поставленные диагнозы
3. MEDICATION (Лекарство) - назначенные препараты
4. DOSAGE (Дозировка) - дозировка препаратов
5. DURATION (Продолжительность) - продолжительность лечения
6. SIDE_EFFECT (Побочный эффект) - побочные эффекты препаратов

Ответь в формате JSON с ключами: SYMPTOM, DIAGNOSIS, MEDICATION, DOSAGE, DURATION, SIDE_EFFECT.
Каждый ключ должен содержать список найденных сущностей.
Если сущности определенного типа не найдены, оставь пустой список.

Пример ответа:
{{"SYMPTOM": ["головная боль", "температура"], "DIAGNOSIS": ["грипп"], "MEDICATION": ["парацетамол"], "DOSAGE": ["500 мг"], "DURATION": ["5 дней"], "SIDE_EFFECT": []}}

Ответ:"""
        else:
            # Для английского языка
            prompt = f"""You are a medical assistant. Your task is to extract medical entities from a doctor-patient dialogue.

Dialogue text:
{text}

Extract the following entity types:
1. SYMPTOM - patient symptoms and complaints
2. DIAGNOSIS - diagnosed conditions
3. MEDICATION - prescribed medications
4. DOSAGE - medication dosages
5. DURATION - treatment duration
6. SIDE_EFFECT - medication side effects

Respond in JSON format with keys: SYMPTOM, DIAGNOSIS, MEDICATION, DOSAGE, DURATION, SIDE_EFFECT.
Each key should contain a list of found entities.
If no entities of a certain type are found, leave an empty list.

Example response:
{{"SYMPTOM": ["headache", "fever"], "DIAGNOSIS": ["flu"], "MEDICATION": ["paracetamol"], "DOSAGE": ["500 mg"], "DURATION": ["5 days"], "SIDE_EFFECT": []}}

Response:"""
        
        return prompt
    
    def extract_entities(self, model, tokenizer, text: str, language: str = "ru") -> Dict:
        """
        Извлечение сущностей из текста с помощью модели
        
        Args:
            model: Модель
            tokenizer: Токенизатор
            text: Текст для анализа
            language: Язык текста
            
        Returns:
            Извлеченные сущности
        """
        if model is None or tokenizer is None:
            print("Модель или токенизатор не загружены")
            return {
                "entities": {k: [] for k in self.entity_types},
                "input_tokens": 0,
                "output_tokens": 0,
                "generation_time": 0,
                "tokens_per_second": 0
            }
        
        prompt = self.create_prompt(text, language)
        
        try:
            # Подсчет токенов
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            input_tokens_count = inputs.input_ids.shape[1]
            
            start_time = time.time()
            
            # Генерация ответа
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=300,
                    temperature=0.1,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            generation_time = time.time() - start_time
            
            # Декодирование результата
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Извлечение JSON из ответа
            response_start = generated_text.find("{")
            response_end = generated_text.rfind("}") + 1
            
            if response_start != -1 and response_end > response_start:
                json_str = generated_text[response_start:response_end]
                try:
                    entities = json.loads(json_str)
                except json.JSONDecodeError:
                    entities = {}
            else:
                entities = {}
                
            # Заполнение отсутствующих ключей
            for entity_type in self.entity_types:
                if entity_type not in entities:
                    entities[entity_type] = []
            
            output_tokens_count = outputs.shape[1]
            tokens_per_second = output_tokens_count / generation_time if generation_time > 0 else 0
            
            return {
                "entities": entities,
                "input_tokens": input_tokens_count,
                "output_tokens": output_tokens_count,
                "generation_time": generation_time,
                "tokens_per_second": tokens_per_second
            }
        except Exception as e:
            print(f"Ошибка при извлечении сущностей: {e}")
            return {
                "entities": {k: [] for k in self.entity_types},
                "input_tokens": 0,
                "output_tokens": 0,
                "generation_time": 0,
                "tokens_per_second": 0
            }
    
    def benchmark_models(self, dataset_name: str = "Rexhaif/ru-med-ner", subset_size: int = 10):
        """
        Бенчмарк моделей с квантованием и без
        
        Args:
            dataset_name: Название датасета
            subset_size: Размер подвыборки
        """
        print("=== БЕНЧМАРК МОДЕЛЕЙ ===")
        
        # Загрузка датасета
        dialogs = self.load_dataset(dataset_name, subset_size)
        if not dialogs:
            print("Не удалось загрузить датасет")
            return
        
        results = []
        
        # Тестирование каждой модели
        for model_config in MODELS_TO_TEST:
            print(f"\n--- Тестирование модели: {model_config['name']} ---")
            print(f"Квантование: {'Да' if model_config['quantized'] else 'Нет'}")
            
            # Загрузка модели
            model, tokenizer, load_time = self.load_model(model_config)
            if model is None:
                print("Пропуск модели из-за ошибки загрузки")
                continue
            
            # Метрики производительности
            total_time = 0
            total_input_tokens = 0
            total_output_tokens = 0
            successful_extractions = 0
            
            # Обработка диалогов
            for i, dialog in enumerate(dialogs[:3]):  # Ограничиваем для демонстрации
                print(f"Обработка диалога {i+1}/{min(3, len(dialogs))}")
                
                result = self.extract_entities(
                    model, tokenizer, dialog["text"], 
                    language="ru" if dataset_name == "Rexhaif/ru-med-ner" else "en"
                )
                
                if result["generation_time"] > 0:
                    total_time += result["generation_time"]
                    total_input_tokens += result["input_tokens"]
                    total_output_tokens += result["output_tokens"]
                    successful_extractions += 1
            
            # Освобождение памяти
            if model is not None:
                del model
            if tokenizer is not None:
                del tokenizer
            torch.cuda.empty_cache()
            
            # Расчет средних метрик
            avg_time = total_time / successful_extractions if successful_extractions > 0 else 0
            avg_tokens_per_second = total_output_tokens / total_time if total_time > 0 else 0
            
            result_data = {
                "model": model_config["name"],
                "quantized": model_config["quantized"],
                "load_time_sec": load_time,
                "avg_generation_time_sec": avg_time,
                "total_input_tokens": total_input_tokens,
                "total_output_tokens": total_output_tokens,
                "tokens_per_second": avg_tokens_per_second,
                "successful_extractions": successful_extractions
            }
            
            results.append(result_data)
            print(f"Результаты: {result_data}")
        
        # Вывод сводной таблицы
        print("\n=== СВОДКА БЕНЧМАРКА ===")
        if results:
            df_results = pd.DataFrame(results)
            print(df_results.to_string(index=False))
        else:
            print("Нет результатов для отображения")
        
        return results

def main():
    """Основная функция"""
    print("=== ПРОЕКТ: ИЗВЛЕЧЕНИЕ МЕДИЦИНСКИХ СУЩНОСТЕЙ ИЗ ДИАЛОГОВ ===")
    
    # Создание экземпляра класса
    extractor = MedicalNerExtractor()
    
    # Проверка системных ресурсов
    print("\nПроверка системных ресурсов:")
    extractor.check_system_resources()
    
    # Управление кэшем HuggingFace
    print("\nИнформация о кэше HuggingFace:")
    extractor.manage_huggingface_cache("info")
    
    # Демонстрация работы с русским датасетом
    print("\n1. Работа с русским датасетом Rexhaif/ru-med-ner")
    print("Особенности русского датасета:")
    print("- Содержит только 3 типа сущностей: SYMPTOM, DIAGNOSIS, MEDICATION")
    print("- DOSAGE, DURATION, SIDE_EFFECT отсутствуют в обучающих данных")
    print("- Российские модели могут быть более чувствительны к формулировкам")
    print("- Рекомендуется экспериментировать с промптами")
    
    # Пример извлечения сущностей
    sample_text = "Пациент жалуется на кашель и одышку. Диагноз: бронхит. Прописан амброксол."
    print(f"\nПример текста: {sample_text}")
    
    # Создание промпта
    prompt = extractor.create_prompt(sample_text, language="ru")
    print(f"\nСгенерированный промпт (первые 300 символов):\n{prompt[:300]}...")
    
    # Бенчмарк моделей
    print("\n2. Бенчмарк производительности моделей")
    extractor.benchmark_models(dataset_name="Rexhaif/ru-med-ner", subset_size=5)
    
    print("\n=== РЕКОМЕНДАЦИИ ===")
    print("1. Для русского языка рекомендуется использовать модели:")
    print("   - IlyaGusev/saiga_mistral_7b")
    print("   - ai-forever/ruGPT-3.5-13B")
    print("2. При использовании квантования:")
    print("   - Уменьшается использование памяти")
    print("   - Может немного снижаться точность")
    print("3. Для извлечения сущностей из русского текста:")
    print("   - Фокусируйтесь на SYMPTOM, DIAGNOSIS, MEDICATION")
    print("   - DOSAGE, DURATION, SIDE_EFFECT могут извлекаться хуже")
    print("   - Экспериментируйте с разными промптами")
    
    print("\n=== ВАЖНОЕ ЗАМЕЧАНИЕ ===")
    print("Для полноценной работы с моделями требуется:")
    print("1. Достаточный объем оперативной памяти (16 ГБ и более)")
    print("2. Для моделей размером 13B - видеокарта с 16 ГБ видеопамяти")
    print("3. Настройка доступа к HuggingFace (huggingface-cli login)")
    print("4. Стабильное интернет-соединение для загрузки моделей")

if __name__ == "__main__":
    main()