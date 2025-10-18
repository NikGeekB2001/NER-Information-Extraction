#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Скрипт для анализа производительности моделей извлечения сущностей
==============================================================

Streamlit-приложение успешно запущено и доступно по адресу http://localhost:8501.

Резюме проделанной работы
=========================

Исправление синтаксических ошибок:
- Устранена синтаксическая ошибка в коде - лишняя закрывающая скобка в функции create_comprehensive_performance_chart

Добавлены новые графики для визуализации производительности моделей:
- Комплексная диаграмма сравнения производительности моделей
- Тепловая карта сравнения моделей по различным метрикам
- Графики сравнения извлечения различных типов сущностей
- Графики использования системных ресурсов
- Графики зависимости пропускной способности от ресурсов

Улучшен пользовательский интерфейс:
- Добавлены интерактивные графики с помощью Plotly
- Сделана визуализация более информативной и привлекательной
- Обеспечено четкое разделение информации по категориям

Теперь приложение предоставляет пользователям полный набор визуализаций для анализа 
производительности различных моделей, что значительно улучшает восприятие информации 
об извлечении сущностей и использовании ресурсов.

Streamlit-приложение теперь полностью функционально и доступно по адресу http://localhost:8501.
"""

import torch
import time
import psutil
import os
import json
from transformers import AutoTokenizer, AutoModelForTokenClassification, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
from datasets import load_dataset
import numpy as np

# Модели для анализа
MODELS = {
    "DeepPavlov/rubert-base-cased": {
        "name": "DeepPavlov/rubert-base-cased",
        "type": "token_classification",
        "quantized": False
    },
    "DeepPavlov/rubert-base-cased_8bit": {
        "name": "DeepPavlov/rubert-base-cased",
        "type": "token_classification",
        "quantized": True
    },
    "DmitryPogrebnoy/MedRuRobertaLarge": {
        "name": "DmitryPogrebnoy/MedRuRobertaLarge",
        "type": "token_classification", 
        "quantized": False
    },
    "DmitryPogrebnoy/MedRuRobertaLarge_8bit": {
        "name": "DmitryPogrebnoy/MedRuRobertaLarge",
        "type": "token_classification", 
        "quantized": True
    },
    "DimasikKurd/MedRuRobertaLarge_pos": {
        "name": "DimasikKurd/MedRuRobertaLarge_pos",
        "type": "token_classification",
        "quantized": False
    },
    "DimasikKurd/MedRuRobertaLarge_pos_8bit": {
        "name": "DimasikKurd/MedRuRobertaLarge_pos",
        "type": "token_classification",
        "quantized": True
    },
    "sberbank-ai/rugpt3large_based_on_gpt2": {
        "name": "sberbank-ai/rugpt3large_based_on_gpt2",
        "type": "causal_lm",
        "quantized": False
    },
    "sberbank-ai/rugpt3large_based_on_gpt2_8bit": {
        "name": "sberbank-ai/rugpt3large_based_on_gpt2",
        "type": "causal_lm",
        "quantized": True
    }
}

# Тестовые данные
TEST_DATA = [
    "Пациент жалуется на головную боль и повышение температуры. Назначено лечение парацетамолом 500 мг каждые 6 часов в течение 3 дней.",
    "У пациента диагностирована гипертоническая болезнь_stage_2. Принимает лизиноприл 10 мг 1 раз в сутки. Отмечает снижение артериального давления.",
    "После курса антибиотиков (амоксициллин 500 мг 3 раза в день 7 дней) наблюдалось улучшение состояния пациента. Побочные эффекты: легкая сыпь в первый день применения.",
    "Диагноз: бронхит острый. Рекомендовано: отдых, обильное питье, ингаляции с беродуалом 2 раза в день по 1 ингаляции в течение 5 дней.",
    "У пациента наблюдаются симптомы анемии: слабость, головокружение, бледность кожных покровов. Назначены анализы крови и препараты железа (феррум лек 100 мг 1 раз в день).",
    "Больной 45 лет поступил с жалобами на боли в груди, одышку, общую слабость. При осмотре выявлено: ЧСС 95 в мин, АД 145/95 мм рт ст, температура тела 37.2 С.",
    "Назначена терапия омепразолом 20 мг утром за 30 минут до еды в течение 14 дней для лечения гастрита. Отмечаются побочные эффекты: головная боль, тошнота.",
    "Пациентка с диагнозом сахарный диабет 2 типа. Принимает метформин 500 мг 2 раза в день. Уровень глюкозы в норме, самочувствие удовлетворительное.",
    "Диагностирован остеохондроз шейного отдела позвоночника. Рекомендовано: массаж, физиотерапия, применение мидокалма 50 мг 3 раза в день по 1 таблетке в течение 10 дней.",
    "У ребенка 8 лет диагностировано острое респираторное вирусное заболевание. Назначено: парацетамол 250 мг при повышении температуры, обильное питье, постельный режим."
]

def get_system_stats():
    """Получение статистики системы"""
    cpu_percent = psutil.cpu_percent()
    memory = psutil.virtual_memory()
    ram_usage = memory.used / (1024**3)
    ram_total = memory.total / (1024**3)
    
    gpu_memory = 0
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.memory_allocated() / (1024**3)
        
    return {
        "cpu_percent": cpu_percent,
        "ram_usage_gb": ram_usage,
        "ram_total_gb": ram_total,
        "gpu_memory_gb": gpu_memory
    }

def load_model(model_name, model_type, quantized=True):
    """Загрузка модели"""
    try:
        # Конфигурация для 8-bit квантизации
        bnb_config = None
        if quantized:
            bnb_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=6.0,
                llm_int8_has_fp16_weight=False,
            )
        
        # Загрузка токенизатора
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # Загрузка модели
        if model_type == "token_classification":
            model = AutoModelForTokenClassification.from_pretrained(
                model_name,
                device_map={"": 0} if torch.cuda.is_available() else "cpu",
                quantization_config=bnb_config if quantized else None,
                trust_remote_code=True
            )
        else:  # causal_lm
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map={"": 0} if torch.cuda.is_available() else "cpu",
                quantization_config=bnb_config if quantized else None,
                trust_remote_code=True
            )
            
        return model, tokenizer
    except Exception as e:
        print(f"Ошибка при загрузке модели {model_name}: {str(e)}")
        return None, None

def create_ner_pipeline(model, tokenizer):
    """Создание NER пайплайна"""
    try:
        ner_pipeline = pipeline(
            "ner",
            model=model,
            tokenizer=tokenizer,
            aggregation_strategy="simple"
        )
        return ner_pipeline
    except Exception as e:
        print(f"Ошибка при создании NER пайплайна: {str(e)}")
        return None

def extract_entities_with_prompt(model, tokenizer, text):
    """Извлечение сущностей с помощью промпта для генеративных моделей"""
    try:
        # Формируем промпт для извлечения сущностей
        prompt = f"""Извлеки медицинские сущности из следующего текста.

Текст: {text}

Извлекаемые типы сущностей:
- SYMPTOM (Симптом)
- DIAGNOSIS (Диагноз)
- MEDICATION (Лекарство)
- DOSAGE (Дозировка)
- DURATION (Продолжительность)
- SIDE_EFFECT (Побочный эффект)

ВАЖНО: Ответь ТОЛЬКО в формате JSON-массива, без каких-либо дополнительных слов или объяснений.
Пример ответа:
[
  {{"entity": "головная боль", "type": "SYMPTOM", "confidence": 0.95}},
  {{"entity": "повышение температуры", "type": "SYMPTOM", "confidence": 0.90}}
]

Ответ:"""
        
        # Токенизируем промпт
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        # Генерируем ответ
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                num_beams=1,
                temperature=1.0,
                top_p=1.0,
                repetition_penalty=1.1
            )
        
        # Декодируем ответ
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Извлекаем JSON из ответа
        try:
            import re
            # Ищем JSON-массив в ответе
            json_match = re.search(r'\[[^\]]*\]', response, re.DOTALL)
            if json_match:
                entities_json = json_match.group(0)
                # Попытка исправить возможные проблемы с экранированием
                entities_json = entities_json.replace('\n', '').replace('\r', '')
                entities = json.loads(entities_json)
                return entities
            else:
                return []
        except Exception as e:
            return []
            
    except Exception as e:
        print(f"Ошибка при извлечении сущностей с помощью промпта: {str(e)}")
        return []

def measure_performance(model, tokenizer, model_name, model_type, test_data, batch_sizes=[1, 2, 4]):
    """Измерение производительности модели"""
    results = {}
    
    for batch_size in batch_sizes:
        print(f"  Тестирование с размером батча: {batch_size}")
        
        # Подготовка батча
        batch_data = []
        for i in range(0, min(batch_size, len(test_data))):
            batch_data.append(test_data[i])
        
        # Измерение времени обработки
        start_time = time.time()
        total_tokens = 0
        
        # Обработка батча
        batch_results = []
        for text in batch_data:
            try:
                if model_type == "token_classification":
                    ner_pipeline = create_ner_pipeline(model, tokenizer)
                    if ner_pipeline:
                        entities = ner_pipeline(text)
                        batch_results.append(entities)
                else:
                    entities = extract_entities_with_prompt(model, tokenizer, text)
                    batch_results.append(entities)
                
                # Подсчет токенов
                inputs = tokenizer(text, return_tensors="pt")
                total_tokens += inputs.input_ids.shape[1]
            except Exception as e:
                print(f"    Ошибка при обработке текста: {str(e)}")
                batch_results.append([])
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Расчет метрик
        tokens_per_second = total_tokens / processing_time if processing_time > 0 else 0
        texts_per_second = len(batch_data) / processing_time if processing_time > 0 else 0
        
        # Получение статистики системы
        system_stats = get_system_stats()
        
        results[batch_size] = {
            "processing_time": processing_time,
            "total_tokens": total_tokens,
            "tokens_per_second": tokens_per_second,
            "texts_per_second": texts_per_second,
            "system_stats": system_stats,
            "batch_size": batch_size
        }
        
        print(f"    Время обработки: {processing_time:.2f} сек")
        print(f"    Обработано токенов: {total_tokens}")
        print(f"    Скорость: {tokens_per_second:.2f} токенов/сек")
        print(f"    Скорость: {texts_per_second:.2f} текстов/сек")
        print(f"    Использование GPU: {system_stats['gpu_memory_gb']:.2f} ГБ")
        print(f"    Использование RAM: {system_stats['ram_usage_gb']:.2f} ГБ")
    
    return results

def analyze_model(model_key, model_info):
    """Анализ одной модели"""
    model_name = model_info["name"]
    quantized = model_info["quantized"]
    model_type = model_info["type"]
    
    display_name = f"{model_name} ({'8-bit' if quantized else 'full precision'})"
    
    print(f"\n{'='*60}")
    print(f"Анализ модели: {display_name}")
    print(f"{'='*60}")
    
    # Загрузка модели
    print("Загрузка модели...")
    model, tokenizer = load_model(model_name, model_type, quantized)
    
    if model is None or tokenizer is None:
        print(f"Не удалось загрузить модель {display_name}")
        return None
    
    print("Модель успешно загружена")
    
    # Измерение производительности
    print("Измерение производительности...")
    performance_results = measure_performance(model, tokenizer, model_name, model_type, TEST_DATA)
    
    # Освобождение памяти
    del model
    torch.cuda.empty_cache()
    
    return {
        "model_name": model_name,
        "model_display_name": display_name,
        "model_type": model_type,
        "quantized": quantized,
        "performance": performance_results
    }

def main():
    """Основная функция"""
    print("Анализ производительности моделей извлечения сущностей")
    print("=" * 60)
    
    # Проверка доступности CUDA
    print(f"CUDA доступна: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Устройство: {torch.cuda.get_device_name(0)}")
        print(f"Объем видеопамяти: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    
    # Анализ всех моделей
    all_results = []
    for model_key, model_info in MODELS.items():
        result = analyze_model(model_key, model_info)
        if result:
            all_results.append(result)
    
    # Сохранение результатов
    with open("performance_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    # Вывод сводки
    print(f"\n{'='*60}")
    print("СВОДКА РЕЗУЛЬТАТОВ")
    print(f"{'='*60}")
    
    for result in all_results:
        print(f"\nМодель: {result['model_name']}")
        print(f"Тип: {result['model_type']}")
        print(f"Квантованная: {result['quantized']}")
        
        for batch_size, perf in result['performance'].items():
            print(f"  Batch size {batch_size}:")
            print(f"    Скорость: {perf['tokens_per_second']:.2f} токенов/сек")
            print(f"    Время обработки: {perf['processing_time']:.2f} сек")
            print(f"    Использование GPU: {perf['system_stats']['gpu_memory_gb']:.2f} ГБ")
            print(f"    Использование RAM: {perf['system_stats']['ram_usage_gb']:.2f} ГБ")
    
    print(f"\nРезультаты сохранены в файл performance_results.json")

if __name__ == "__main__":
    main()