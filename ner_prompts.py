#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Промпт-инжиниринг для русскоязычных моделей при извлечении медицинских сущностей
================================================================================

Этот файл содержит специализированные промпты и методы для работы с русскоязычными 
моделями при извлечении медицинских сущностей из текстов на русском языке.

Особенности русских моделей:
- Более чувствительны к формулировкам
- Могут хуже извлекать DOSAGE, DURATION, SIDE_EFFECT из-за недостатка обучающих данных
- Требуют адаптации промптов и подходов
"""

import json
import re
from typing import Dict, List, Tuple
from dataclasses import dataclass

@dataclass
class PromptTemplate:
    """Шаблон промпта для извлечения сущностей"""
    name: str
    template: str
    description: str
    entities_focus: List[str]

class RussianMedicalNerPrompts:
    """Класс для работы с промптами для русскоязычных медицинских моделей"""
    
    def __init__(self):
        """Инициализация промптов для русскоязычных моделей"""
        self.entity_types = {
            "SYMPTOM": "Симптом",
            "DIAGNOSIS": "Диагноз", 
            "MEDICATION": "Лекарство",
            "DOSAGE": "Дозировка",
            "DURATION": "Продолжительность",
            "SIDE_EFFECT": "Побочный эффект"
        }
        
        # Основные русскоязычные модели для тестирования
        self.models_to_test = [
            {"name": "IlyaGusev/saiga_mistral_7b", "quantized": True},
            {"name": "ai-forever/ruGPT-3.5-13B", "quantized": True},
            {"name": "CarlBrendt/ruMistral-7b-v0.1-IE", "quantized": True}
        ]
        
        # Создание различных шаблонов промптов
        self.prompts = self._create_prompt_templates()
    
    def _create_prompt_templates(self) -> Dict[str, PromptTemplate]:
        """Создание различных шаблонов промптов для экспериментов"""
        templates = {}
        
        # Базовый промпт с инструкцией на русском
        templates["basic_russian"] = PromptTemplate(
            name="basic_russian",
            template="""Ты - медицинский ассистент. Твоя задача - извлечь медицинские сущности из текста диалога врача и пациента.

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
{example}

Ответ:""",
            description="Базовый промпт с инструкцией на русском языке",
            entities_focus=["SYMPTOM", "DIAGNOSIS", "MEDICATION", "DOSAGE", "DURATION", "SIDE_EFFECT"]
        )
        
        # Промпт с фокусом на основные сущности (из-за проблем с DOSAGE, DURATION, SIDE_EFFECT)
        templates["core_entities"] = PromptTemplate(
            name="core_entities",
            template="""Ты - медицинский ассистент. Твоя задача - извлечь ключевые медицинские сущности из текста диалога врача и пациента.

Текст диалога:
{text}

Извлеки ТОЛЬКО следующие типы сущностей:
1. SYMPTOM (Симптом) - симптомы, жалобы пациента
2. DIAGNOSIS (Диагноз) - поставленные диагнозы
3. MEDICATION (Лекарство) - назначенные препараты

Ответь в формате JSON с ключами: SYMPTOM, DIAGNOSIS, MEDICATION.
Каждый ключ должен содержать список найденных сущностей.
Если сущности определенного типа не найдены, оставь пустой список.
Если модель не может извлечь DOSAGE, DURATION, SIDE_EFFECT из-за недостатка обучающих данных, 
фокусируйся только на основных сущностях.

Пример ответа:
{example}

Ответ:""",
            description="Промпт с фокусом только на основные сущности",
            entities_focus=["SYMPTOM", "DIAGNOSIS", "MEDICATION"]
        )
        
        # Промпт с few-shot примерами
        templates["few_shot"] = PromptTemplate(
            name="few_shot",
            template="""Ты - медицинский ассистент. Твоя задача - извлечь медицинские сущности из текста диалога врача и пациента.

Примеры:
Пример 1:
Текст: "Пациент жалуется на сильную головную боль и повышенную температуру. Поставлен диагноз - грипп. Назначено принимать парацетамол по 500 мг три раза в день в течение 5 дней."
Ответ: {{"SYMPTOM": ["головная боль", "температура"], "DIAGNOSIS": ["грипп"], "MEDICATION": ["парацетамол"], "DOSAGE": ["500 мг"], "DURATION": ["5 дней"], "SIDE_EFFECT": []}}

Пример 2:
Текст: "У пациента наблюдается кашель и одышка. Диагноз - бронхит. Прописан амброксол. Пациент отметил тошноту после приема."
Ответ: {{"SYMPTOM": ["кашель", "одышка"], "DIAGNOSIS": ["бронхит"], "MEDICATION": ["амброксол"], "DOSAGE": [], "DURATION": [], "SIDE_EFFECT": ["тошнота"]}}

Теперь твоя очередь:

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

Ответ:""",
            description="Промпт с few-shot примерами",
            entities_focus=["SYMPTOM", "DIAGNOSIS", "MEDICATION", "DOSAGE", "DURATION", "SIDE_EFFECT"]
        )
        
        # Промпт с пошаговой инструкцией
        templates["step_by_step"] = PromptTemplate(
            name="step_by_step",
            template="""Ты - медицинский ассистент. Твоя задача - пошагово извлечь медицинские сущности из текста диалога врача и пациента.

Текст диалога:
{text}

Выполни следующие шаги:
1. Прочитай текст диалога внимательно
2. Найди все симптомы пациента (SYMPTOM)
3. Найди все поставленные диагнозы (DIAGNOSIS)
4. Найди все назначенные лекарства (MEDICATION)
5. Найди все упоминания дозировок (DOSAGE)
6. Найди все упоминания продолжительности лечения (DURATION)
7. Найди все упоминания побочных эффектов (SIDE_EFFECT)
8. Сформируй ответ в формате JSON

Ответь ТОЛЬКО в формате JSON с ключами: SYMPTOM, DIAGNOSIS, MEDICATION, DOSAGE, DURATION, SIDE_EFFECT.
Каждый ключ должен содержать список найденных сущностей.
Если сущности определенного типа не найдены, оставь пустой список.

Пример ответа:
{example}

Ответ:""",
            description="Промпт с пошаговой инструкцией",
            entities_focus=["SYMPTOM", "DIAGNOSIS", "MEDICATION", "DOSAGE", "DURATION", "SIDE_EFFECT"]
        )
        
        return templates
    
    def get_prompt(self, template_name: str, text: str, example: str = None) -> str:
        """
        Получение промпта по имени шаблона
        
        Args:
            template_name: Имя шаблона
            text: Текст для анализа
            example: Пример ответа (опционально)
            
        Returns:
            Сформированный промпт
        """
        if template_name not in self.prompts:
            raise ValueError(f"Шаблон '{template_name}' не найден")
        
        template = self.prompts[template_name]
        
        # Если пример не предоставлен, используем стандартный
        if example is None:
            example = '{"SYMPTOM": ["головная боль", "температура"], "DIAGNOSIS": ["грипп"], "MEDICATION": ["парацетамол"], "DOSAGE": ["500 мг"], "DURATION": ["5 дней"], "SIDE_EFFECT": []}'
        
        # Формируем промпт
        prompt = template.template.format(text=text, example=example)
        return prompt
    
    def get_entity_focus(self, template_name: str) -> List[str]:
        """
        Получение списка сущностей, на которых фокусируется промпт
        
        Args:
            template_name: Имя шаблона
            
        Returns:
            Список сущностей
        """
        if template_name not in self.prompts:
            raise ValueError(f"Шаблон '{template_name}' не найден")
        
        return self.prompts[template_name].entities_focus
    
    def create_adaptive_prompt(self, text: str, previous_results: List[Dict] = None) -> str:
        """
        Создание адаптивного промпта на основе предыдущих результатов
        
        Args:
            text: Текст для анализа
            previous_results: Результаты предыдущих извлечений (опционально)
            
        Returns:
            Адаптивный промпт
        """
        # Если есть предыдущие результаты, анализируем их для адаптации
        if previous_results and len(previous_results) > 0:
            # Подсчитываем, какие сущности чаще всего извлекаются
            entity_stats = {}
            for result in previous_results[-5:]:  # Анализируем последние 5 результатов
                for entity_type in self.entity_types:
                    if entity_type in result and result[entity_type]:
                        entity_stats[entity_type] = entity_stats.get(entity_type, 0) + 1
            
            # Если DOSAGE, DURATION, SIDE_EFFECT редко извлекаются, 
            # используем промпт с фокусом на основные сущности
            rarely_extracted = ["DOSAGE", "DURATION", "SIDE_EFFECT"]
            rarely_count = sum(1 for et in rarely_extracted if entity_stats.get(et, 0) < 2)
            
            if rarely_count >= 2:
                return self.get_prompt("core_entities", text)
        
        # По умолчанию используем few-shot промпт
        return self.get_prompt("few_shot", text)
    
    def parse_model_response(self, response_text: str, expected_entities: List[str] = None) -> Dict[str, List[str]]:
        """
        Парсинг ответа модели с учетом ожидаемых сущностей
        
        Args:
            response_text: Текст ответа модели
            expected_entities: Ожидаемые сущности (опционально)
            
        Returns:
            Словарь с извлеченными сущностями
        """
        # Поиск JSON в ответе модели
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1
        
        if json_start == -1 or json_end == 0:
            # Если JSON не найден, попробуем извлечь сущности другими способами
            return self._extract_entities_fallback(response_text, expected_entities)
        
        json_text = response_text[json_start:json_end]
        
        try:
            # Парсинг JSON
            entities = json.loads(json_text)
            
            # Проверка, что все типы сущностей присутствуют
            entity_list = expected_entities or list(self.entity_types.keys())
            for entity_type in entity_list:
                if entity_type not in entities:
                    entities[entity_type] = []
                    
            return entities
        except json.JSONDecodeError:
            # Если не удалось распарсить JSON, используем резервный метод
            return self._extract_entities_fallback(response_text, expected_entities)
    
    def _extract_entities_fallback(self, response_text: str, expected_entities: List[str] = None) -> Dict[str, List[str]]:
        """
        Резервный метод извлечения сущностей, если основной метод не сработал
        
        Args:
            response_text: Текст ответа модели
            expected_entities: Ожидаемые сущности (опционально)
            
        Returns:
            Словарь с извлеченными сущностями
        """
        entities = {}
        entity_list = expected_entities or list(self.entity_types.keys())
        
        # Инициализация пустых списков для всех типов сущностей
        for entity_type in entity_list:
            entities[entity_type] = []
        
        # Попытка извлечь сущности с помощью регулярных выражений
        # Это базовая реализация, в реальном проекте может быть сложнее
        text_lower = response_text.lower()
        
        # Простые паттерны для извлечения (для демонстрации)
        if "SYMPTOM" in entities:
            symptom_patterns = [r"симптом(?:ы)?:?\s*\[([^\]]+)\]", r"жалоб(?:ы)?:?\s*\[([^\]]+)\]"]
            for pattern in symptom_patterns:
                matches = re.findall(pattern, text_lower)
                if matches:
                    for match in matches:
                        # Простое разделение по запятым
                        symptoms = [s.strip().strip('"\'') for s in match.split(',')]
                        entities["SYMPTOM"].extend(symptoms)
        
        if "MEDICATION" in entities:
            medication_patterns = [r"лекарств(?:о|а):?\s*\[([^\]]+)\]"]
            for pattern in medication_patterns:
                matches = re.findall(pattern, text_lower)
                if matches:
                    for match in matches:
                        medications = [m.strip().strip('"\'') for m in match.split(',')]
                        entities["MEDICATION"].extend(medications)
        
        return entities

# Специализированный класс для работы с русским датасетом
class RussianMedicalDataset:
    """Класс для работы с русскоязычным медицинским датасетом"""
    
    def __init__(self):
        """Инициализация работы с русским датасетом"""
        self.dataset_info = {
            "name": "Rexhaif/ru-med-ner",
            "description": "Русскоязычный датасет для медицинской NER разметки",
            "entities": ["SYMPTOM", "DIAGNOSIS", "MEDICATION"],
            "notes": "Датасет имеет train/test split и содержит только 3 основные сущности"
        }
    
    def get_dataset_focus_info(self) -> Dict:
        """
        Получение информации о фокусе датасета
        
        Returns:
            Информация о датасете и рекомендациях
        """
        return {
            "dataset_name": self.dataset_info["name"],
            "recommended_entities": self.dataset_info["entities"],
            "notes": self.dataset_info["notes"],
            "recommendations": [
                "Сфокусируйтесь на извлечении SYMPTOM, DIAGNOSIS, MEDICATION",
                "DOSAGE, DURATION, SIDE_EFFECT могут быть сложны для извлечения",
                "Используйте промпты с фокусом на основные сущности",
                "Экспериментируйте с few-shot prompting",
                "Российские модели могут быть более чувствительны к формулировкам",
                "Меняйте формулировки инструкций для лучшего результата"
            ]
        }

# Функции для тестирования различных промптов
def test_prompt_variants(text: str) -> Dict[str, str]:
    """
    Тестирование различных вариантов промптов на одном тексте
    
    Args:
        text: Текст для тестирования
        
    Returns:
        Словарь с различными вариантами промптов
    """
    prompt_engine = RussianMedicalNerPrompts()
    
    prompt_variants = {}
    for template_name in prompt_engine.prompts.keys():
        try:
            prompt_variants[template_name] = prompt_engine.get_prompt(template_name, text)
        except Exception as e:
            prompt_variants[template_name] = f"Ошибка создания промпта: {e}"
    
    return prompt_variants

# Пример использования
if __name__ == "__main__":
    # Создание экземпляра класса для работы с промптами
    prompt_engine = RussianMedicalNerPrompts()
    
    # Тестовый текст
    test_text = "Пациент Иванов И.И. жалуется на сильную головную боль и повышенную температуру. Поставлен диагноз - острый бронхит. Назначено принимать амброксол по 30 мг два раза в день в течение 7 дней. Пациент отметил тошноту после приема препарата."
    
    print("=== Примеры различных промптов для русскоязычных моделей ===\n")
    
    # Пример базового промпта
    basic_prompt = prompt_engine.get_prompt("basic_russian", test_text)
    print("1. Базовый промпт:")
    print(basic_prompt[:500] + "..." if len(basic_prompt) > 500 else basic_prompt)
    print("\n" + "="*80 + "\n")
    
    # Пример промпта с фокусом на основные сущности
    core_prompt = prompt_engine.get_prompt("core_entities", test_text)
    print("2. Промпт с фокусом на основные сущности:")
    print(core_prompt[:500] + "..." if len(core_prompt) > 500 else core_prompt)
    print("\n" + "="*80 + "\n")
    
    # Пример промпта с few-shot
    few_shot_prompt = prompt_engine.get_prompt("few_shot", test_text)
    print("3. Промпт с few-shot примерами:")
    print(few_shot_prompt[:500] + "..." if len(few_shot_prompt) > 500 else few_shot_prompt)
    print("\n" + "="*80 + "\n")
    
    # Информация о русском датасете
    print("=== Информация о русском медицинском датасете ===")
    dataset_handler = RussianMedicalDataset()
    dataset_info = dataset_handler.get_dataset_focus_info()
    
    print(f"Датасет: {dataset_info['dataset_name']}")
    print(f"Рекомендуемые сущности: {', '.join(dataset_info['recommended_entities'])}")
    print(f"Примечания: {dataset_info['notes']}")
    print("\nРекомендации:")
    for i, rec in enumerate(dataset_info['recommendations'], 1):
        print(f"  {i}. {rec}")