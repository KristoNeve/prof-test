import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Настройка страницы
st.set_page_config(page_title="Профориентатор", page_icon="🎓")
st.title("🎓Тест на профориентацию")
st.write("Оцените утверждения и опишите свои интересы, чтобы получить точный результат.")

# Загружаем модель
@st.cache_resource
def load_model():
    return joblib.load('profik_model.pkl')
model = load_model()

# Загружаем данные о профессиях из Excel (с кэшированием)
@st.cache_data
def load_professions():
    try:
        df = pd.read_excel('Крис.xlsx', sheet_name='Лист1')
        return df
    except Exception as e:
        return None

professions_df = load_professions()

# Список сфер
spheres_order = ['Техника', 'Люди', 'Творчество', 'Данные', 'Природа', 'Спорт']

# --- 1. БЛОК ПОЛЗУНКОВ ---
# --- 1. БЛОК ПОЛЗУНКОВ ---
st.markdown("### 1. Оцените свои интересы (от 1 до 10)")
answers = {}

# Автоматически создаем ползунки из Excel (Лист2)
try:
    # Читаем лист с вопросами
    questions_df = pd.read_excel('Крис.xlsx', sheet_name='Лист2')
    
    for index, row in questions_df.iterrows():
        q_num = row['№']
        q_text = row['Вопрос']
        answers[q_num] = st.slider(f"{q_num}. {q_text}", 1, 10, 5)
        
except Exception as e:
    st.error(f"Ошибка при загрузке вопросов: {e}")

# --- 2. ТЕКСТОВЫЙ БЛОК ---
st.markdown("### 2. Расскажите о себе")
st.info("Это текстовый блок. Напиши, что ты любишь (например: я люблю читать, играть в волейбол, изучать программирование и т.д.)")
user_text = st.text_area("Ваш текст:", placeholder="Например: я обожаю кодить по ночам и решать сложные логические задачи...")

# Ключевые слова для анализа текста
keywords = {
    'Техника': ['код', 'кодить', 'программировать', 'техника', 'робот', 'железо', 'компьютер', 'гаджет', 'дрон'],
    'Люди': ['общаться', 'помогать', 'люди', 'психология', 'лечить', 'учить', 'дети', 'клиенты'],
    'Творчество': ['рисовать', 'дизайн', 'писать', 'фото', 'музыка', 'творить', 'искусство', 'креатив'],
    'Данные': ['цифры', 'анализ', 'таблицы', 'статистика', 'данные', 'математика', 'логика'],
    'Природа': ['животные', 'растения', 'экология', 'природа', 'биология', 'лес', 'земля'],
    'Спорт': ['спорт', 'тренировка', 'бег', 'футбол', 'фитнес', 'соревнования', 'активный']
}

# --- 3. КНОПКА И РЕЗУЛЬТАТ ---
if st.button("Узнать профессию", type="primary"):
    
    # 1. Считаем баллы с ползунков
    # 1. Собираем баллы с ползунков и распределяем по сферам
    test_scores = {s: 0.0 for s in spheres_order}
    sphere_counts = {s: 0 for s in spheres_order}
    
    # Проходимся по всем вопросам из Excel и смотрим, что выбрал пользователь
    for index, row in questions_df.iterrows():
        q_num = row['№']
        sphere = str(row['Сфера']).strip()
        
        if q_num in answers and sphere in test_scores:
            # Переводим оценку 1-10 в шкалу 0-1
            score = answers[q_num] / 10.0 
            test_scores[sphere] += score
            sphere_counts[sphere] += 1
            
    # Считаем средний балл по каждой сфере
    for s in spheres_order:
        if sphere_counts[s] > 0:
            test_scores[s] = test_scores[s] / sphere_counts[s]
        else:
            test_scores[s] = 0.0
            
    # 2. Считаем баллы с текста (как и раньше)
    text_scores = {s: 0.0 for s in spheres_order}
    text_lower = user_text.lower()
    
    for sphere, words in keywords.items():
        for word in words:
            count = text_lower.count(word)
            text_scores[sphere] += count * 0.2
            
    for s in spheres_order:
        text_scores[s] = min(1.0, text_scores[s])
        
    # 3. Суммируем баллы
    combined_scores = {s: (test_scores[s] + text_scores[s]) / 2.0 for s in spheres_order}
    
    # 4. Отправляем в модель
    features = np.array([[combined_scores[s] for s in spheres_order]])
    probabilities = model.predict_proba(features)[0]
    
    # Сглаживаем проценты
    probabilities = probabilities ** 2 
    probabilities = probabilities / probabilities.sum()
    
    best_class_index = np.argmax(probabilities)
    best_sphere = model.classes_[best_class_index]
    best_prob = probabilities[best_class_index]
    
    # --- ВЫВОД РЕЗУЛЬТАТА ---
    st.markdown("---")
    st.success(f"### 🎯 Рекомендуемая сфера: {best_sphere}")
    st.info(f"Уверенность модели: {round(float(best_prob)*100)}%")
    
    st.bar_chart(dict(zip(model.classes_, probabilities)))
    
    # --- ВЫВОД ТОП-5 ПРОФЕССИЙ ---
    if professions_df is not None:
#        st.markdown(f"### 💼Топ-5 профессий в сфере «{best_sphere}»:")
        
        sphere_professions = professions_df[professions_df['Сфера'].str.strip() == best_sphere]

        if not sphere_professions.empty:
            top_5 = sphere_professions.head(5)
            
            st.markdown("### 💼Топ-5 профессий в сфере «" + str(best_sphere) + "»:")
            
            html_table = """<table style="width: 100%; border-collapse: collapse; font-family: sans-serif; font-size: 15px;">
<tr style="background-color: #f8f9fa; color: #333;">
<th style="padding: 12px; border-bottom: 2px solid #dee2e6; text-align: left;">Профессия</th>
<th style="padding: 12px; border-bottom: 2px solid #dee2e6; text-align: left;">Описание</th>
<th style="padding: 12px; border-bottom: 2px solid #dee2e6; text-align: left;">Зарплата</th>
<th style="padding: 12px; border-bottom: 2px solid #dee2e6; text-align: left;">Путь роста</th>
</tr>"""
            
            for index, row in top_5.iterrows():
                html_table += "<tr>"
                html_table += f"<td style='padding: 12px; border-bottom: 1px solid #dee2e6; font-weight: bold; color: #1f77b4;'>{row['Профессия']}</td>"
                html_table += f"<td style='padding: 12px; border-bottom: 1px solid #dee2e6; line-height: 1.4;'>{row['Описание']}</td>"
                html_table += f"<td style='padding: 12px; border-bottom: 1px solid #dee2e6; color: #28a745; font-weight: bold;'>{row['Зарплата от']} - {row['Зарплата до']} ₽</td>"
                html_table += f"<td style='padding: 12px; border-bottom: 1px solid #dee2e6;'>{row['Путь роста']}</td>"
                html_table += "</tr>"
            
            html_table += "</table>"
            
            st.markdown(html_table, unsafe_allow_html=True)
            
        else:
            st.warning("В базе пока нет профессий для этой сферы.")
    else:
        st.error("Не удалось загрузить базу профессий (Крис.xlsx).")












                
               
    
    
    
    
