import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Настройка страницы
st.set_page_config(page_title="Профориентатор", page_icon="🎓")
st.title("🎓 Тест на профориентацию")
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
st.markdown("### 1. Оцените свои интересы (от 1 до 10)")
answers = {}
answers['Техника'] = st.slider("Люблю разбираться в технике и механизмах", 1, 10, 5)
answers['Люди'] = st.slider("Мне нравится помогать людям и общаться с ними", 1, 10, 5)
answers['Творчество'] = st.slider("Я люблю рисовать, писать или создавать что-то новое", 1, 10, 5)
answers['Данные'] = st.slider("Мне нравится работать с цифрами, таблицами и аналитикой", 1, 10, 5)
answers['Природа'] = st.slider("Мне интересно изучать животных, растения и экологию", 1, 10, 5)
answers['Спорт'] = st.slider("Я люблю спорт и активный образ жизни", 1, 10, 5)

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
    
    # 1. Считаем баллы с ползунков (от 0 до 1)
    test_scores = {s: answers[s] / 10.0 for s in spheres_order}
    
    # 2. Считаем баллы с текста (сколько раз встретилось слово)
    text_scores = {s: 0.0 for s in spheres_order}
    text_lower = user_text.lower()
    
    for sphere, words in keywords.items():
        for word in words:
            # Считаем, сколько раз слово встретилось в тексте
            count = text_lower.count(word)
            text_scores[sphere] += count * 0.2 # Каждое слово дает +0.2 к сфере
            
    # Ограничиваем максимум текста единицей (1.0), чтобы не перевешивало
    for s in spheres_order:
        text_scores[s] = min(1.0, text_scores[s])
        
    # 3. СУММИРУЕМ баллы (тест + текст) и делим на 2 для нормализации
    combined_scores = {s: (test_scores[s] + text_scores[s]) / 2.0 for s in spheres_order}
    
    # 4. Отправляем в модель
    features = np.array([[combined_scores[s] for s in spheres_order]])
    probabilities = model.predict_proba(features)[0]
    
    # Сглаживаем проценты (возводим в квадрат для большей уверенности)
    probabilities = probabilities ** 2 
    probabilities = probabilities / probabilities.sum()
    
    best_class_index = np.argmax(probabilities)
    best_sphere = model.classes_[best_class_index]
    best_prob = probabilities[best_class_index]
    
    # --- ВЫВОД РЕЗУЛЬТАТА ---
    st.markdown("---")
    st.success(f"### 🎯 Рекомендуемая сфера: {best_sphere}")
    st.info(f"Уверенность модели: {round(float(best_prob)*100)}%")
    
    # График вероятностей по сферам
    st.bar_chart(dict(zip(model.classes_,


lities)))
    
    # --- ВЫВОД ТОП-5 ПРОФЕССИЙ ---
    if professions_df is not None:
        st.markdown(f"### 💼 Топ-5 профессий в сфере «{best_sphere}»:")
        
        # Фильтруем таблицу: оставляем только выбранную сферу
        sphere_professions = professions_df[professions_df['Сфера'].str.strip() == best_sphere]
        
        if not sphere_professions.empty:
            # Берем первые 5 профессий (если их меньше, возьмет сколько есть)
            top_5 = sphere_professions.head(5)
            
            # Выводим их в виде красивой таблицы
            st.dataframe(
                top_5[['Профессия', 'Зарплата (руб)', 'Рост']], 
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning("В базе пока нет профессий для этой сферы.")
    else:
            st.error("Не удалось загрузить базу профессий (Крис.xlsx). Проверьте, загружен ли файл на GitHub.")
            
    probabilities = probabilities ** 2 




