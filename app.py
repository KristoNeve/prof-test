import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Профориентатор", page_icon="🎓")
st.title("🎓 Тест на профориентацию")
st.write("Передвиньте ползунки от 1 до 10, чтобы оценить, насколько вам нравится каждое утверждение.")

@st.cache_resource
def load_model():
    return joblib.load('profik_model.pkl')

model = load_model()

answers = {}
answers['Техника'] = st.slider("Люблю разбираться в технике и механизмах", 1, 10, 5)
answers['Люди'] = st.slider("Мне нравится помогать людям и общаться с ними", 1, 10, 5)
answers['Творчество'] = st.slider("Я люблю рисовать, писать или создавать что-то новое", 1, 10, 5)
answers['Данные'] = st.slider("Мне нравится работать с цифрами, таблицами и аналитикой", 1, 10, 5)
answers['Природа'] = st.slider("Мне интересно изучать животных, растения и экологию", 1, 10, 5)
answers['Спорт'] = st.slider("Я люблю спорт и активный образ жизни", 1, 10, 5)

if st.button("Узнать профессию", type="primary"):
    spheres_order = ['Техника', 'Люди', 'Творчество', 'Данные', 'Природа', 'Спорт']
    features = np.array([[answers[s] / 10.0 for s in spheres_order]])
    
    probabilities = model.predict_proba(features)[0]
    # Делаем проценты более "уверенными" (возводим в квадрат и нормализуем)
    probabilities = probabilities ** 2 
    probabilities = probabilities / probabilities.sum()
    best_class_index = np.argmax(probabilities)
    best_sphere = model.classes_[best_class_index]
    best_prob = probabilities[best_class_index]
    
    st.success(f"### Рекомендуемая сфера: {best_sphere}")
    st.info(f"Уверенность модели: {round(float(best_prob)*100)}%")
    st.bar_chart(dict(zip(model.classes_, probabilities)))



