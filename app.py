# app.py
# Clasificador de Flores con IA (Streamlit + TensorFlow)

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import requests
from io import BytesIO
import matplotlib.pyplot as plt

# =========================
# CONFIGURACIÓN
# =========================

st.set_page_config(page_title="Clasificador de Flores con IA", layout="centered")

CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
IMG_SIZE = (180, 180)  # IMPORTANTE: tamaño con el que fue entrenado el modelo

# =========================
# CARGA DEL MODELO
# =========================

@st.cache_resource
def cargar_modelo():
    try:
        modelo = load_model("flores.keras")
        return modelo
    except Exception as e:
        st.error(f"❌ Error al cargar el modelo: {e}")
        return None

modelo = cargar_modelo()

# =========================
# FUNCIONES
# =========================

def cargar_imagen_archivo(file):
    try:
        return Image.open(file).convert("RGB")
    except:
        st.error("❌ No se pudo leer el archivo.")
        return None

def cargar_imagen_url(url):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    except:
        st.error("❌ URL inválida o no accesible.")
        return None

def preprocesar_imagen(img):
    try:
        img = img.resize(IMG_SIZE)
        img_array = np.array(img) / 255.0  # Normalización
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except:
        st.error("❌ Error al preprocesar la imagen.")
        return None

def predecir(img):
    try:
        img_array = preprocesar_imagen(img)
        if img_array is None:
            return None, None

        preds = modelo.predict(img_array)[0]
        clase_idx = np.argmax(preds)
        return clase_idx, preds
    except Exception as e:
        st.error(f"❌ Error durante la predicción: {e}")
        return None, None

def mostrar_resultados(idx, preds):
    if idx is None:
        return

    clase = CLASS_NAMES[idx]
    prob = preds[idx] * 100

    st.success(f"🌸 Flor detectada: **{clase}**")
    st.info(f"📊 Probabilidad: **{prob:.2f}%**")

    # Gráfico
    fig, ax = plt.subplots()
    ax.bar(CLASS_NAMES, preds * 100)
    ax.set_ylabel("Probabilidad (%)")
    ax.set_title("Comparación entre clases")
    plt.xticks(rotation=45)

    st.pyplot(fig)

# =========================
# INTERFAZ
# =========================

st.title("🌼 Clasificador de Flores con IA")
st.write("Esta aplicación utiliza inteligencia artificial para identificar flores a partir de imágenes.")

st.markdown("---")

opcion = st.radio(
    "Selecciona cómo cargar la imagen:",
    ["Subir archivo", "Ingresar URL", "Usar cámara"]
)

imagen = None

# OPCIÓN 1
if opcion == "Subir archivo":
    archivo = st.file_uploader("Sube una imagen", type=["jpg", "jpeg", "png"])
    if archivo:
        imagen = cargar_imagen_archivo(archivo)

# OPCIÓN 2
elif opcion == "Ingresar URL":
    url = st.text_input("Pega la URL de la imagen")
    if url:
        imagen = cargar_imagen_url(url)

# OPCIÓN 3
elif opcion == "Usar cámara":
    foto = st.camera_input("Toma una foto")
    if foto:
        imagen = cargar_imagen_archivo(foto)

# =========================
# PROCESAMIENTO
# =========================

if imagen is not None:
    st.image(imagen, caption="Imagen cargada", use_column_width=True)

    if modelo:
        with st.spinner("🔍 Analizando imagen..."):
            idx, preds = predecir(imagen)

        mostrar_resultados(idx, preds)
    else:
        st.error("⚠️ No se pudo cargar el modelo.")

# =========================
# FOOTER
# =========================

st.markdown("---")
st.markdown(
    """
    <div style='text-align: center;'>
        <p><strong>Desarrollado por Alfredo Díaz</strong></p>
        <p>UNAB © Derechos Reservados</p>
    </div>
    """,
    unsafe_allow_html=True
)