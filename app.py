
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Configuración de la aplicación
st.set_page_config(
    page_title="AgroCloud AI",
    page_icon="🌱",
    layout="centered"
)

# Título
st.title("🌱 AgroCloud AI")
st.subheader("Sistema inteligente de detección de enfermedades en hojas de tomate")

st.write(
    "Carga una imagen de una hoja de tomate para que "
    "nuestro modelo de inteligencia artificial analice su estado."
)

# Cargar modelo y clases
@st.cache_resource
def cargar_modelo():
    modelo = tf.keras.models.load_model("modelo.keras")

    with open("clases.json", "r", encoding="utf-8") as archivo:
        clases = json.load(archivo)

    return modelo, clases

try:
    model, class_names = cargar_modelo()
    st.success("Modelo de inteligencia artificial cargado correctamente.")

    # Subir imagen
    archivo = st.file_uploader(
        "Selecciona una imagen de una hoja de tomate",
        type=["jpg", "jpeg", "png"]
    )

    if archivo is not None:
        imagen = Image.open(archivo).convert("RGB")

        st.image(
            imagen,
            caption="Imagen seleccionada",
            use_container_width=True
        )

        if st.button("Analizar hoja", type="primary"):
            imagen_procesada = imagen.resize((128, 128))
            imagen_array = np.array(imagen_procesada) / 255.0
            imagen_array = np.expand_dims(imagen_array, axis=0)

            prediccion = model.predict(imagen_array, verbose=0)
            indice = np.argmax(prediccion[0])

            enfermedad = class_names[indice]
            confianza = float(prediccion[0][indice]) * 100

            st.subheader("Resultado del análisis")
            st.write("**Clasificación:**", enfermedad)
            st.metric("Nivel de confianza", f"{confianza:.2f}%")

            if "healthy" in enfermedad.lower():
                st.success("La hoja fue clasificada como saludable.")
            else:
                st.warning(
                    "El modelo detectó una posible enfermedad. "
                    "Se recomienda revisar la planta."
                )

            st.caption(
                "Este resultado es una predicción del modelo y no "
                "sustituye una evaluación agrícola profesional."
            )

except Exception as error:
    st.error(f"No se pudo cargar el modelo: {error}")
