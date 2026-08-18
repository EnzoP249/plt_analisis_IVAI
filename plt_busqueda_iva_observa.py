# -*- coding: utf-8 -*-
"""
Created on Wed Aug 12 11:44:11 2026

@author: Enzo
"""

###############################################################################
## PROYECTO PARA ANÁLISIS DE DATOS E INFORMACIÓN DEL OBSERVATORIO DE
## SUBVENCIONES DEL PROCIENCIA
###############################################################################

###############################################################################
# El proyecto sigue un enfoque de librerias integradas
###############################################################################

# Se importan las librerias que serán usadas
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import FuncFormatter

###############################################################################
# Se describen los colores que integran la paleta institucional para mis gráficos
###############################################################################

#1. Celeste claro
#HEX: #5FB7C6
#Nombre descriptivo: Celeste muy claro
#Uso: fondos, áreas suaves, mapas base

#2. Verde olivo
#HEX: #A3AD2C
#Nombre descriptivo: Verde olivo institucional
#Uso: color principal de datos (barras, líneas)

#3. Azul petróleo
#HEX: #0B4F6C
#Nombre descriptivo: Azul petróleo
#Uso: énfasis, títulos, bordes

###############################################################################
###############################################################################


# Se carga el archivo xlsx y se convierte en un objeto dataframe
# fecha de corte: 12.08.2026
observa = pd.read_excel("Subvenciones_20260812_1145.xlsx", sheet_name="Resultados", header=0)

# Se analiza la estructura del dataframe observa
observa.shape
observa.columns
observa.info()
observa.dtypes
observa.head(10)

# Se renombran variables del dataframe observa
observa.rename(columns=({"N° CONTRATO":"ID_CONTRATO",
                         "LÍDER DEL PROYECTO":"LIDER_PROYECTO",
                         "MONTO (S/)":"MONTO",
                         "PUB.":"PUB",
                         "PAT.":"PAT"}), inplace=True)



# Se reformulan los tipos de datos de las columnas que integran el dataframe observa
schema = {"ID_CONTRATO":"string",
          "TÍTULO":"string",
          "LIDER_PROYECTO":"string",
          "ORGANIZACIÓN":"string",
          "AÑO":"Int64",
          "INTERVENCIÓN":"string",
          "CONVENIO":"string",
          "MONTO":"int64",
          "ESTADO":"string",
          "PUB":"int64",
          "TESIS":"int64",
          "PAT":"int64"}


observa = observa.astype(schema)

# Se identifica la presencia de duplicados en el dataframe observa
duplicado = observa.duplicated(subset=["ID_CONTRATO"])
print("¿Existe la presencia de duplicados?:", duplicado.any())


# Se identifica la presencia de nulos en el dataframe observa
nulo = observa["ID_CONTRATO"].isna().sum()
print(f"la columna ID_CONTRATO contiene {nulo} valores nulos")

# se realiza una distribución de cantidad de subvenciones por año
observa_año = observa.groupby("AÑO")["ID_CONTRATO"].count()
observa_año = observa_año.to_frame()
observa_año.reset_index(inplace=True)

# Se analiza los tipos de datos de las columnas que conforman el dataframe observa_año
observa_año.info()

# Se cambian los atributos a tipo númerico
observa_año["AÑO"] = pd.to_numeric(observa_año["AÑO"], errors="coerce")
observa_año["ID_CONTRATO"] = pd.to_numeric(observa_año["ID_CONTRATO"], errors="coerce")

# Se calcula la cantidad de subvenciones durante el periodo de análisis
observa["ID_CONTRATO"].count()

# Se calcula la suma del total de subvenciones durante el periodo de análisis
observa["MONTO"].sum()

# Se considera un listado compuesto por las tecnologías IVAI
listado_ivai = pd.read_excel("listado_tecnologias_ivai.xlsx", sheet_name="IVAI", header=0)


# ============================================================
# MATCHING IVAI - OBSERVA
# Tecnologías/prototipos vs. nombres de proyectos
#
# Dimensiones:
#   1. Proximidad temática
#   2. Aproximación tecnológica
#
# Resultado:
#   SCORE_MATCH = combinación de ambas dimensiones
# ============================================================


# ============================================================
# 1. LIBRERÍAS
# ============================================================

import pandas as pd
import numpy as np
import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rapidfuzz import process, fuzz


# ============================================================
# 2. PARÁMETROS
# ============================================================

TOP_N = 15

# Peso final de las dos grandes dimensiones
PESO_TEMATICO = 0.45
PESO_TECNOLOGICO = 0.55


# ============================================================
# 3. LIMPIEZA DE TEXTO
# ============================================================

def limpiar_texto(texto):

    if pd.isna(texto):
        return ""

    texto = str(texto).lower()

    # Quitar tildes
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(
        c for c in texto
        if unicodedata.category(c) != "Mn"
    )

    # Mantener letras, números y espacios
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)

    # Espacios múltiples
    texto = re.sub(r"\s+", " ", texto).strip()

    return texto


# ============================================================
# 4. STOPWORDS
# ============================================================

stopwords = [
    "de", "del", "la", "las", "el", "los",
    "un", "una", "unos", "unas",
    "y", "o", "en", "para", "por", "con",
    "sin", "sobre", "mediante", "al", "a",
    "como", "que",

    # Muy frecuentes en títulos de proyectos
    "desarrollo",
    "desarrollar",
    "tecnologia",
    "tecnologico",
    "tecnologica",
    "proyecto",
    "implementacion",
    "implementado",
    "aplicacion",
    "aplicado",
    "sistema",
    "sistemas",
    "plataforma"
]


# ============================================================
# 5. PREPARAR DATAFRAMES
# ============================================================

listado_ivai = listado_ivai.copy()
observa = observa.copy()

# Reiniciar índices para trabajar con matrices
listado_ivai = listado_ivai.reset_index(
    drop=False
).rename(
    columns={"index": "INDICE_IVAI_ORIGINAL"}
)

observa = observa.reset_index(
    drop=False
).rename(
    columns={"index": "INDICE_OBSERVA_ORIGINAL"}
)


# ============================================================
# 6. LIMPIAR TEXTOS
# ============================================================

listado_ivai["IVAI_LIMPIO"] = (
    listado_ivai["IVAI"]
    .fillna("")
    .apply(limpiar_texto)
)

observa["TITULO_LIMPIO"] = (
    observa["TÍTULO"]
    .fillna("")
    .apply(limpiar_texto)
)


textos_ivai = listado_ivai["IVAI_LIMPIO"].tolist()
textos_observa = observa["TITULO_LIMPIO"].tolist()


# ============================================================
# 7. CORPUS CONJUNTO
# ============================================================

corpus = textos_ivai + textos_observa

n_ivai = len(textos_ivai)


# ============================================================
# 8. PROXIMIDAD TEMÁTICA
# ============================================================
#
# TF-IDF de palabras + bigramas
#
# Busca coincidencias conceptuales generales:
#
# "cultivo de langostino"
# "calidad del agua"
# "biorremediacion"
# "acuicultura"
#
# ============================================================

tfidf_palabras = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words=stopwords,
    sublinear_tf=True,
    min_df=1
)

X_palabras = tfidf_palabras.fit_transform(corpus)

X_ivai_palabras = X_palabras[:n_ivai]
X_obs_palabras = X_palabras[n_ivai:]


SIM_TEMATICA = cosine_similarity(
    X_ivai_palabras,
    X_obs_palabras
)


# ============================================================
# 9. APROXIMACIÓN TECNOLÓGICA I:
#    TF-IDF DE CARACTERES
# ============================================================
#
# Los n-gramas de caracteres permiten detectar:
#
# bacterias / bacteria
# biorremediador / biorremediadoras
# langostino / langostinos
#
# También toleran pequeñas diferencias de escritura.
#
# ============================================================

tfidf_caracteres = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    sublinear_tf=True,
    min_df=1
)

X_caracteres = tfidf_caracteres.fit_transform(corpus)

X_ivai_char = X_caracteres[:n_ivai]
X_obs_char = X_caracteres[n_ivai:]


SIM_CARACTERES = cosine_similarity(
    X_ivai_char,
    X_obs_char
)


# ============================================================
# 10. APROXIMACIÓN TECNOLÓGICA II:
#     FUZZY MATCHING
# ============================================================
#
# RapidFuzz compara las 18 tecnologías contra todos los
# proyectos de forma matricial.
#
# WRatio es útil cuando un proyecto contiene solamente
# una parte del nombre de una tecnología.
#
# ============================================================

SIM_FUZZY = process.cdist(
    textos_ivai,
    textos_observa,
    scorer=fuzz.WRatio,
    dtype=np.float32
) / 100


# ============================================================
# 11. COBERTURA DE TÉRMINOS DISTINTIVOS
# ============================================================
#
# Queremos saber qué proporción del vocabulario informativo
# de cada tecnología aparece en el título del proyecto.
#
# No todas las palabras pesan igual:
# una palabra rara/específica recibe mayor importancia.
#
# ============================================================

vocabulario = tfidf_palabras.vocabulary_
idf_values = tfidf_palabras.idf_

idf_dict = {
    termino: idf_values[indice]
    for termino, indice in vocabulario.items()
}


def terminos_tecnologicos(texto):

    palabras = [
        p for p in texto.split()
        if (
            p not in stopwords
            and len(p) >= 4
        )
    ]

    return list(dict.fromkeys(palabras))


def cobertura_ponderada(texto_ivai, texto_proyecto):

    terminos = terminos_tecnologicos(texto_ivai)

    if not terminos:
        return 0.0

    palabras_proyecto = set(
        texto_proyecto.split()
    )

    pesos = np.array(
        [
            idf_dict.get(t, 1.0)
            for t in terminos
        ]
    )

    presentes = np.array(
        [
            t in palabras_proyecto
            for t in terminos
        ],
        dtype=float
    )

    return (
        np.sum(pesos * presentes)
        /
        np.sum(pesos)
    )


# Matriz de cobertura
COBERTURA = np.zeros(
    (
        len(textos_ivai),
        len(textos_observa)
    ),
    dtype=np.float32
)


for i, tecnologia in enumerate(textos_ivai):

    for j, proyecto in enumerate(textos_observa):

        COBERTURA[i, j] = cobertura_ponderada(
            tecnologia,
            proyecto
        )


# ============================================================
# 12. SCORE TECNOLÓGICO
# ============================================================
#
# Tres señales:
#
# 40% similitud de caracteres
# 35% fuzzy matching
# 25% cobertura de vocabulario tecnológico
#
# ============================================================

SCORE_TECNOLOGICO = (
    0.40 * SIM_CARACTERES
    +
    0.35 * SIM_FUZZY
    +
    0.25 * COBERTURA
)


# ============================================================
# 13. SCORE FINAL
# ============================================================
#
# 45% proximidad temática
# 55% aproximación tecnológica
#
# ============================================================

SCORE_FINAL = (
    PESO_TEMATICO * SIM_TEMATICA
    +
    PESO_TECNOLOGICO * SCORE_TECNOLOGICO
)


# ============================================================
# 14. EXTRAER LOS TOP N CANDIDATOS
# ============================================================

resultados = []


for i in range(len(listado_ivai)):

    # Índices de los mejores candidatos
    indices_top = np.argsort(
        SCORE_FINAL[i]
    )[::-1][:TOP_N]

    for ranking, j in enumerate(
        indices_top,
        start=1
    ):

        resultados.append({

            "INDICE_IVAI":
                listado_ivai.loc[
                    i,
                    "INDICE_IVAI_ORIGINAL"
                ],

            "IVAI":
                listado_ivai.loc[
                    i,
                    "IVAI"
                ],

            "RANKING":
                ranking,

            "SCORE_MATCH":
                round(
                    SCORE_FINAL[i, j] * 100,
                    2
                ),

            "SCORE_TEMATICO":
                round(
                    SIM_TEMATICA[i, j] * 100,
                    2
                ),

            "SCORE_TECNOLOGICO":
                round(
                    SCORE_TECNOLOGICO[i, j] * 100,
                    2
                ),

            "SIM_CARACTERES":
                round(
                    SIM_CARACTERES[i, j] * 100,
                    2
                ),

            "FUZZY":
                round(
                    SIM_FUZZY[i, j] * 100,
                    2
                ),

            "COBERTURA_TECNOLOGICA":
                round(
                    COBERTURA[i, j] * 100,
                    2
                ),

            "INDICE_OBSERVA":
                observa.loc[
                    j,
                    "INDICE_OBSERVA_ORIGINAL"
                ],

            "ID_CONTRATO":
                observa.loc[
                    j,
                    "ID_CONTRATO"
                ],

            "TÍTULO":
                observa.loc[
                    j,
                    "TÍTULO"
                ]
        })


# ============================================================
# 15. DATAFRAME FINAL
# ============================================================

candidatos_ivai = pd.DataFrame(
    resultados
)


# ============================================================
# 16. ORDENAR
# ============================================================

candidatos_ivai = candidatos_ivai.sort_values(
    [
        "INDICE_IVAI",
        "RANKING"
    ]
).reset_index(drop=True)




# ============================================================
# 18. EXPORTAR
# ============================================================

candidatos_ivai.to_excel(
    "matching_ivai_proyectos.xlsx",
    index=False
)









