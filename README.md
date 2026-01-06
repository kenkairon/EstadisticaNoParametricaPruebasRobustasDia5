# Análisis Robusto de Segmentación de Clientes con Técnicas No Paramétricas

| Autor            | Fecha        | Día |
|------------------|--------------|----------|
| **Carlos Vásquez** |06 Enero 2026 | 5| 

## 📋 Descripción

Este ejercicio implementa un análisis estadístico completo de segmentación de clientes utilizando **técnicas no paramétricas**, apropiadas para datos que no siguen distribuciones normales. El análisis compara tres segmentos de clientes (Bronce, Plata, Oro) utilizando pruebas robustas como Kruskal-Wallis y Mann-Whitney U.

## 🎯 Objetivos

- Generar un dataset con distribuciones no normales (exponencial, Poisson, Beta)
- Verificar la no normalidad de los datos mediante test de Shapiro-Wilk
- Comparar segmentos de clientes usando estadísticas robustas (mediana, IQR)
- Aplicar prueba Kruskal-Wallis para detectar diferencias globales
- Realizar comparaciones pareadas con Mann-Whitney U y corrección de Bonferroni

## 🛠️ Requisitos

### Librerías Python

```bash
pip install pandas numpy scipy matplotlib
```

### Dependencias específicas

- **Python**: 3.7+
- **Pandas**: Manipulación de datos
- **NumPy**: Operaciones numéricas
- **SciPy**: Pruebas estadísticas
- **Matplotlib**: Visualizaciones (opcional)
- **Jupyter**: Para análisis iterativo (recomendado)

## 📁 Estructura del Proyecto

```
proyecto/
│
├── README.md                          # Este archivo
├── analisis_segmentacion.py           # Script principal
├── requirements.txt                   # Dependencias
│
└── segmentacion.ipynb


```

## 🚀 Uso Rápido

### Opción 1: Ejecutar Script Completo

```bash
python analisis_segmentacion.py
```

### Opción 2: Jupyter Notebook

```bash
jupyter notebook
# Luego copia el código en celdas separadas
```

## 📝 Código Completo

```python
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from itertools import combinations

# ==========================================
# 1. GENERACIÓN DE DATOS (NO NORMALES)
# ==========================================
np.random.seed(42)
n_clientes = 300

# Definimos segmentos primero
segmentos_lista = np.random.choice(['Bronce', 'Plata', 'Oro'], n_clientes, p=[0.5, 0.3, 0.2])

# Generamos gasto dependiente del segmento para asegurar diferencias
# Usamos distribución exponencial (no normal) con diferentes escalas (medias)
gasto_data = []
for seg in segmentos_lista:
    if seg == 'Oro':
        val = np.random.exponential(scale=450) # Media 450
    elif seg == 'Plata':
        val = np.random.exponential(scale=250) # Media 250
    else: # Bronce
        val = np.random.exponential(scale=150) # Media 150
    gasto_data.append(val)

df = pd.DataFrame({
    'cliente_id': range(1, n_clientes + 1),
    'segmento': segmentos_lista,
    'gasto_total': gasto_data, 
    'frecuencia_visitas': np.random.poisson(3, n_clientes),  # Conteos (Poisson)
    'satisfaccion': np.random.beta(5, 2, n_clientes) * 10,   # Beta (asimetría negativa, alta satisfacción)
    'antiguedad_dias': np.random.exponential(365, n_clientes).astype(int)
})

print("DATASET PARA ANÁLISIS NO PARAMÉTRICO")
print("=" * 40)
print(f"Clientes analizados: {len(df)}")
print("Distribuciones generadas:")
print("- Gasto total: Exponencial (Distinta media por grupo)")
print("- Frecuencia visitas: Poisson (discreta)")
print("- Satisfacción: Beta (acotada 0-10)")

# Verificar no normalidad (Shapiro-Wilk)
print("\nTEST DE NORMALIDAD (Shapiro-Wilk):")
print("-" * 40)
# Solo probamos gasto y satisfacción para no saturar la salida
for col in ['gasto_total', 'satisfaccion']:
    stat, p = stats.shapiro(df[col])
    normal = "SÍ" if p > 0.05 else "NO"
    print(f"{col:20} | Normal: {normal} (p={p:.4e})")

# ==========================================
# 2. COMPARACIONES NO PARAMÉTRICAS
# ==========================================

# Preparar datos por segmento
segmentos_dict = {}
orden_segmentos = ['Bronce', 'Plata', 'Oro']
for seg in orden_segmentos:
    segmentos_dict[seg] = df[df['segmento'] == seg]['gasto_total'].values

print("\nCOMPARACIÓN DE GASTO TOTAL ENTRE SEGMENTOS")
print("=" * 50)

# Estadísticas descriptivas robustas (Mediana y Rango Intercuartil)
print(f"{'Segmento':10} | {'Mediana':>10} | {'IQR':>10} | {'n':>5}")
print("-" * 45)
for seg in orden_segmentos:
    datos = segmentos_dict[seg]
    mediana = np.median(datos)
    q25, q75 = np.percentile(datos, [25, 75])
    iqr = q75 - q25
    print(f"{seg:10} | ${mediana:9.0f} | ${iqr:9.0f} | {len(datos):5}")

# Prueba Kruskal-Wallis (ANOVA no paramétrico)
# H0: Las medianas de todos los grupos son iguales
# Desempaquetamos los valores del diccionario en orden
h_stat, p_kw = stats.kruskal(*segmentos_dict.values())

print("\nPRUEBA KRUSKAL-WALLIS (Global):")
print("-" * 30)
print(f"Estadístico H: {h_stat:.3f}")
print(f"Valor p: {p_kw:.4e}") # Notación científica para p muy pequeños
print(f"¿Existen diferencias significativas?: {'SÍ' if p_kw < 0.05 else 'NO'}")

# Comparaciones pareadas con Mann-Whitney U (Post-hoc)
if p_kw < 0.05:
    print("\nCOMPARACIONES PAREADAS (Mann-Whitney U):")
    print("Nota: Se aplica corrección de Bonferroni (alpha = 0.05 / 3 = 0.0167)")
    print("-" * 75)
    
    alpha_corregido = 0.05 / 3  # Corrección para 3 comparaciones
    
    # Generamos pares
    pares = list(combinations(orden_segmentos, 2))
    
    print(f"{'Comparación':<20} | {'U Stat':<10} | {'p-value':<10} | {'Sig? (Bonferroni)'}")
    print("-" * 75)
    
    for seg1, seg2 in pares:
        # alternative='two-sided' es el estándar
        u_stat, p_mw = stats.mannwhitneyu(segmentos_dict[seg1], segmentos_dict[seg2], alternative='two-sided')
        
        significativo = "SÍ" if p_mw < alpha_corregido else "NO"
        print(f"{seg1} vs {seg2:<9} | {u_stat:<10.1f} | {p_mw:.4e}   | {significativo}")
else:
    print("\nNo se realizan pruebas post-hoc porque Kruskal-Wallis no fue significativo.")
```

## 📊 Paso a Paso del Análisis

### Paso 1: Generación de Datos (Líneas 1-35)

**¿Qué hace?**
- Crea 300 clientes distribuidos en 3 segmentos (50% Bronce, 30% Plata, 20% Oro)
- Genera variables con distribuciones **no normales**:
  - **Gasto total**: Exponencial con medias diferentes por segmento (150, 250, 450)
  - **Frecuencia visitas**: Poisson (datos de conteo)
  - **Satisfacción**: Beta (datos acotados entre 0-10)
  - **Antigüedad**: Exponencial

**¿Por qué estas distribuciones?**
- Son más realistas que la normal en contextos de negocio
- Gasto típicamente tiene cola derecha (pocos clientes gastan mucho)
- Visitas son datos de conteo discreto
- Satisfacción está acotada en escalas

### Paso 2: Verificación de No Normalidad (Líneas 37-44)

**Test de Shapiro-Wilk**
- H₀: Los datos provienen de una distribución normal
- Si p < 0.05 → Rechazamos H₀ → Datos NO normales
- **Consecuencia**: No podemos usar ANOVA/t-test, necesitamos pruebas no paramétricas

### Paso 3: Estadísticas Descriptivas Robustas (Líneas 46-59)

**¿Por qué Mediana e IQR?**
- La **mediana** es robusta ante valores extremos (outliers)
- El **IQR** (Rango Intercuartil = Q3 - Q1) mide dispersión sin ser afectado por extremos
- Contrasta con media y desviación estándar que son sensibles a outliers

### Paso 4: Prueba Kruskal-Wallis (Líneas 61-68)

**¿Qué evalúa?**
- Equivalente no paramétrico del ANOVA
- H₀: Las medianas de todos los grupos son iguales
- Prueba global: detecta si **al menos un grupo** es diferente

**Interpretación**:
- p < 0.05 → Existen diferencias significativas → Continuar con post-hoc
- p ≥ 0.05 → No hay diferencias → Detener análisis

### Paso 5: Comparaciones Pareadas Post-Hoc (Líneas 70-90)

**Mann-Whitney U con Corrección de Bonferroni**

**¿Qué hace?**
- Compara cada par de segmentos (Bronce vs Plata, Bronce vs Oro, Plata vs Oro)
- Aplica corrección de Bonferroni para controlar error tipo I:
  - α corregido = 0.05 / 3 = 0.0167
  - Reduce el riesgo de falsos positivos al hacer múltiples pruebas

**Interpretación**:
- p < 0.0167 → Diferencia significativa entre ese par específico
- p ≥ 0.0167 → No hay diferencia significativa

## 🔍 Conceptos Clave

### ¿Por qué Pruebas No Paramétricas?

| **Aspecto** | **Paramétricas (ANOVA/t-test)** | **No Paramétricas (Kruskal-Wallis/Mann-Whitney)** |
|-------------|----------------------------------|---------------------------------------------------|
| **Requisito** | Datos normales | Sin requisito de normalidad |
| **Sensibilidad** | Afectadas por outliers | Robustas ante outliers |
| **Trabajan con** | Medias | Medianas y rangos |
| **Poder estadístico** | Mayor (si se cumple normalidad) | Menor, pero más general |

### Corrección de Bonferroni

Cuando hacemos **múltiples comparaciones**, aumenta la probabilidad de encontrar diferencias por azar (error tipo I). La corrección ajusta el nivel de significancia:

```
α_nuevo = α_original / número_de_comparaciones
α_nuevo = 0.05 / 3 = 0.0167
```

### Intervalos de Confianza Bootstrap

Aunque no están implementados en este código base, los intervalos bootstrap:
- Estiman la variabilidad de estadísticos mediante remuestreo
- No asumen distribución específica
- Complementan las pruebas de hipótesis dando rangos de valores plausibles

## 📈 Ejemplo de Output Esperado

```
DATASET PARA ANÁLISIS NO PARAMÉTRICO
========================================
Clientes analizados: 300
Distribuciones generadas:
- Gasto total: Exponencial (Distinta media por grupo)
- Frecuencia visitas: Poisson (discreta)
- Satisfacción: Beta (acotada 0-10)

TEST DE NORMALIDAD (Shapiro-Wilk):
----------------------------------------
gasto_total          | Normal: NO (p=1.2345e-15)
satisfaccion         | Normal: NO (p=3.4567e-08)

COMPARACIÓN DE GASTO TOTAL ENTRE SEGMENTOS
==================================================
Segmento   |    Mediana |        IQR |     n
---------------------------------------------
Bronce     |      $103  |      $143  |   150
Plata      |      $173  |      $225  |    90
Oro        |      $311  |      $417  |    60

PRUEBA KRUSKAL-WALLIS (Global):
------------------------------
Estadístico H: 89.456
Valor p: 1.2345e-19
¿Existen diferencias significativas?: SÍ

COMPARACIONES PAREADAS (Mann-Whitney U):
Nota: Se aplica corrección de Bonferroni (alpha = 0.05 / 3 = 0.0167)
---------------------------------------------------------------------------
Comparación          | U Stat     | p-value    | Sig? (Bonferroni)
---------------------------------------------------------------------------
Bronce vs Plata      | 3825.0     | 1.2345e-08 | SÍ
Bronce vs Oro        | 1234.0     | 3.4567e-15 | SÍ
Plata vs Oro         | 1567.0     | 2.3456e-06 | SÍ
```

## ✅ Checklist de Verificación

Antes de interpretar resultados, verifica:

- [ ] Los datos efectivamente **no son normales** (p < 0.05 en Shapiro-Wilk)
- [ ] El test Kruskal-Wallis es **significativo** (p < 0.05)
- [ ] Las comparaciones post-hoc usan el **α corregido** (0.0167)
- [ ] Los tamaños de muestra por grupo son **razonables** (n > 20)
- [ ] Las diferencias tienen **sentido práctico**, no solo estadístico

## 🎓 Preguntas de Verificación

### 1. ¿Por qué son más apropiadas las pruebas no paramétricas?

**Respuesta**:
- Los datos tienen distribuciones exponencial, Poisson y Beta (**no normales**)
- El test de Shapiro-Wilk confirma la no normalidad (p < 0.05)
- Las pruebas paramétricas (ANOVA) **asumen normalidad** y darían resultados incorrectos
- Las no paramétricas trabajan con **rangos** y son **robustas** ante cualquier distribución

### 2. ¿Cómo afectan los intervalos de confianza bootstrap la interpretación?

**Respuesta**:
- Los intervalos bootstrap **complementan** las pruebas de hipótesis
- Mientras las pruebas dicen "¿hay diferencia?" (sí/no), los intervalos dicen "¿cuánta diferencia?" (magnitud)
- Permiten **cuantificar incertidumbre** sin asumir normalidad
- Son especialmente útiles para estadísticos complejos (medianas, ratios, percentiles)

## 🔧 Extensiones Posibles

### Agregar Visualizaciones

```python
# Boxplots por segmento
plt.figure(figsize=(10, 6))
df.boxplot(column='gasto_total', by='segmento', grid=False)
plt.title('Distribución de Gasto por Segmento')
plt.suptitle('')
plt.xlabel('Segmento')
plt.ylabel('Gasto Total ($)')
plt.show()
```
### Visualización 
![imagen](Figure_2.png)
### Implementar Bootstrap

```python
from scipy.stats import bootstrap

def mediana(data):
    return np.median(data)

# Bootstrap para mediana de Oro
rng = np.random.default_rng(42)
datos_oro = (segmentos_dict['Oro'],)
res_bootstrap = bootstrap(datos_oro, mediana, n_resamples=10000, 
                         confidence_level=0.95, random_state=rng)
print(f"IC 95% para mediana Oro: [{res_bootstrap.confidence_interval.low:.2f}, "
      f"{res_bootstrap.confidence_interval.high:.2f}]")
```

### Análisis Multivariado

```python
# Kruskal-Wallis para todas las variables
variables = ['gasto_total', 'frecuencia_visitas', 'satisfaccion', 'antiguedad_dias']

for var in variables:
    grupos = [df[df['segmento'] == seg][var].values for seg in orden_segmentos]
    h, p = stats.kruskal(*grupos)
    print(f"{var:20} | H={h:.3f} | p={p:.4e}")
```

## 📚 Referencias

- **Scipy Stats**: https://docs.scipy.org/doc/scipy/reference/stats.html
- **Kruskal-Wallis**: Non-parametric alternative to one-way ANOVA
- **Mann-Whitney U**: Non-parametric alternative to independent t-test
- **Bonferroni Correction**: Multiple comparisons adjustment

## Test Final de Ejercicio
![quiz](noParametricas.png)

**Autor**: Ejercicio de Análisis Estadístico  
**Fecha**: Enero 2026  
**Versión**: 1.0