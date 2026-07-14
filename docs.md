# NMRTrans + PFAS Identifier: Estado Actual, Arquitectura y Aporte del Repositorio

---

## 1. Ficha del Proyecto Original (NMRTrans)

| Atributo | Detalle |
|---|---|
| **Creado por** | Liujia Yang*, Zhuo Yang*, Jiaqing Xie*, Yubin Wang*, Ben Gao, Tianfan Fu, Xingjian Wei, Jiaxing Sun, Jiang Wu, Conghui He, Yuqiang Li, Qinying Gu |
| **Repositorio original** | [https://github.com/little1d/NMRTrans](https://github.com/little1d/NMRTrans) |
| **Proposito original** | Elucidacion de estructuras quimicas a partir de espectros experimentales de RMN (13C y 1H) mediante inteligencia artificial |
| **Arquitectura** | Set Transformers (ISAB + PMA) como codificador + T5 como decodificador autoregresivo |
| **Paper** | [arXiv:2602.10158](https://arxiv.org/abs/2602.10158) |
| **Aceptado en** | **KDD 2026 AI4S Track** (conferencia top en mineria de datos) |
| **Checkpoints pre-entrenados** | [Hugging Face Collection](https://huggingface.co/collections/little1d/nmrtrans) |
| **Datasets** | [NMRTrans-Data en Hugging Face](https://huggingface.co/datasets/little1d/NMRTrans-Data) |
| **Licencia** | MIT |

---

## 2. Proposito de Este Documento

Este documento tiene como objetivo documentar el estado actual del repositorio, explicar que hace cada componente, detallar las modificaciones realizadas sobre el codigo original de NMRTrans, y justificar la importancia estrategica de contar con un sistema de elucidacion estructural por IA en lugar de un simple identificador por comparacion de picos contra una base de datos fija.

El repositorio actual contiene **dos sistemas complementarios**:

1. **NMRTrans** (framework de deep learning para elucidacion estructural)
2. **PFAS Identifier** (sistema de identificacion por matching de picos 19F-RMN)

---

## 3. Estructura del Repositorio

```
NMRTrans/
|
|-- .gitignore
|-- .streamlit/
|   |-- config.toml                    # Tema de Streamlit (light, azul)
|-- assets/
|   |-- main.png                       # Diagrama arquitectura NMRTrans
|   |-- swanlab.png                    # Curvas de entrenamiento
|-- configs/
|   |-- config.yaml                    # Config principal (C-NMR + H-NMR + Formula)
|   |-- experiment_c.yaml             # Solo C-NMR
|   |-- experiment_h.yaml             # Solo H-NMR
|   |-- experiment_c_h.yaml           # C-NMR + H-NMR
|   |-- experiment_c_formula.yaml     # C-NMR + Formula
|   |-- experiment_h_formula.yaml     # H-NMR + Formula
|   |-- experiment_c_h_formula.yaml   # C-NMR + H-NMR + Formula
|-- docs.md                            # Este documento
|-- LICENSE                            # Licencia MIT
|-- pfas_db.json                       # Base de datos de 158 PFAS indexados
|-- pfas_identifier/                   # MODULO AGREGADO - Identificador PFAS
|   |-- __init__.py                    # Version 1.0.0
|   |-- app.py                         # CLI (build-db, identify, info)
|   |-- config.py                      # Configuracion (tolerancia, rutas, etc.)
|   |-- dashboard.py                   # Dashboard Streamlit (492 lineas, 4 pestanas)
|   |-- utils.py                       # Formateo de resultados (barras, listas ppm)
|   |-- adapters/
|   |   |-- csv_parser.py              # Parseo de CSVs tabulados 19F-RMN
|   |   |-- euclidean_matcher.py       # Matching de picos por distancia euclidiana
|   |   |-- file_indexer.py            # Indexador de archivos CSV en dataTraining/
|   |   |-- find_peaks_detector.py     # Detector de picos robusto (217 lineas)
|   |   |-- simple_repository.py       # Persistencia JSON de compuestos
|   |-- domain/
|   |   |-- enums.py                   # SourceType, MatchStatus
|   |   |-- models.py                  # Peak, Spectrum, Compound, MatchResult
|   |-- ports/
|   |   |-- peak_detector.py           # Interfaz abstracta para deteccion de picos
|   |   |-- peak_matcher.py           # Interfaz abstracta para matching
|   |   |-- spectra_repository.py     # Interfaz abstracta para persistencia
|   |-- use_cases/
|       |-- build_database.py          # Use case: construir DB desde dataTraining/
|       |-- identify_sample.py         # Use case: identificar muestra contra DB
|-- pyproject.toml                     # Dependencias NMRTrans (torch, rdkit, etc.)
|-- README.md                          # Documentacion oficial NMRTrans
|-- requirements-dash.txt              # Dependencias del dashboard (streamlit, plotly)
|-- src/                               # CODIGO ORIGINAL NMRTrans
|   |-- callbacks.py                   # Callbacks de PyTorch Lightning
|   |-- config.py                      # Sistema de configuracion (YAML + Python)
|   |-- config_local.py.example        # Template de configuracion local
|   |-- data.py                        # Dataset y DataLoader (MergedDataset)
|   |-- features.py                    # Extraccion de features y collation
|   |-- model.py                       # Arquitectura completa (1349 lineas)
|   |-- runtime.py                     # Configuracion del Trainer
|   |-- test.py                        # Evaluacion e inferencia (1305 lineas)
|   |-- tokenizer.py                   # Tokenizador SMILES personalizado
|   |-- train.py                       # Punto de entrada para entrenamiento
|-- tests/
|   |-- test_callbacks.py
|   |-- test_config_loading.py
|   |-- test_eval_config.py
|   |-- test_features.py
|   |-- test_runtime_config.py
|-- uv.lock                            # Lock de dependencias (uv)
|-- vocab.json                         # Vocabulario de tokens SMILES
```

---

## 4. El Identificador PFAS (`pfas_identifier/`) — Sistema Actual

### 4.1 Que hace

El modulo `pfas_identifier/` es un sistema de **identificacion de compuestos PFAS** mediante espectroscopia **19F-RMN**. Funciona comparando los picos de una muestra desconocida contra una base de datos de referencia de 158 compuestos PFAS indexados en `pfas_db.json`.

### 4.2 Arquitectura

Sigue el patron **Arquitectura Hexagonal (Ports & Adapters)**:

```
CLI (app.py) / Dashboard (dashboard.py)
    -> Use Cases (build_database.py, identify_sample.py)
        -> Ports (interfaces abstractas)
            -> Adapters (implementaciones concretas)
                -> Domain (modelos de negocio)
```

### 4.3 Pipeline de identificacion

```
CSV de muestra (ppm, intensidad)
    -> NineteenFNmrCsvParser (parseo)
    -> FindPeaksDetector (deteccion de picos)
        -> Ruido estimado via MAD
        -> Umbral adaptativo
        -> find_peaks de scipy
        -> Clustering de picos cercanos
    -> EuclideanPeakMatcher (matching vs DB)
        -> Por cada compuesto en DB:
            - Matching 1:1 greedy (tolerancia 0.3 ppm)
            - Score = cobertura query (50%) + cobertura ref (30%) + distancia (20%) + integral
    -> Top-N resultados ordenados por score
```

### 4.4 Ejemplo del JSON de referencia (`pfas_db.json`)

```json
{
  "version": "1.0",
  "compound_count": 158,
  "compounds": {
    "perfluorooctanesulfonic_acid": {
      "compound_name": "perfluorooctanesulfonic_acid",
      "category": "Sulfonates",
      "smiles": "C(C(C(C(C(C(C(F)(F)S(=O)(=O)O)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F",
      "source_file": "C:/dataTraining/Sulfonates/perfluorooctanesulfonic_acid.csv",
      "peaks": [
        {"ppm": -81.5, "intensity": 141499.2, "integral": 220.8, "width": 0.0},
        {"ppm": -119.3, "intensity": 87500.5, "integral": 145.2, "width": 0.0},
        {"ppm": -122.3, "intensity": 72300.1, "integral": 118.6, "width": 0.0}
      ]
    }
  }
}
```

### 4.5 Como se comparan los picos (ejemplo paso a paso)

1. Llega una muestra con picos detectados:
   ```
   Muestra: [-81.3 ppm, -119.1 ppm, -122.5 ppm]
   ```

2. Se compara contra PFOS en la DB:
   ```
   DB: [-81.5 ppm, -119.3 ppm, -122.3 ppm]
   ```

3. Matching con tolerancia 0.3 ppm:
   ```
   -81.3 vs -81.5 -> distancia 0.2 ppm -> MATCH (tolerance 0.3)
   -119.1 vs -119.3 -> distancia 0.2 ppm -> MATCH
   -122.5 vs -122.3 -> distancia 0.2 ppm -> MATCH
   ```

4. Resultado: 3/3 picos match, score ~0.95 -> **MATCHED**

### 4.6 Limitacion Fundamental

Este sistema **solo puede identificar compuestos que ya existen en la base de datos**. Si la muestra contiene:

- Un PFAS nuevo no registrado
- Un producto de degradacion
- Un metabolito
- Una mezcla no contemplada
- Un compuesto de una familia sin representacion en la DB

...el sistema devolvera `"No se encontraron coincidencias significativas"` o, peor aun, falsara una coincidencia con el compuesto mas parecido aunque sea quimicamente diferente.

---

## 5. NMRTrans — El Motor de Deep Learning

### 5.1 Que es

NMRTrans es un **framework de deep learning** que resuelve el problema de **elucidacion estructural a partir de espectros NMR** usando una arquitectura **Encoder-Decoder**:

- **Encoder:** Set Transformers con bloques ISAB (Induced Set Attention Blocks) y PMA (Pooling by Multihead Attention)
- **Decoder:** T5 (Text-to-Text Transfer Transformer) generando SMILES de forma autoregresiva
- **Fusion multimodal:** Combina 13C-NMR, 1H-NMR y formula molecular opcional

### 5.2 Arquitectura del Modelo

```
Entrada:
  - Picos 13C-NMR  ──> SetTransformerPeakEncoder ──┐
  - Picos 1H-NMR   ──> SetTransformer1HNMREncoder ─┤
  - Formula (opt)  ──> FormulaEncoder ──────────────┤
                                                    v
                                            FusionLayer
                                                    |
                                                    v
                                            T5 Decoder
                                                    |
                                                    v
                                            SMILES generado
```

### 5.3 Entrenamiento

NMRTrans fue entrenado con:
- **Dataset:** NMRTrans-Data disponible en Hugging Face (`little1d/NMRTrans-Data`), que contiene miles/millones de pares (espectro, SMILES)
- **Backbone:** `t5-small` como inicializacion del decoder
- **Optimizacion:** Adam, learning rate 1e-4, batch size 1024, hasta 10000 epochs
- **Hardware:** 4-8 GPUs con estrategia DDP (Distributed Data Parallel)
- **Monitoreo:** SwanLab para curvas de entrenamiento completas y publicas

### 5.4 Resultados Reportados

| Entrada | Sequence Accuracy | Token Accuracy | Tanimoto Similarity |
|---|---|---|---|
| C-NMR | 4.27% | 38.16% | 0.3296 |
| H-NMR | 19.94% | 56.47% | 0.5516 |
| C-NMR + H-NMR | 36.46% | 68.24% | 0.6997 |
| C-NMR + H-NMR + Formula | **44.47%** | **72.29%** | **0.7569** |

### 5.5 Capacidad Clave: Generalizar a Moleculas Nuevas

A diferencia del identificador por matching, NMRTrans **no busca en una base de datos**. El modelo aprendio la relacion entre patrones espectrales y estructuras quimicas durante el entrenamiento, por lo que puede **generar SMILES de moleculas que jamas ha visto**, siempre que los patrones espectrales tengan similitud con lo aprendido.

---

## 6. Aporte Estrategico de NMRTrans al Proyecto PFAS

### 6.1 Del "Busqueda en Catalogo" a la "Elucidacion por IA"

| Aspecto | PFAS Identifier (actual) | NMRTrans (potencial) |
|---|---|---|
| **Enfoque** | Busqueda por similitud | Generacion de estructura |
| **Dependencia** | Base de datos fija (158 comps) | Modelo entrenado |
| **Compuestos nuevos** | No detectable | Elucidables |
| **Degradacion/productos** | No detectable | Potencialmente detectable |
| **Escalabilidad** | Lineal (mas comp = mas DB) | Constante (mismo modelo) |
| **Metrica** | Score de coincidencia | SMILES completo |

### 6.2 Por que NMRTrans Esta "Preparado"

NMRTrans no es un script sencillo de comparacion de picos. Es un **modelo de IA de nivel publicable en KDD** (top conferencia mundial en ciencia de datos) que:

- Recibio entrenamiento con datasets masivos de espectros reales
- Tiene una arquitectura moderna (Set Transformers) diseñada especificamente para manejar la naturaleza desordenada de los picos NMR
- Cuenta con checkpoints pre-entrenados disponibles publicamente
- Puede ser afinado (fine-tuning) para el dominio especifico de 19F-NMR

### 6.3 Vision a Futuro

Con fine-tuning en datos de 19F-NMR de PFAS, NMRTrans podria:

1. Identificar PFAS conocidos (como el sistema actual)
2. **Elucidar la estructura de PFAS emergentes** no catalogados
3. Detectar productos de degradacion de PFAS en muestras ambientales
4. Caracterizar mezclas complejas donde el matching simple falla

---

## 7. Modificaciones Realizadas Sobre el Repositorio Original

El repositorio original de `little1d/NMRTrans` contiene unicamente el framework de entrenamiento (carpeta `src/`, `configs/`, `pyproject.toml`, `README.md`). Sobre esa base se agregaron los siguientes componentes:

| Archivo / Directorio | Descripcion |
|---|---|
| `pfas_identifier/` | Modulo completo de identificacion PFAS con arquitectura hexagonal |
| `pfas_identifier/app.py` | CLI con 3 comandos: build-db, identify, info |
| `pfas_identifier/dashboard.py` | Dashboard web Streamlit con 4 pestanas (Identificar, Explorar DB, Comparar, Acerca de) |
| `pfas_identifier/config.py` | Configuracion central del identificador |
| `pfas_identifier/utils.py` | Utilidades de formateo (barras de score, listas ppm) |
| `pfas_identifier/adapters/` | Implementaciones concretas: parser CSV, detector de picos, matcher euclidiano, repositorio JSON, indexador de archivos |
| `pfas_identifier/domain/` | Modelos de dominio: Peak, Spectrum, Compound, MatchResult, enumeraciones |
| `pfas_identifier/ports/` | Interfaces abstractas: PeakDetector, PeakMatcher, SpectraRepository, CsvParser |
| `pfas_identifier/use_cases/` | Casos de uso: BuildDatabase, IdentifySample |
| `pfas_db.json` | Base de datos de 158 compuestos PFAS indexados con sus picos 19F-RMN |
| `requirements-dash.txt` | Dependencias minimas para el dashboard (streamlit, plotly, pandas, scipy) |
| `.streamlit/config.toml` | Configuracion de tema de Streamlit |
| `docs.md` | Este documento |
| `tests/` | Pruebas unitarias para componentes seleccionados |

---

## 8. Conclusion

Este repositorio contiene **dos herramientas complementarias** para el analisis de compuestos por RMN:

1. **PFAS Identifier** — operativo hoy, permite identificar 158 PFAS conocidos por matching de picos 19F-RMN. Util, pero limitado a compuestos previamente catalogados.

2. **NMRTrans** — un motor de IA de nivel investigacion que puede **generar estructuras quimicas desde cero** a partir de espectros NMR. Aunque requiere adaptacion para 19F-NMR, representa el unico camino viable para identificar PFAS nuevos, productos de degradacion, o cualquier compuesto no presente en la base de datos.

La verdadera fortaleza de este repositorio es que no solo resuelve el problema inmediato (identificar PFAS conocidos), sino que sienta las bases para la **elucidacion de PFAS desconocidos** mediante tecnicas de deep learning del estado del arte, publicadas en KDD 2026.
