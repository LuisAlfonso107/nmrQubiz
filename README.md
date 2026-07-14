# PFAS Identifier + NMRTrans

Identificacion de compuestos PFAS por espectroscopia 19F-RMN y framework de elucidacion estructural por IA.

Este repositorio contiene **dos sistemas complementarios**:

| Sistema | Descripcion | Estado |
|---|---|---|
| **PFAS Identifier** | Dashboard y CLI para identificar PFAS conocidos por matching de picos 19F-RMN contra base de datos de 158 compuestos | **Funcional** |
| **NMRTrans** | Framework de deep learning (Set Transformers + T5) para elucidar estructuras quimicas desde espectros NMR. Paper aceptado en KDD 2026 | Requiere GPU y descarga de checkpoints |

---

## Guia Rapida: Arrancar el Dashboard (PFAS Identifier)

### 1. Requisitos

- Python 3.10
- Windows (recomendado) o Linux/Mac

### 2. Crear entorno virtual e instalar dependencias

Abre una terminal en la carpeta del proyecto y ejecuta:

```bash
# Crear entorno virtual
python -m venv .venv

# Activar entorno (Windows)
.venv\Scripts\activate

# Activar entorno (Mac/Linux)
# source .venv/bin/activate

# Instalar dependencias del dashboard
pip install -r requirements-dash.txt
```

### 3. Ejecutar el Dashboard

```bash
streamlit run pfas_identifier/dashboard.py
```

Se abrira automaticamente en el navegador en `http://localhost:8501`.

### 4. Usar el Dashboard

El dashboard tiene 4 pestanas:

- **Identificar**: Sube un archivo CSV de espectro 19F-RMN, ajusta parametros de deteccion y matching, y obtiene los mejores candidatos de la base de datos.
- **Explorar DB**: Navega los 158 compuestos PFAS indexados, busca por nombre o SMILES, visualiza sus espectros de referencia.
- **Comparar**: Compara dos compuestos lado a lado.
- **Acerca de**: Informacion del proyecto y estadisticas de la base de datos.

---

## CLI (Linea de Comandos)

Ademas del dashboard, hay un CLI con 3 comandos:

### Ver informacion de la base de datos

```bash
python -m pfas_identifier.app info
```

### Identificar una muestra desde terminal

```bash
python -m pfas_identifier.app identify "ruta/al/archivo.csv"
```

### Reconstruir la base de datos desde los CSVs originales

```bash
python -m pfas_identifier.app build-db
```

### Opciones adicionales

```bash
python -m pfas_identifier.app identify "muestra.csv" --tolerance 0.5 --top 10
```

---

## Estructura del Proyecto

```
NMRTrans/
|
|-- pfas_identifier/          # MODULO PRINCIPAL - Identificador PFAS
|   |-- app.py                # CLI (build-db, identify, info)
|   |-- dashboard.py          # Dashboard Streamlit (492 lineas, 4 pestanas)
|   |-- config.py             # Configuracion del identificador
|   |-- utils.py              # Utilidades de formateo
|   |-- adapters/             # Implementaciones (parser, detector, matcher, repositorio)
|   |-- domain/               # Modelos de negocio (Peak, Spectrum, Compound)
|   |-- ports/                # Interfaces abstractas
|   |-- use_cases/            # Casos de uso (build-database, identify-sample)
|-- pfas_db.json              # Base de datos de 158 compuestos PFAS indexados
|-- requirements-dash.txt     # Dependencias del dashboard
|-- src/                      # Framework NMRTrans (deep learning)
|   |-- model.py              # Arquitectura Set Transformers + T5 (1349 lineas)
|   |-- train.py              # Entrenamiento
|   |-- test.py               # Evaluacion e inferencia
|   |-- config.py             # Sistema de configuracion
|   |-- data.py               # Dataset y DataLoader
|   |-- features.py           # Extraccion de features
|   |-- tokenizer.py          # Tokenizador SMILES
|   |-- callbacks.py          # Callbacks PyTorch Lightning
|   |-- runtime.py            # Configuracion del Trainer
|-- configs/                  # Configuraciones YAML para entrenamiento
|-- tests/                    # Pruebas unitarias
|-- docs.md                   # Documentacion detallada del proyecto
```

---

## NMRTrans (Deep Learning) — Uso Avanzado

> Nota: Esta parte requiere GPU, descarga de modelos pre-entrenados (~GB) y datasets desde Hugging Face.

### Instalar dependencias completas

```bash
pip install uv
uv pip install -e .
```

### Descargar checkpoint pre-entrenado

```bash
pip install huggingface-hub
mkdir -p checkpoints/pretrained
huggingface-cli download little1d/C-H-Formula nmrtrans-c-h-nmr-formula.ckpt --local-dir checkpoints/pretrained
```

### Ejecutar inferencia

```bash
python src/test.py \
  --config_path configs/config.yaml \
  --ckpt_path checkpoints/pretrained/nmrtrans-c-h-nmr-formula.ckpt \
  --features c_nmr,h_nmr,formula
```

### Resultados reportados (paper KDD 2026)

| Entrada | Sequence Accuracy | Tanimoto Similarity |
|---|---|---|
| C-NMR | 4.27% | 0.3296 |
| H-NMR | 19.94% | 0.5516 |
| C-NMR + H-NMR | 36.46% | 0.6997 |
| C-NMR + H-NMR + Formula | **44.47%** | **0.7569** |

---

## Documentacion Adicional

- **`docs.md`** — Documentacion detallada del estado actual, arquitectura, modificaciones y aporte estrategico.
- **`README.md`** — Este archivo (guia de inicio rapido).

---

## Creditos

**NMRTrans** fue creado por Liujia Yang*, Zhuo Yang*, Jiaqing Xie*, Yubin Wang*, Ben Gao, Tianfan Fu, Xingjian Wei, Jiaxing Sun, Jiang Wu, Conghui He, Yuqiang Li, Qinying Gu.

- Repositorio original: [github.com/little1d/NMRTrans](https://github.com/little1d/NMRTrans)
- Paper: [arXiv:2602.10158](https://arxiv.org/abs/2602.10158) (aceptado en KDD 2026 AI4S Track)
- Checkpoints: [Hugging Face Collection](https://huggingface.co/collections/little1d/nmrtrans)

**PFAS Identifier** fue desarrollado como capa de aplicacion sobre NMRTrans para identificacion de PFAS por 19F-RMN.

## Licencia

MIT License. Ver [LICENSE](LICENSE).
