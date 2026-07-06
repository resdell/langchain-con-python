# RAG AI Assistant con LangChain + Python

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?logo=langchain&logoColor=white)](https://python.langchain.com/)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-FF7C00?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![LM Studio](https://img.shields.io/badge/LM%20Studio-local-4A00E0)](https://lmstudio.ai/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

Repositorio **de ejemplo** que muestra cómo construir un asistente conversacional con **RAG (Retrieval-Augmented Generation)** usando **LangChain**, **LM Studio** (100% local) tanto para el LLM de chat como para los *embeddings*, y una interfaz web en **Gradio**. Sin claves ni créditos de la nube.

La idea es didáctica: ver de principio a fin cómo se ingieren documentos, se convierten en *embeddings*, se almacenan en un *vector store* y se recuperan para dar contexto a un LLM que responde a las preguntas del usuario.

---

## Índice

1. [¿Qué hace?](#1-qué-hace)
2. [Arquitectura](#2-arquitectura)
3. [Flujo RAG (cómo funciona por dentro)](#3-flujo-rag-cómo-funciona-por-dentro)
4. [Estructura del proyecto](#4-estructura-del-proyecto)
5. [Requisitos previos](#5-requisitos-previos)
6. [Puesta en marcha (paso a paso)](#6-puesta-en-marcha-paso-a-paso)
7. [Uso de la interfaz](#7-uso-de-la-interfaz)
8. [Configuración](#8-configuración)
9. [Despliegue](#9-despliegue)
10. [Piezas clave del código](#10-piezas-clave-del-código)
11. [Notas y limitaciones](#11-notas-y-limitaciones)
12. [Stack tecnológico](#12-stack-tecnológico)
13. [Licencia](#13-licencia)

---

## 1. ¿Qué hace?

- 📄 **Ingesta de documentos** (PDF) y de **texto libre** que pegues en la interfaz.
- ✂️ **Troceado (chunking)** de los documentos en fragmentos manejables.
- 🧠 **Vectorización** de los fragmentos con un modelo de *embeddings* servido por **LM Studio** (API local compatible con OpenAI) y almacenamiento en memoria.
- 🔎 **Recuperación semántica**: ante una pregunta, busca los fragmentos más relevantes.
- 💬 **Chat** con un **modelo local servido por LM Studio** que usa esos fragmentos como contexto, manteniendo memoria de la conversación.
- 🖥️ **Interfaz web** con pestañas de *Chat* y *Gestión de documentos* (Gradio).

---

## 2. Arquitectura

```mermaid
flowchart TD
    APP["app.py — entry point<br/>carga .env · argumentos CLI · crea agente e interfaz"]
    UI["ChatInterface (src/interface)<br/>Gradio Blocks: Tab Chat · Tab Documentos"]
    AGENT["RAGAgent (src/agent)<br/>LLM + memoria de chat"]
    DP["DocumentProcessor (src/rag)<br/>PyPDFLoader · RecursiveCharacterTextSplitter"]
    VS["InMemoryVectorStore + RAGRetriever (src/rag)<br/>similarity_search · filtrado por score"]
    LMS[["LM Studio — local, compatible con OpenAI<br/>sirve chat + embeddings"]]

    APP --> UI
    APP --> AGENT
    UI -->|usa| AGENT
    AGENT -->|procesa documentos| DP
    AGENT -->|recupera contexto| VS
    AGENT -->|genera respuesta| LMS
    VS -->|pide embeddings| LMS
```

**Componentes:**

| Componente | Archivo | Responsabilidad |
|---|---|---|
| Entry point | [app.py](app.py) | Arranque, CLI, carga de entorno, orquestación |
| Agente RAG | [src/agent/rag_agent.py](src/agent/rag_agent.py) | LLM, prompt, memoria, orquesta recuperación |
| Procesador de documentos | [src/rag/document_processor.py](src/rag/document_processor.py) | Carga PDF/texto y trocea en *chunks* |
| Vector store + retriever | [src/rag/vector_store.py](src/rag/vector_store.py) | Embeddings, búsqueda por similitud, filtrado |
| Interfaz | [src/interface/gradio_chat.py](src/interface/gradio_chat.py) | UI web con Gradio |

---

## 3. Flujo RAG (cómo funciona por dentro)

### Flujo A — Ingesta de documentos

```mermaid
flowchart TD
    U["Usuario sube PDF / pega texto"]
    U --> DP["DocumentProcessor.load_document()"]
    DP --> PL["PyPDFLoader.load()<br/>carga las páginas del PDF"]
    PL --> SP["RecursiveCharacterTextSplitter<br/>trocea: chunk_size=1000 · overlap=200"]
    SP --> ADD["RAGAgent.add_documents_from_processor()"]
    ADD --> VS["InMemoryVectorStore.add_documents()"]
    VS --> EMB[["LM Studio genera los embeddings<br/>y los guarda en memoria"]]
```

### Flujo B — Pregunta y respuesta (chat)

```mermaid
flowchart TD
    Q["Usuario escribe una pregunta"] --> CHAT["RAGAgent.chat(message)"]
    CHAT --> CTX["1 · _get_relevant_context(query)<br/>RAGRetriever.retrieve() → similarity_search_with_score()<br/>filtra por min_score y recorta a max_tokens"]
    CTX --> SYS["2 · construye el system prompt<br/>inyecta el contexto recuperado + la hora actual"]
    SYS --> HIST["3 · recupera el historial<br/>(memoria, ventana deslizante)"]
    HIST --> INV["4 · chain = prompt #124; llm → invoke()<br/>LM Studio genera la respuesta con el contexto"]
    INV --> MEM["5 · guarda pregunta + respuesta en la memoria"]
    MEM --> OUT["Respuesta mostrada en la interfaz de chat"]
```

> **Idea clave del RAG:** el LLM no "sabe" tus documentos de fábrica. En cada pregunta se recuperan los fragmentos más parecidos semánticamente y se **inyectan en el prompt** como contexto, de modo que la respuesta se apoya en tu base de conocimiento.

---

## 4. Estructura del proyecto

```
LangChain con python/
├── app.py                       # Punto de entrada de la aplicación
├── requirements.txt             # Dependencias Python
├── .env.example                 # Plantilla de variables de entorno
├── Dockerfile                   # Imagen para contenedor
├── .dockerignore
├── docs/                        # Carpeta para tus PDFs (contenido ignorado por git)
└── src/
    ├── agent/
    │   └── rag_agent.py         # RAGAgent: LLM + memoria + orquestación RAG
    ├── rag/
    │   ├── document_processor.py# Carga y troceado de documentos
    │   └── vector_store.py      # Vector store en memoria + retriever
    └── interface/
        └── gradio_chat.py       # Interfaz web con Gradio
```

---

## 5. Requisitos previos

- **Python 3.10+** (el Dockerfile usa 3.11).
- **[LM Studio](https://lmstudio.ai/)** instalado, con **DOS modelos cargados** a la vez y el **servidor local activado** (pestaña *Developer* → *Start Server*, por defecto en `http://localhost:1234`):
  - Un **modelo de chat** (instruct/coder), p. ej. `qwen3-coder-30b-a3b-instruct-mlx`.
  - Un **modelo de *embeddings***, p. ej. `text-embedding-nomic-embed-text-v1.5`.
- `pip` y opcionalmente Docker si vas a desplegar en contenedor.

> ✅ **LM Studio puede hostear varios modelos simultáneamente**, así que el mismo servidor sirve el chat y los embeddings.
> ⚠️ **El modelo de embeddings debe ser de tipo *embedding*, no de chat.** Un modelo instruct/coder sirve para chat pero **no** para el endpoint `/v1/embeddings`.

---

## 6. Puesta en marcha (paso a paso)

> **Quickstart** (con LM Studio ya arrancado y los dos modelos cargados):
> ```bash
> python3.11 -m venv venv && source venv/bin/activate
> pip install -r requirements.txt
> cp .env.example .env      # ajusta los nombres de tus modelos si hace falta
> python app.py
> ```

Paso a paso:

**1. Clona y entra en el proyecto**
```bash
cd "LangChain con python"
```

**2. Crea y activa un entorno virtual** (requiere **Python 3.10+**; Gradio 6 no soporta 3.9)
```bash
python3.11 -m venv venv         # o cualquier Python 3.10+
source venv/bin/activate        # macOS / Linux
# .\venv\Scripts\activate       # Windows
```

**3. Instala las dependencias**
```bash
pip install -r requirements.txt
```

**4. Configura LM Studio**
```bash
cp .env.example .env
```
Edita `.env` con los identificadores de tus modelos cargados en LM Studio:
```
LMSTUDIO_BASE_URL=http://localhost:1234/v1
LMSTUDIO_API_KEY=lm-studio
LMSTUDIO_CHAT_MODEL=qwen3-coder-30b-a3b-instruct-mlx
LMSTUDIO_EMBEDDING_MODEL=text-embedding-nomic-embed-text-v1.5
```

**5. Arranca LM Studio** con el modelo de chat y el de embeddings cargados y el servidor local encendido.

**6. Lanza la aplicación**
```bash
python app.py
```

**7. Abre la interfaz** en tu navegador:
```
http://localhost:7860
```

### Argumentos de línea de comandos

```bash
python app.py --host 0.0.0.0 --port 7860 --model qwen3-coder-30b-a3b-instruct-mlx --temperature 0.7 --share --debug
```

| Argumento | Por defecto | Descripción |
|---|---|---|
| `--host` | `0.0.0.0` | Host donde sirve la interfaz |
| `--port` | `7860` (o `$PORT`) | Puerto |
| `--model` | `$LMSTUDIO_CHAT_MODEL` | Modelo de chat de LM Studio a usar |
| `--temperature` | `0.7` | Creatividad del modelo |
| `--share` | *desactivado* | Crea un enlace público de Gradio |
| `--debug` | *desactivado* | Modo depuración |

---

## 7. Uso de la interfaz

La interfaz web tiene dos pestañas:

### Pestaña *Chat*
- Escribe tu mensaje y pulsa **Send** (o Enter).
- El panel lateral muestra el **estado de la base de conocimiento** (nº de documentos).
- Botón **Clear Chat History** para reiniciar la conversación.

### Pestaña *Document Management*
1. **Subir documentos**: arrastra archivos PDF y pulsa **Process Files**.
2. **Añadir texto directo**: pega texto y pulsa **Add Text to Knowledge Base**.
3. **Buscar documentos**: escribe términos y pulsa **Search Documents** para ver los fragmentos más relevantes.
4. **Limpiar base de conocimiento**: botón **Clear Knowledge Base**.

> **Flujo típico:** primero sube documentos en *Document Management* → luego pregunta sobre ellos en *Chat*. El asistente indicará cuándo usa información de tus documentos frente a su conocimiento general.

---

## 8. Configuración

Variables de entorno (archivo `.env`):

| Variable | Requerida | Descripción |
|---|---|---|
| `LMSTUDIO_BASE_URL` | ❌ | URL del servidor local de LM Studio (`http://localhost:1234/v1`) |
| `LMSTUDIO_API_KEY` | ❌ | Cualquier valor no vacío (LM Studio no la valida; por defecto `lm-studio`) |
| `LMSTUDIO_CHAT_MODEL` | ❌ | Identificador del modelo de chat cargado en LM Studio |
| `LMSTUDIO_EMBEDDING_MODEL` | ❌ | Identificador del modelo de embeddings cargado en LM Studio |
| `PORT` | ❌ | Puerto (útil en despliegues en contenedor) |

Parámetros ajustables en código:

| Parámetro | Dónde | Por defecto |
|---|---|---|
| `chunk_size` / `chunk_overlap` | `DocumentProcessor` | `1000` / `200` |
| `embedding_model` | `InMemoryVectorStore` | `text-embedding-nomic-embed-text-v1.5` (o `$LMSTUDIO_EMBEDDING_MODEL`) |
| `min_score` (filtro de relevancia) | `RAGRetriever` | `0.3` |
| `memory_window` (memoria de chat) | `RAGAgent` | `10` |
| `max_tokens` | `RAGAgent` | `4000` |

---

## 9. Despliegue

### Docker

```bash
docker build -t rag-assistant .
docker run -p 7860:7860 \
  -e LMSTUDIO_BASE_URL=http://host.docker.internal:1234/v1 \
  rag-assistant
```

La imagen incluye *health check*, usuario no-root y expone el puerto `7860`.

> ℹ️ **LM Studio en Docker:** dentro del contenedor, `localhost` apunta al propio contenedor, no a tu máquina. Para alcanzar LM Studio (que corre en el host) usa `http://host.docker.internal:1234/v1` como `LMSTUDIO_BASE_URL`. En un despliegue remoto, LM Studio local no estará accesible: ahí necesitarías servir los modelos (chat y embeddings) desde un endpoint accesible por red.

---

## 10. Piezas clave del código

- **`RAGAgent.chat()`** ([src/agent/rag_agent.py](src/agent/rag_agent.py)): orquesta todo el flujo RAG — recupera contexto, construye el prompt (`prompt | llm`), invoca al modelo y guarda la memoria. Soporta respuesta en *streaming*.
- **`RAGRetriever.get_context()`** ([src/rag/vector_store.py](src/rag/vector_store.py)): recupera y filtra fragmentos por similitud, respetando un límite de tokens.
- **`DocumentProcessor`** ([src/rag/document_processor.py](src/rag/document_processor.py)): usa `PyPDFLoader` + `RecursiveCharacterTextSplitter` para trocear documentos.
- **`ChatInterface.create_interface()`** ([src/interface/gradio_chat.py](src/interface/gradio_chat.py)): define la UI de Gradio con sus pestañas y manejadores de eventos.

---

## 11. Notas y limitaciones

- El *vector store* es **en memoria**: al reiniciar la app se pierde la base de conocimiento. Para persistencia usarías, por ejemplo, Chroma, FAISS o pgvector.
- Solo se procesan **PDF** (mediante la subida de ficheros) y **texto pegado** en la interfaz; el `DocumentProcessor` únicamente implementa PDF.
- **Todo corre en local y es gratuito** vía LM Studio (chat + embeddings): no hay claves ni créditos de la nube, pero **necesitas LM Studio en marcha** con ambos modelos cargados. La calidad de las respuestas depende del modelo local que uses.
- Como es LM Studio (compatible con OpenAI), podrías apuntar el proyecto a **cualquier servidor compatible con OpenAI** (Ollama, vLLM, LocalAI, o incluso la propia OpenAI) cambiando solo las variables de entorno.
- Proyecto **educativo/de ejemplo**, no endurecido para producción.

---

## 12. Stack tecnológico

`LangChain` · `langchain-openai` · `LM Studio` (chat + embeddings, local) · `Gradio` · `pypdf` · `python-dotenv`

---

## 13. Licencia

Distribuido bajo la **Licencia MIT** — puedes usar, copiar, modificar y distribuir el código libremente (incluido uso comercial), conservando el aviso de copyright. Consulta el archivo [LICENSE](LICENSE) para el texto completo.

> Al ser un proyecto de ejemplo, se proporciona **"tal cual", sin garantías**. Recuerda revisar los derechos del PDF de ejemplo en `docs/` antes de redistribuirlo.

---

*Repositorio de ejemplo para aprender a integrar LangChain con Python y RAG.*
