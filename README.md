# LocalChat — Local Llama + ChatGPT + RAG (Dual Pass)

LocalChat è un chatbot desktop (PyQt5) pensato per:
- chattare **in locale** con un modello GGUF tramite `llama-cpp-python`
- usare **ChatGPT via API** (OpenAI / provider compatibili)
- interrogare documenti aziendali tramite **RAG** (retrieval + risposta citata)
- opzionalmente fare **web search** quando si usa ChatGPT (se abilitato dall’utente)

L’obiettivo del progetto è avere **un’unica UI** che unisce:
1) risposta rapida in locale (privacy/offline)
2) risposta più “forte” con modelli remoti (quando serve)
3) ricerca nei documenti (RAG) con citazioni e comportamento controllato


---

## Funzionalità principali

### 1) Engine selezionabile
Puoi scegliere da UI:
- **Local Llama**: usa un modello GGUF locale con `llama-cpp-python`.   
- **ChatGPT (API)**: usa OpenAI Responses API tramite SDK Python `openai`. :contentReference[oaicite:1]{index=1}  

---

### 2) Documenti (Upload / Delete / Read Selected)
Nella sezione **DOCUMENTS** puoi:
- caricare file `.txt` e `.pdf`
- selezionare documenti specifici
- premere **Read Selected** (solo in modalità ChatGPT) per “caricare” *solo quei documenti* nel contesto di ChatGPT

Perché esiste “Read Selected”?
- evita sprechi di token: ChatGPT legge i documenti **solo quando vuoi tu**
- puoi cambiare selezione e ricaricare solo ciò che serve

Internamente la UI costruisce un blocco “DOCUMENTS …” in cui concatena i testi estratti (per i PDF usa `pypdf`), e lo aggiunge come `system` message.

---

### 3) Web search con ChatGPT (opzionale)
Quando usi **ChatGPT**, puoi abilitare la **Web Search** dalla UI.
- Se abilitata, vengono passati i `tools=[{"type":"web_search"}]` alla Responses API. :contentReference[oaicite:2]{index=2}  
- Le risposte arrivano in streaming tramite eventi (es. `response.output_text.delta`). :contentReference[oaicite:3]{index=3}  

---

## RAG: come funziona (Dual Pass: Sparse + Dense)

La parte RAG è pensata per recuperare informazioni dai documenti con due strategie **complementari**:

### A) Sparse retrieval (keyword/exact match)
- cerca nei documenti in modo “classico” (parole chiave)
- tipicamente implementato con BM25 (ranking probabilistico per IR).   

Vantaggi:
- ottimo per nomi, stringhe esatte, codici, sigle
- molto preciso sulle corrispondenze letterali

### B) Dense retrieval (semantic/context)
- usa embeddings (vettori) e una ricerca per similarità (es. FAISS)   
- recupera anche contenuti “simili” semanticamente, non per forza con le stesse parole

Vantaggi:
- ottimo quando la domanda è “di significato”
- utile per riassunti/overview e contesto sparso nel documento

### Dual Pass
Il sistema esegue due passaggi:
1) **PASS 1 — Sparse**: trova corrispondenze esatte
2) **PASS 2 — Dense Context**: espande il contesto semanticamente per non perdere pezzi rilevanti

Poi applica una pipeline a “multi-pass”:
- **Extract pass**: estrae candidate answer con citazioni numeriche
- **Synthesis pass**: sintetizza la risposta finale usando SOLO le fonti (SOURCES)

Questo approccio riduce hallucinations perché:
- i prompt di estrazione/sintesi impongono: “non inventare, cita [x]”.

---

## Token recycling (Local Llama)

I modelli locali hanno una finestra contesto limitata.
Per evitare errori tipo “context exceeded”, LocalChat usa una strategia di **riciclo**:

1) costruisce i messaggi: `system prompt + history`
2) calcola una stima token (usando la tokenization del modello quando disponibile)
3) se supera il budget:
   - rimuove i messaggi più vecchi (prima parte della history)
4) se il singolo input utente è troppo lungo:
   - lo tronca automaticamente e avvisa in UI

In pratica:
- **non** si blocca per prompt troppo lunghi
- mantiene la conversazione “recente” entro il budget

---

## Note su API Key (ChatGPT)

Attualmente la chiave API viene salvata in locale in un file JSON per comodità della UI.

Questa soluzione è pratica, ma **non è ottimale dal punto di vista della sicurezza**.  
È presente un TODO dedicato per migliorare la gestione della chiave (vedi sezione roadmap).

---

## Struttura progetto (high level)

- `main.py`  
  Avvia l’app PyQt5 con tema dark.

- `llama.py`  
  UI + logica:
  - gestione documenti
  - selezione engine
  - RAG dual-pass e multi-pass
  - streaming token (local e chatgpt)

- `rag.py`  
  Implementazione HybridRAG (indice, retrieval sparse+dense, chunking, ecc.)

- `openai_engine.py` (opzionale/estendibile)  
  Wrapper più pulito per Responses API, web search, citations.

---

## TODO (roadmap)

- Selezione intelligente tra dense e sparse (o mix) in base alla richiesta, per ridurre tempi quando non serve contesto ampio
- Refactoring: dividere il codice in classi/moduli più chiari (UI / engines / rag / storage / settings)
- Scalabilità: architettura più pulita (es. pattern MVC/MVVM)
- UI/UX: rendere l’interfaccia più user friendly
- Aumentare accuratezza del Dense RAG per recuperare tutte le info senza tralasciarle
- Bug fix (streaming edge cases, layout, ecc.)
- Privacy API key (criptare o usare keyring / credential manager)
- Sistemi di sicurezza (limitare prompt injection via docs, sanitizzazione, ecc.)
- Ambiente virtuale (venv/conda) + istruzioni cross-platform

---

## Setup rapido

### Requisiti
- Python **3.10**
- Un modello GGUF in `models/` (es. `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf`)
