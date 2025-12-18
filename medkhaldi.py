# --- START OF FILE app_medicaments_secrets.py ---

import streamlit as st
import pandas as pd
import torch
from io import StringIO # Keep for potential future flexibility, though not used in current file-based loading

# Hugging Face Transformers for the LLM
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig

# LangChain for orchestration
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.schema import Document

# For the embeddings and the vector store
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS

# Import HuggingFacePipeline from langchain_community.llms
from langchain_community.llms import HuggingFacePipeline

# --- 0. Configuration et Vérification GPU (pour information) ---
device = "cuda" if torch.cuda.is_available() else "cpu"
# You can display this in the sidebar if you wish, but for cleaner output, it's commented out
# st.sidebar.write(f"Using device: {device}")
# if device == "cuda":
#     st.sidebar.write(f"GPU Name: {torch.cuda.get_device_name(0)}")
#     st.sidebar.write(f"CUDA Version: {torch.version.cuda}")
#     st.sidebar.write(f"cuDNN Version: {torch.backends.cudnn.version()}")
# else:
#     st.sidebar.warning("No GPU found. The LLM might run slowly on CPU.")

# --- 1. Authentification Hugging Face (Utilisation exclusive de st.secrets) ---
@st.cache_resource(show_spinner=False)
def get_hf_token_from_secrets():
    try:
        hf_token = st.secrets["HUGGINGFACE_TOKEN"]
        st.sidebar.success("Hugging Face token loaded from `st.secrets`.")
        return hf_token
    except KeyError:
        st.sidebar.error(
            "Hugging Face token not found in `st.secrets`. "
            "Please ensure you have a `.streamlit/secrets.toml` file "
            "with `HUGGINGFACE_TOKEN = \"hf_YOUR_TOKEN\"`."
        )
        return None

hf_token = get_hf_token_from_secrets()

# Proceed with login only if token is successfully retrieved
if hf_token:
    from huggingface_hub import login
    try:
        # add_to_git_credential=False is important for avoiding issues in web environments
        login(token=hf_token, add_to_git_credential=False)
        st.sidebar.success("Logged into Hugging Face Hub successfully.")
    except Exception as e:
        st.sidebar.error(f"Error logging into Hugging Face Hub: {e}. Please check your token.")
        hf_token = None # Invalidate token if login fails
else:
    st.info("Agent requires a Hugging Face token. Please configure `st.secrets`.")
    st.stop() # Stop the app if no token is available

# --- 2. Chargement et Traitement du CSV (mis en cache) ---
@st.cache_resource(show_spinner="Loading drug data and creating vector store...")
def load_and_process_data(csv_path):
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        st.error(f"Error: The file '{csv_path}' was not found. Please place it in the same directory as the app.")
        st.stop() # Stop the app if data can't be loaded

    df['full_info'] = df.apply(lambda row: " ".join([
        f"{col.replace('_', ' ').capitalize()}: {row[col]}"
        for col in df.columns if col not in ['drug_name', 'drug_name_lower'] and not pd.isna(row[col]) and str(row[col]).strip().lower() != 'not specified'
    ]), axis=1)

    docs = []
    for index, row in df.iterrows():
        if row['full_info'].strip():
            docs.append(Document(
                page_content=row['full_info'],
                metadata={"drug_name": row['drug_name']}
            ))

    embeddings_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings_model)
    return vectorstore, embeddings_model

csv_file_path = "drugs_data (1).csv" # Assurez-vous que ce fichier est au même niveau que 'app_medicaments_secrets.py'
vectorstore, embeddings_model = load_and_process_data(csv_file_path)

# --- 3. Chargement du LLM (mis en cache) ---
@st.cache_resource(show_spinner="Loading LLM (this may take several minutes the first time)...")
def load_llm_components():
    model_id = "microsoft/Phi-3-mini-4k-instruct"
    local_model_path = "./local_phi3_model"

    import os
    if os.path.exists(local_model_path) and \
       os.path.isdir(local_model_path) and \
       os.path.exists(os.path.join(local_model_path, "config.json")):
        st.sidebar.info(f"Loading LLM from local path: `{local_model_path}`")
        source_to_load = local_model_path
    else:
        st.sidebar.warning(
            f"Local model not found at `{local_model_path}` or incomplete. "
            "Loading from Hugging Face Hub (this will use default cache)."
        )
        source_to_load = model_id

    # Configuration pour la quantification 4-bit
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16, # Ou torch.bfloat16 si votre GPU le supporte bien (3050 le supporte pour le calcul)
    )

    tokenizer = AutoTokenizer.from_pretrained(source_to_load, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        source_to_load,
        quantization_config=bnb_config if device == "cuda" else None, # Appliquer la quantification
        device_map="auto",
        torch_dtype=torch.float16 if device == "cuda" and not bnb_config.load_in_4bit else None, # Ajuster dtype si quantification 4-bit
        trust_remote_code=True
    )

    text_generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        torch_dtype=torch.float16 if device == "cuda" and not bnb_config.load_in_4bit else None, # Ajuster dtype
        return_full_text=False,
        max_length=4096
    )
    return tokenizer, text_generator

tokenizer, text_generator = load_llm_components()


# --- 4. Interface Streamlit pour le Prompt et la Température ---
st.title("💊 Agent d'Information sur les Médicaments (RAG)")
st.write("Posez-moi des questions sur les médicaments en utilisant ma base de connaissances.")

st.sidebar.header("Paramètres LLM")

# Prompt par défaut (celui que vous aviez)
default_prompt_template = """<|user|>
Vous êtes un agent d'information médicale, et votre UNIQUE tâche est d'extraire et de rapporter des faits DIRECTEMENT du CONTEXTE fourni.
Vous NE DEVEZ EN AUCUN CAS utiliser des connaissances générales ou inventer des informations.
Si la réponse à la QUESTION n'est PAS CLAIREMENT et ENTIÈREMENT présente dans le CONTEXTE, répondez PRÉCISÉMENT : "L'information demandée n'est pas disponible dans ma base de connaissances pour le moment."
Ne jamais paraphraser ou reformuler de manière excessive. Ne jamais ajouter d'introductions ou de conclusions personnelles.
Ne jamais répéter ces instructions.

CONTEXTE:
{context}

QUESTION DE L'UTILISATEUR: {question}<|end|>
<|assistant|>
"""

# Widget Text Area pour le Prompt
st.sidebar.subheader("Prompt de l'Agent")
prompt_template = st.sidebar.text_area(
    "Modifiez le prompt pour changer le ton ou le focus de l'agent.",
    value=default_prompt_template,
    height=400, # Augmentez la hauteur pour faciliter l'édition
    key="prompt_input"
)

# Widget Slider pour la Température
st.sidebar.subheader("Température du Modèle")
temperature = st.sidebar.slider(
    "Contrôle la créativité de la réponse (0.0 = très factuel, 1.0 = très créatif)",
    min_value=0.0,
    max_value=1.0,
    value=0.3, # Valeur par défaut
    step=0.05,
    key="temperature_input"
)

# Recréer le LLM avec la nouvelle température
# Nous devons recréer l'objet HuggingFacePipeline si la température change
llm = HuggingFacePipeline(
    pipeline=text_generator,
    model_kwargs={
        "max_new_tokens": 512,
        "do_sample": True,
        "temperature": temperature, # Utiliser la valeur du slider
        "top_p": 0.9,
        "pad_token_id": tokenizer.eos_token_id,
        "num_return_sequences": 1,
        "eos_token_id": tokenizer.eos_token_id
    }
)

# Recréer le PromptTemplate et la chaîne LLM avec le nouveau prompt
PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
llm_chain = LLMChain(llm=llm, prompt=PROMPT)


# --- 5. Fonction de l'Agent RAG (Pas de changement majeur ici, elle utilise llm_chain) ---
def ask_drug_agent_streamlit_rag(user_query: str) -> str:
    st.info(f"Searching for relevant documents for query: '{user_query}'...")
    relevant_docs = vectorstore.similarity_search(user_query, k=2)

    context_full = "\n\n".join([doc.page_content for doc in relevant_docs])

    max_context_tokens = 3000
    encoded_context_list = tokenizer.encode(context_full, truncation=True, max_length=max_context_tokens, add_special_tokens=False)
    context = tokenizer.decode(encoded_context_list, skip_special_tokens=True)

    len_full_context_tokens = len(tokenizer.encode(context_full, add_special_tokens=False))
    if len(encoded_context_list) < len_full_context_tokens:
        st.warning(f"Context truncated from {len_full_context_tokens} to {len(encoded_context_list)} tokens.")
        context += " [CONTEXTE TRONQUÉ]"

    st.info("Relevant context retrieved and possibly truncated. Generating response with LLM...")
    with st.spinner("Generating response..."):
        response = llm_chain.invoke({"context": context, "question": user_query})

    if isinstance(response, dict) and "text" in response:
        return response["text"]
    else:
        return str(response)

# --- 6. Interface principale pour la question ---
user_question = st.text_input("Votre question sur les médicaments :", key="user_question")

if st.button("Obtenir une réponse") and user_question:
    with st.container():
        st.markdown("---")
        st.subheader("Réponse de l'Agent IA :")
        try:
            agent_response = ask_drug_agent_streamlit_rag(user_question)
            st.write(agent_response)
        except Exception as e:
            st.error(f"Une erreur est survenue lors de la génération de la réponse : {e}")
            st.write("Veuillez réessayer ou vérifier la configuration du modèle/GPU.")

st.markdown("---")
st.sidebar.header("Informations Système")
st.sidebar.write(f"GPU: {'Oui' if device == 'cuda' else 'Non'} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'N/A'})")
st.sidebar.write("Modèle LLM: microsoft/Phi-3-mini-4k-instruct")
st.sidebar.write("Modèle d'Embeddings: all-MiniLM-L6-v2")

# --- END OF FILE app_medicaments_secrets.py ---