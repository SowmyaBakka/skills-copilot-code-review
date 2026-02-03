import pandas as pd
import tiktoken
from transformers import AutoTokenizer

# --------------------------
# Assignment Texts (DO NOT MODIFY)
# --------------------------
texts = {
    "English": (
        "The cat sat on the windowsill, watching the rain fall. "
        "Suddenly, a flash of lightning lit up the sky, startling the little creature. "
        "It leaped down and scurried to its favorite hiding spot under the bed."
    ),
    "Spanish": (
        "El gato estaba sentado en el alféizar de la ventana, mirando la lluvia caer. "
        "De repente, un relámpago iluminó el cielo, sobresaltando a la pequeña criatura. "
        "Saltó y corrió a su escondite favorito debajo de la cama."
    ),
    "Arabic": (
        "جلست القطة على حافة النافذة، تراقب هطول المطر. "
        "وفجأة، أضاءت ومضة من البرق السماء، مما أثار ذهول المخلوق الصغير. "
        "قفزت إلى أسفل وهرعت إلى مكان اختبائها المفضل تحت السرير."
    ),
    "Hindi": (
    "ब ी खड़क पर बैठी ई बारश को दख रही थी। अचानक, आसमान म बजली चमक, जससे छोटा जीव चक गया। वह "
"नीचे कूद गई और ब र के नीचे अपनी पसंदीदा छपने क जगह पर भाग गई।"
    ),
}

# --------------------------
# OpenAI Tokenizers (tiktoken)
# --------------------------
def count_openai_tokens(model_name, text):
    enc = tiktoken.encoding_for_model(model_name)
    return len(enc.encode(text))

# --------------------------
# Hugging Face Tokenizers
# --------------------------
def load_hf_tokenizer(model_id):
    try:
        return AutoTokenizer.from_pretrained(model_id)
    except Exception as e:
        print(f"Failed to load {model_id}: {e}")
        return None

hf_tokenizers = {
    "Llama-3.1-8B": load_hf_tokenizer("meta-llama/Meta-Llama-3.1-8B"),
    "Mistral-v0.3": load_hf_tokenizer("mistralai/Mistral-7B-Instruct-v0.3"),
    "Mistral-Nemo": load_hf_tokenizer("mistralai/Mistral-Nemo-Instruct-2407"),
}

# --------------------------
# Token Count Calculation
# --------------------------
results = {}

for lang, text in texts.items():
    results[lang] = {
        "gpt-3.5-turbo": count_openai_tokens("gpt-3.5-turbo", text),
        "gpt-4": count_openai_tokens("gpt-4", text),
        "gpt-4o": count_openai_tokens("gpt-4o", text),
    }

    for name, tokenizer in hf_tokenizers.items():
        if tokenizer:
            results[lang][name] = len(tokenizer.encode(text))

# --------------------------
# Display Table
# --------------------------
df = pd.DataFrame(results).T
print(df)
# --------------------------
# Save Results to File
# --------------------------
df.to_csv("token_counts.csv")
