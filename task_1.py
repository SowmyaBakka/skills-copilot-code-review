import tiktoken
from transformers import AutoTokenizer

texts = {
    "English": "The cat sat on the windowsill, watching the rain fall. Suddenly, a flash of lightning lit up the sky, startling the little creature. It leaped down and scurried to its favorite hiding spot under the bed.",
    "Spanish": "El gato estaba sentado en el alféizar de la ventana, mirando la lluvia caer. De repente, un relámpago iluminó el cielo, sobresaltando a la pequeña criatura. Saltó y corrió a su escondite favorito debajo de la cama.",
    "Arabic": "جلست القطة على حافة النافذة، تراقب هطول المطر. وفجأة، أضاءت ومضة من البرق السماء، مما أثار ذهول المخلوق الصغير. قفزت إلى أسفل وهرعت إلى مكان اختبائها المفضل تحت السرير.",
    "Hindi": "बिल् ली खि ड़की पर बैठी हुई बा रि श को देख रही थी । अचा नक, आसमा न में बि जली चमकी , जि ससे छो टा जी व चौं क गया । वह नी चे कूद गई और बि स्तर के नी चे अपनी पसंदी दा छि पने की जगह पर भा ग गई।"
}


def count_openai_tokens(model, text):
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        # Fallback for models not directly mapped by tiktoken.
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))

def load_hf_tokenizer(model_name):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        return tokenizer
    except Exception as e:
        print(f"Error loading tokenizer for {model_name}: {e}")
        return None
openai_models = ["gpt-3.5-turbo", "gpt-4", "gpt-4o"]
non_openai_models = ["Llama-3.1-8B", "Mistral-v0.3", "Mistral-Nemo"]
#OpenAI
for model in openai_models:
    print(f"Model: {model}")
    for language_name, text in texts.items():
        token_count = count_openai_tokens(model, text)
        print(f"Language: {language_name}, Token count: {token_count}")
#Non-OpenAI
for model in non_openai_models:
    print(f"Model: {model}")
    tokenizer = load_hf_tokenizer(model)
    if tokenizer is not None:
        for language_name, text in texts.items():
            token_count = len(tokenizer.encode(text))
            print(f"Language: {language_name}, Token count: {token_count}")