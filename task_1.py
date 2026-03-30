import tiktoken
from transformers import AutoTokenizer

texts = {
    "English": "The cat sat on the windowsill, watching the rain fall. Suddenly, a flash of lightning lit up the sky, startling the little creature. It leaped down and scurried to its favorite hiding spot under the bed.",
    "Spanish": "El gato estaba sentado en el alféizar de la ventana, mirando la lluvia caer. De repente, un relámpago iluminó el cielo, sobresaltando a la pequeña criatura. Saltó y corrió a su escondite favorito debajo de la cama.",
    "Arabic": "جلست القطة على حافة النافذة، تراقب هطول المطر. وفجأة، أضاءت ومضة من البرق السماء، مما أثار ذهول المخلوق الصغير. قفزت إلى أسفل وهرعت إلى مكان اختبائها المفضل تحت السرير.",
    "Hindi": "बिल् ली खि ड़की पर बैठी हुई बा रि श को देख रही थी । अचा नक, आसमा न में बि जली चमकी , जि ससे छो टा जी व चौं क गया । वह नी चे कूद गई और बि स्तर के नी चे अपनी पसंदी दा छि पने की जगह पर भा ग गई।"
}


def count_openai_tokens(model, text):
    if model == "gpt-4o":
        # GPT-4o uses a different tokenization scheme.
        encoding = tiktoken.get_encoding("o200k_base")
    else:
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            # Fallback for models not directly mapped by tiktoken.
            encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


def load_hf_tokenizer(model_name):
    kwargs = {"use_fast": True}
    try:
        if "mistral" in model_name.lower():
            try:
                # Some versions support this flag to fix known Mistral regex issues.
                tokenizer = AutoTokenizer.from_pretrained(model_name, fix_mistral_regex=True, **kwargs)
            except TypeError:
                tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        return tokenizer
    except Exception as e:
        print(f"Error loading tokenizer for {model_name}: {e}")
        return None


def main():
    openai_models = ["gpt-3.5-turbo", "gpt-4", "gpt-4o"]
    non_openai_models = [
        "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "mistralai/Mistral-7B-v0.3",
        "mistralai/Mistral-Nemo-Instruct-2407",
    ]

    token_counts = {}

    for model in openai_models:
        for language_name, text in texts.items():
            token_count = count_openai_tokens(model, text)
            if model not in token_counts:
                token_counts[model] = {}
            token_counts[model][language_name] = token_count

    for model in non_openai_models:
        tokenizer = load_hf_tokenizer(model)
        if tokenizer is not None:
            for language_name, text in texts.items():
                token_count = len(tokenizer.encode(text, add_special_tokens=False))
                if model not in token_counts:
                    token_counts[model] = {}
                token_counts[model][language_name] = token_count

    all_models = openai_models + non_openai_models
    languages = list(texts.keys())
    print("Model\t" + "\t".join(languages))
    for model in all_models:
        model_data = token_counts.get(model, {})
        print(f"{model}\t" + "\t".join(str(model_data.get(lang, "N/A")) for lang in languages))


if __name__ == "__main__":
    main()