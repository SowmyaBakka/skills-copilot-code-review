import tiktoken

texts = {
    "English": "The cat sat on the windowsill, watching the rain fall. Suddenly, a flash of lightning lit up the sky, startling the little creature. It leaped down and scurried to its favorite hiding spot under the bed.",
    "Spanish": "El gato estaba sentado en el alféizar de la ventana, mirando la lluvia caer. De repente, un relámpago iluminó el cielo, sobresaltando a la pequeña criatura. Saltó y corrió a su escondite favorito debajo de la cama.",
    "Arabic": "جلست القطة على حافة النافذة، تراقب هطول المطر. وفجأة، أضاءت ومضة من البرق السماء، مما أثار ذهول المخلوق الصغير. قفزت إلى أسفل وهرعت إلى مكان اختبائها المفضل تحت السرير.",
    "Hindi": "बिल्ली खिड़की पर बैठी हुई बारिश को देख रही थी। अचानक, आसमान में बिजली चमकी, जिससे छोटा जीव चौंक गया। वह नीचे कूद गई और बिस्तर के नीचे अपनी पसंदीदा छिपने की जगह पर भाग गई।",
}


def count_openai_tokens(model, text):
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        # Fallback for models not directly mapped by tiktoken.
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


# english = "The cat sat on the windowsill, watching the rain fall. Suddenly, a flash of lightning lit up the sky, startling the little creature. It leaped down and scurried to its favorite hiding spot under the bed."
# spanish = "El gato estaba sentado en el alféizar de la ventana, mirando la lluvia caer. De repente, un relámpago iluminó el cielo, sobresaltando a la pequeña criatura. Saltó y corrió a su escondite favorito debajo de la cama."
# arabic = "جلست القطة على حافة النافذة، تراقب هطول المطر. وفجأة، أضاءت ومضة من البرق السماء، مما أثار ذهول المخلوق الصغير. قفزت إلى أسفل وهرعت إلى مكان اختبائها المفضل تحت السرير."
# hindi = "बिल्ली खिड़की पर बैठी हुई बारिश को देख रही थी। अचानक, आसमान में बिजली चमकी, जिससे छोटा जीव चौंक गया। वह नीचे कूद गई और बिस्तर के नीचे अपनी पसंदीदा छिपने की जगह पर भाग गई।"

models = ["gpt-3.5-turbo", "gpt-4", "gpt-4o", "Llama-3.1-8B", "Mistral-v0.3", "Mistral-Nemo"]
# languages = {
#     "English": english,
#     "Spanish": spanish,
#     "Arabic": arabic,
#     "Hindi": hindi,
# } 

for model in models:
    print(f"Model: {model}")
    for language_name, text in texts.items():
        token_count = count_openai_tokens(model, text)
        print(f"Language: {language_name}, Token count: {token_count}")