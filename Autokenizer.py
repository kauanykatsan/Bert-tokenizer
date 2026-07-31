from transformers import AutoTokenizer

# Carrega o tokenizer do BERT
tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

texto = "Hello world!"

# Mostra os tokens
tokens = tokenizer.tokenize(texto)
print("Tokens:", tokens)

# Mostra os IDs dos tokens
ids = tokenizer(texto).input_ids
print("IDs:", ids)

# Decodifica cada ID
print("\nDecodificando:")
for token_id in ids:
    print(token_id, "->", tokenizer.decode(token_id))

#o Token [CLS] representa toda a entrada.
#Quando for iniciado terminara coma palavra [SEP] que é o marcador de separação e indica o fim de uma frase.
