from isocline_infer.models.tokenizer import Tokenizer

tokenizer = Tokenizer(
    "models/qwen-0.5b"
)

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant."
    },
    {
        "role": "user",
        "content": "What is GPU memory?"
    }
]

tokens = tokenizer.encode_chat(messages)

print("Token IDs:", tokens)

print("Token count:", len(tokens))

print("Decoded prompt:", tokenizer.decode(tokens))

print("EOS tokens:", tokenizer.stop_token_ids)

print("\nIndividual tokens:")

for token in tokens:

    print(
        token,
        repr(
            tokenizer.tokenizer.convert_ids_to_tokens(
                token
            )
        )
    )