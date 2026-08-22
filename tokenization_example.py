from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
text = "An incident is an unplanned interruption to a ServiceNow service."
print(tok.tokenize(text))       # the subword pieces
print(tok.encode(text))         # the integer IDs the model actually eats
print(len(tok.encode(text)), "tokens for", len(text), "characters")