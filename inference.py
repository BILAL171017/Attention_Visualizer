
import torch
import re

from model import Encoder, Decoder, Seq2Seq

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(
    "models/best_attention_model.pth",
    map_location=device,
    weights_only=False
)

en_vocab = checkpoint["en_vocab"]
fr_vocab = checkpoint["fr_vocab"]

fr_idx_to_word = {
    idx: word for word, idx in fr_vocab.items()
}

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3
MAX_LENGTH = 40

encoder = Encoder(
    input_dim=len(en_vocab),
    embedding_dim=256,
    hidden_dim=256,
    num_layers=2,
    dropout=0.2
)

decoder = Decoder(
    output_dim=len(fr_vocab),
    embedding_dim=256,
    encoder_dim=512,
    hidden_dim=256,
    attention_dim=256,
    dropout=0.2
)

model = Seq2Seq(encoder, decoder, device).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


def tokenize(sentence):
    return re.findall(r"\w+|[^\w\s]", sentence.lower())


def translate_sentence(sentence, max_length=40):
    model.eval()

    tokens = tokenize(sentence)
    source_ids = [
        en_vocab.get(token, UNK_IDX) for token in tokens
    ]

    source_ids = source_ids[:max_length - 1]
    source_ids.append(EOS_IDX)

    source_tensor = torch.tensor(
        source_ids, dtype=torch.long
    ).unsqueeze(0).to(device)

    mask = source_tensor != PAD_IDX

    translated_ids = []
    attention_weights = []

    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(source_tensor)

        input_token = torch.tensor([SOS_IDX], device=device)

        for _ in range(max_length):
            prediction, hidden, cell, weights = model.decoder(
                input_token, hidden, cell, encoder_outputs, mask
            )

            predicted_id = prediction.argmax(dim=1).item()

            if predicted_id == EOS_IDX:
                break

            translated_ids.append(predicted_id)
            attention_weights.append(weights.squeeze(0).float().cpu())

            input_token = torch.tensor(
                [predicted_id], device=device
            )

    translated_words = [
        fr_idx_to_word.get(idx, "<UNK>")
        for idx in translated_ids
    ]

    translation = " ".join(translated_words)

    attention_matrix = (
        torch.stack(attention_weights)
        if attention_weights
        else torch.empty((0, len(source_ids)))
    )

    return translation, attention_matrix
