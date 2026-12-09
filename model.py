
PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3


import torch
import torch.nn as nn
import torch.nn.functional as F
import random

class BahdanauAttention(nn.Module):

    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super().__init__()

        self.encoder_projection = nn.Linear(
            encoder_dim, attention_dim, bias=False
        )

        self.decoder_projection = nn.Linear(
            decoder_dim, attention_dim, bias=False
        )

        self.energy = nn.Linear(
            attention_dim, 1, bias=False
        )

    def forward(self, decoder_hidden, encoder_outputs, mask):

        decoder_hidden = decoder_hidden.unsqueeze(1)

        encoder_features = self.encoder_projection(encoder_outputs)
        decoder_features = self.decoder_projection(decoder_hidden)

        scores = self.energy(
            torch.tanh(encoder_features + decoder_features)
        ).squeeze(-1)

        # FIX: Use minimum value supported by current data type
        scores = scores.masked_fill(
            ~mask,
            torch.finfo(scores.dtype).min
        )

        attention_weights = F.softmax(scores, dim=1)

        context = torch.bmm(
            attention_weights.unsqueeze(1),
            encoder_outputs
        ).squeeze(1)

        return context, attention_weights

class Encoder(nn.Module):

    def __init__(
        self,
        input_dim,
        embedding_dim=256,
        hidden_dim=256,
        num_layers=2,
        dropout=0.2
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            input_dim,
            embedding_dim,
            padding_idx=PAD_IDX
        )

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc_cell = nn.Linear(hidden_dim * 2, hidden_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, source):

        embedded = self.dropout(self.embedding(source))

        outputs, (hidden, cell) = self.lstm(embedded)

        # Combine forward and backward states
        hidden = torch.tanh(
            self.fc_hidden(
                torch.cat((hidden[-2], hidden[-1]), dim=1)
            )
        )

        cell = torch.tanh(
            self.fc_cell(
                torch.cat((cell[-2], cell[-1]), dim=1)
            )
        )

        return outputs, hidden, cell

class Decoder(nn.Module):

    def __init__(
        self,
        output_dim,
        embedding_dim=256,
        encoder_dim=512,
        hidden_dim=256,
        attention_dim=256,
        dropout=0.2
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            output_dim,
            embedding_dim,
            padding_idx=PAD_IDX
        )

        self.attention = BahdanauAttention(
            encoder_dim,
            hidden_dim,
            attention_dim
        )

        self.lstm = nn.LSTM(
            embedding_dim + encoder_dim,
            hidden_dim,
            batch_first=True
        )

        self.fc_out = nn.Linear(
            hidden_dim + encoder_dim + embedding_dim,
            output_dim
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        input_token,
        hidden,
        cell,
        encoder_outputs,
        mask
    ):

        input_token = input_token.unsqueeze(1)

        embedded = self.dropout(
            self.embedding(input_token)
        )

        context, attention_weights = self.attention(
            hidden,
            encoder_outputs,
            mask
        )

        context = context.unsqueeze(1)

        lstm_input = torch.cat(
            (embedded, context), dim=2
        )

        output, (hidden_state, cell_state) = self.lstm(
            lstm_input,
            (hidden.unsqueeze(0), cell.unsqueeze(0))
        )

        prediction = self.fc_out(
            torch.cat(
                (
                    output.squeeze(1),
                    context.squeeze(1),
                    embedded.squeeze(1)
                ),
                dim=1
            )
        )

        return (
            prediction,
            hidden_state.squeeze(0),
            cell_state.squeeze(0),
            attention_weights
        )

class Seq2Seq(nn.Module):

    def __init__(self, encoder, decoder, device):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def create_mask(self, source):
        return source != PAD_IDX

    def forward(self, source, target, teacher_forcing_ratio=0.5):

        batch_size = source.shape[0]
        target_length = target.shape[1]
        target_vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(
            batch_size,
            target_length,
            target_vocab_size,
            device=self.device
        )

        encoder_outputs, hidden, cell = self.encoder(source)

        mask = self.create_mask(source)

        input_token = target[:, 0]

        all_attention_weights = []

        for t in range(1, target_length):

            prediction, hidden, cell, attention_weights = self.decoder(
                input_token,
                hidden,
                cell,
                encoder_outputs,
                mask
            )

            outputs[:, t, :] = prediction
            all_attention_weights.append(attention_weights)

            teacher_force = random.random() < teacher_forcing_ratio

            predicted_token = prediction.argmax(1)

            input_token = (
                target[:, t] if teacher_force
                else predicted_token
            )

        attention_tensor = torch.stack(
            all_attention_weights, dim=1
        )

        return outputs, attention_tensor

