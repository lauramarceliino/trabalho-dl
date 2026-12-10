
import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """
    Adiciona informações de posição à sequência,
    permitindo que o Transformer considere a ordem
    dos pontos da curva de luz.
    """

    def __init__(self, d_model, max_len=2001):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TransformerEncoderModel(nn.Module):

    def __init__(
        self,
        input_dim=1,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.3,
        patch_size=16,
        input_length=2001
    ):
        super().__init__()

        self.patch_size = patch_size
        self.input_length = input_length
        self.num_patches = math.ceil(input_length / patch_size)

        # Projeta blocos consecutivos da curva em tokens.
        self.patch_projection = nn.Conv1d(
            input_dim,
            d_model,
            kernel_size=patch_size,
            stride=patch_size
        )

        # Codificação posicional
        self.positional_encoding = PositionalEncoding(
            d_model=d_model,
            max_len=self.num_patches
        )

        # Camada Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Classificador final
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )

    def forward(self, x):

        # Entrada: (batch, canais, pontos). Completa o último patch se preciso.
        padding = self.num_patches * self.patch_size - x.size(-1)
        if padding > 0:
            x = nn.functional.pad(x, (0, padding))

        # Conv1d produz (batch, características, patches).
        x = self.patch_projection(x).transpose(1, 2)

        # Informação posicional
        x = self.positional_encoding(x)

        # Transformer Encoder
        x = self.transformer_encoder(x)

        # Global Average Pooling
        x = x.mean(dim=1)

        # Classificação
        x = self.classifier(x)

        return x.squeeze(1)


class TransformerEncoderFullResolutionModel(nn.Module):
    """Transformer original: recebe todos os pontos sem agrupamento em patches."""

    def __init__(
        self,
        input_dim=1,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.3,
        input_length=2001,
    ):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, d_model)
        self.positional_encoding = PositionalEncoding(
            d_model=d_model,
            max_len=input_length,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x):
        # Mantém a sequência completa: (batch, 1, pontos) -> (batch, pontos, 1).
        x = x.transpose(1, 2)
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)
        x = self.classifier(x)
        return x.squeeze(1)
