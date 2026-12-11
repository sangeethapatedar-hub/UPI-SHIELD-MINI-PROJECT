
import torch
import torch.nn as nn


class URLNet(nn.Module):

    def __init__(
        self,
        char_vocab_size,
        word_vocab_size,
        char_embedding_dim=32,
        word_embedding_dim=64,
        num_filters=64,
        num_classes=2
    ):
        super().__init__()

        # ==================================
        # 1. CHARACTER-LEVEL BRANCH
        # ==================================

        self.char_embedding = nn.Embedding(
            num_embeddings=char_vocab_size,
            embedding_dim=char_embedding_dim,
            padding_idx=0
        )

        self.char_convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=char_embedding_dim,
                out_channels=num_filters,
                kernel_size=k
            )
            for k in [3, 4, 5]
        ])

        # ==================================
        # 2. WORD-LEVEL BRANCH
        # ==================================

        self.word_embedding = nn.Embedding(
            num_embeddings=word_vocab_size,
            embedding_dim=word_embedding_dim,
            padding_idx=0
        )

        self.word_convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=word_embedding_dim,
                out_channels=num_filters,
                kernel_size=k
            )
            for k in [2, 3, 4]
        ])

        # ==================================
        # 3. FUSION LAYER
        # ==================================

        combined_features = num_filters * 6

        self.classifier = nn.Sequential(
            nn.Linear(combined_features, 128),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, num_classes)
        )

    def apply_cnn(self, embedded, conv_layers):

        # Conv1d expects:
        # (batch, embedding_dim, sequence_length)

        embedded = embedded.transpose(1, 2)

        pooled_features = []

        for conv in conv_layers:

            output = torch.relu(conv(embedded))

            # Global max pooling
            pooled = torch.max(output, dim=2).values

            pooled_features.append(pooled)

        return torch.cat(pooled_features, dim=1)

    def forward(self, char_input, word_input):

        # Character representation
        char_embedded = self.char_embedding(char_input)

        char_features = self.apply_cnn(
            char_embedded,
            self.char_convs
        )

        # Word representation
        word_embedded = self.word_embedding(word_input)

        word_features = self.apply_cnn(
            word_embedded,
            self.word_convs
        )

        # Combine both branches
        combined = torch.cat(
            [char_features, word_features],
            dim=1
        )

        # Final classification logits
        logits = self.classifier(combined)

        return logits
