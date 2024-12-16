import torch
import torch.nn as nn

from models.attention_rnn import AttentionRNN


class AttentiveSequentialClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=1, output_size=5, dropout=0.1,
                 num_targets=1,
                 rnn_type='gru'):
        super(AttentiveSequentialClassifier, self).__init__()
        self.output_size = output_size

        self.rnn = AttentionRNN(input_size=input_size,
                                hidden_size=hidden_size,
                                num_layers=num_layers,
                                dropout=dropout,
                                rnn_type=rnn_type)

        self.fc_layers = nn.ModuleList()
        for target in range(num_targets):
            # init.xavier_uniform_(linear.weight)
            # init.constant_(linear.bias, 0)
            fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features=hidden_size, out_features=output_size))
            self.fc_layers.append(fc)

    def forward(self, x):
        # Process features using the GRU
        attention_out, rnn_out = self.rnn(x)

        # Final classification
        return [fc(attention_out) for fc in self.fc_layers]


class HierarchicalSequentialClassifier(nn.Module):
    def __init__(self, input_size, hidden_sizes=[64, 16], num_layers=[1, 1], output_size=5, dropout=0.1,
                 n_splits=6,
                 rnn_type='gru'):
        super(HierarchicalSequentialClassifier, self).__init__()
        self.output_size = output_size
        self.n_splits = n_splits
        self.rnn1 = AttentionRNN(input_size=input_size,
                                 hidden_size=hidden_sizes[0],
                                 num_layers=num_layers[0],
                                 dropout=dropout,
                                 rnn_type=rnn_type)

        self.rnn2 = AttentionRNN(input_size=hidden_sizes[0],
                                 hidden_size=hidden_sizes[1],
                                 num_layers=num_layers[1],
                                 dropout=dropout,
                                 rnn_type=rnn_type)

        self.fc = nn.Linear(hidden_sizes[-1], output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        N, T, F = x.size()
        # number of mini sequences
        assert T % self.n_splits == 0
        split_size = T // self.n_splits

        attn_out_list = []
        for i in range(self.n_splits):
            start = i * split_size
            end = (i + 1) * split_size
            mini_x = x[:, start:end, :]

            # Process features using the GRU
            mini_attn_out, _ = self.rnn1(mini_x)
            # mini_attn_out.shape is N x hidden_size
            attn_out_list.append(mini_attn_out)

        concatenated_attn_out = torch.stack(attn_out_list).permute(1, 0, 2)  # N x n_splits x hidden_size
        attention_out, _ = self.rnn2(concatenated_attn_out)
        # Final classification
        out = self.fc(self.dropout(attention_out))
        return out


class SequentialPreferenceClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=1, output_size=3, dropout=0.1,
                 rnn_type='gru'):
        super(SequentialPreferenceClassifier, self).__init__()
        self.output_size = output_size

        self.rnn = AttentionRNN(input_size=input_size,
                                hidden_size=hidden_size,
                                num_layers=num_layers,
                                dropout=dropout,
                                rnn_type=rnn_type)
        self.fc = nn.Linear(hidden_size * 2, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x1, x2):
        def get_features(seq):
            # Process features using the GRU
            attention_out, rnn_out = self.rnn(seq)
            return attention_out

        x1 = get_features(x1)
        x2 = get_features(x2)
        x = torch.cat((x1, x2), dim=-1)
        out = self.fc(self.dropout(x))
        return out
