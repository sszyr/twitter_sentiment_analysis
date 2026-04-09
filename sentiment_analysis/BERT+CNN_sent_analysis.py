######################
## IMPORT LIBRARIES ##
######################

import gc
import re
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from transformers import BertModel, BertTokenizer, AdamW
import matplotlib.pyplot as plt

######################
## BERT + CNN MODEL ##
######################

class BERT_CNN(nn.Module):

    def __init__(self, bert):
        super(BERT_CNN, self).__init__()
        self.bert = BertModel.from_pretrained("dbmdz/bert-base-turkish-cased")
        self.conv = nn.Conv2d(12, 12, kernel_size=(3, 768), padding="valid")
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=(3, 1), stride=1)
        self.dropout = nn.Dropout(0.1)
        self.fc = nn.Linear(552, 3)
        self.flat = nn.Flatten()
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, sent_id, mask):
        _, _, all_layers = self.bert(
            sent_id,
            attention_mask=mask,
            output_hidden_states=True
        )

        all_layers = all_layers[:-1]

        x = torch.transpose(
            torch.cat(tuple([t.unsqueeze(0) for t in all_layers]), 0), 0, 1
        )

        del all_layers
        gc.collect()
        torch.cuda.empty_cache()

        x = self.pool(self.dropout(self.relu(self.conv(self.dropout(x)))))
        x = self.fc(self.dropout(self.flat(self.dropout(x))))

        return self.softmax(x)

#########################
## PREPROCESSING PART ##
#########################

mapping = {"negative": 0, "neutral": 1, "positive": 2}

def data_process(data, labels):
    input_ids = []
    attention_mask = []
    sentences = [el for el in data]
    y = [mapping[e] for e in labels]

    tokenizer = BertTokenizer.from_pretrained("dbmdz/bert-base-turkish-cased")

    for sentence in sentences:
        bert_inp = tokenizer(
            sentence,
            max_length=50,
            padding="max_length",
            truncation=True,
            return_token_type_ids=False
        )
        input_ids.append(bert_inp["input_ids"])
        attention_mask.append(bert_inp["attention_mask"])

    return np.array(input_ids), np.array(attention_mask), np.array(y)


def load_dataset(path):
    with open(path, "r") as f:
        data = json.load(f)
    df = pd.json_normalize(data)
    return df


##################
## LOAD DATASET ##
##################

train = load_dataset("/content/MyDrive/MyDrive/Data/train.json")
val = load_dataset("/content/MyDrive/MyDrive/Data/validation.json")
test = load_dataset("/content/MyDrive/MyDrive/Data/test.json")

train_input_ids, train_attention_masks, train_labels = data_process(
    train["sentence"], train["value"]
)
val_input_ids, val_attention_masks, val_labels = data_process(
    val["sentence"], val["value"]
)
test_input_ids, test_attention_masks, test_labels = data_process(
    test["sentence"], test["value"]
)

########################
## CREATE DATALOADERS ##
########################

batch_size = 16

train_data = TensorDataset(
    torch.tensor(train_input_ids),
    torch.tensor(train_attention_masks),
    torch.tensor(train_labels),
)

train_dataloader = DataLoader(
    train_data,
    sampler=RandomSampler(train_data),
    batch_size=batch_size
)

val_data = TensorDataset(
    torch.tensor(val_input_ids),
    torch.tensor(val_attention_masks),
    torch.tensor(val_labels),
)

val_dataloader = DataLoader(
    val_data,
    sampler=SequentialSampler(val_data),
    batch_size=batch_size
)

##################
## TRAINING PART ##
##################

device = 'cuda' if torch.cuda.is_available() else 'cpu'

bert = BertModel.from_pretrained("dbmdz/bert-base-turkish-cased")

for param in bert.parameters():
    param.requires_grad = False

model = BERT_CNN(bert).to(device)

optimizer = AdamW(model.parameters(), lr=1e-5)

weights = torch.Tensor(
    compute_class_weight(classes=[0, 1, 2], y=train_labels, class_weight="balanced")
).to(device)

cross_entropy = nn.NLLLoss(weight=weights)

def train_model():
    model.train()
    total_loss = 0
    total_preds = []

    for batch in train_dataloader:
        batch = [r.to(device) for r in batch]
        sent_id, mask, labels = batch

        model.zero_grad()
        preds = model(sent_id, mask)

        loss = cross_entropy(preds, labels)
        total_loss += loss.item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_preds.append(preds.detach().cpu().numpy())

    return total_loss / len(train_dataloader), np.concatenate(total_preds, axis=0)


def evaluate():
    model.eval()
    total_loss = 0
    total_preds = []

    for batch in val_dataloader:
        batch = [t.to(device) for t in batch]
        sent_id, mask, labels = batch

        with torch.no_grad():
            preds = model(sent_id, mask)
            loss = cross_entropy(preds, labels)

        total_loss += loss.item()
        total_preds.append(preds.detach().cpu().numpy())

    return total_loss / len(val_dataloader), np.concatenate(total_preds, axis=0)


##################
## TRAIN LOOP ##
##################

epochs = 3
best_valid_loss = float("inf")

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs}")

    train_loss, _ = train_model()
    valid_loss, _ = evaluate()

    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        torch.save(model.state_dict(), "saved_weights.pth")

    print(f"Training Loss: {train_loss:.3f}")
    print(f"Validation Loss: {valid_loss:.3f}")

##################
## TESTING ##
##################

with torch.no_grad():
    preds = model(
        torch.tensor(test_input_ids).to(device),
        torch.tensor(test_attention_masks).to(device)
    )
    preds = preds.detach().cpu().numpy()

preds = np.argmax(preds, axis=1)

print(classification_report(test_labels, preds))
print("Accuracy:", accuracy_score(test_labels, preds))

#################################
## ISTANBUL CONVENTION PART ##
#################################

def data_process_ist(data):
    input_ids = []
    attention_mask = []

    tokenizer = BertTokenizer.from_pretrained("dbmdz/bert-base-turkish-cased")

    for sentence in data:
        bert_inp = tokenizer(
            sentence,
            max_length=50,
            padding="max_length",
            truncation=True,
            return_token_type_ids=False
        )
        input_ids.append(bert_inp["input_ids"])
        attention_mask.append(bert_inp["attention_mask"])

    return np.array(input_ids), np.array(attention_mask)


ist = pd.read_excel("/content/MyDrive/MyDrive/serraa.xlsx")

ist_input_ids, ist_attention_masks = data_process_ist(ist_non100)

ist_seq = torch.tensor(ist_input_ids)
ist_mask = torch.tensor(ist_attention_masks)

with torch.no_grad():
    preds_ist = model(ist_seq.to(device), ist_mask.to(device))
    preds_ist = preds_ist.detach().cpu().numpy()

preds_ist = np.argmax(preds_ist, axis=1)

print(classification_report(un1000_y, preds_ist))
print("Accuracy:", accuracy_score(un1000_y, preds_ist))