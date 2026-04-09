######################
## IMPORT LIBRARIES ##
######################

import json
from sklearn.metrics import confusion_matrix
from transformers import Trainer, TrainingArguments
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification

################################
## DATA PROCESSING & LOADING ##
################################

class DataProcessor:

    def __init__(self, model_name):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.mapping = {"negative": 0, "neutral": 1, "positive": 2}

    def load_json(self, path):
        with open(path, "r") as f:
            return json.load(f)

    def feature_extraction(self, data, max_seq_lenght=50):
        sentences = [el["sentence"] for el in data]
        y = [self.mapping[el["value"]] for el in data]
        return self.tokenizer(
            sentences,
            padding="max_length",
            truncation=True,
            max_length=max_seq_lenght,
        ), y

    def feature_extraction_ist(self, data, max_seq_lenght=50):
        return self.tokenizer(
            data,
            padding="max_length",
            truncation=True,
            max_length=max_seq_lenght,
        )


class BOUNDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


class ISTDataset(torch.utils.data.Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        return item

    def __len__(self):
        return 1000


########################
## MODEL & TRAINING ##
########################

class ModelTrainer:

    def __init__(self, model_name, device, y_train):
        self.device = device
        self.model_name = model_name
        self.weights = torch.Tensor(
            compute_class_weight(classes=[0, 1, 2], y=y_train, class_weight="balanced")
        ).to(device)

    def base_model(self):
        return AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=3
        ).to(self.device)

    def compute_metrics(self, pred):
        labels = pred.label_ids
        preds = pred.predictions.argmax(-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="macro"
        )
        acc = accuracy_score(labels, preds)
        return {
            "accuracy": acc,
            "f1": f1,
            "precision": precision,
            "recall": recall,
        }

    def get_trainer(self, train_set, dev_set):

        trainer = self

        class MultilabelTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False):
                labels = inputs.pop("labels")
                outputs = model(**inputs)
                logits = outputs.logits
                loss_fct = torch.nn.CrossEntropyLoss(weight=trainer.weights)
                loss = loss_fct(
                    logits.view(-1, self.model.config.num_labels),
                    labels,
                )
                return (loss, outputs) if return_outputs else loss

        training_args = TrainingArguments(
            output_dir="transformer_results",
            overwrite_output_dir=True,
            num_train_epochs=10,
            per_device_train_batch_size=24,
            gradient_accumulation_steps=1,
            per_device_eval_batch_size=36,
            warmup_steps=300,
            weight_decay=0.1,
            learning_rate=1e-5,
            logging_dir="transformer_logs",
            logging_steps=5,
            load_best_model_at_end=True,
            evaluation_strategy="steps",
            metric_for_best_model="recall",
            do_eval=True,
            save_total_limit=1,
        )

        return MultilabelTrainer(
            args=training_args,
            train_dataset=train_set,
            eval_dataset=dev_set,
            compute_metrics=self.compute_metrics,
            model_init=self.base_model,
        )


##################
## PREDICTION ##
##################

class Predictor:

    def __init__(self, trainer):
        self.trainer = trainer

    def predict(self, dataset):
        return self.trainer.predict(dataset)


##################
## PLOTTING ##
##################

class Plotter:

    def plot_confusion_matrix(
        self,
        cm,
        classes,
        normalize=False,
        title="Confusion matrix",
        cmap=plt.cm.Blues,
    ):
        import itertools

        if normalize:
            cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
            print("Normalized confusion matrix")
        else:
            print("Confusion matrix, without normalization")

        print(cm)

        plt.imshow(cm, interpolation="nearest", cmap=cmap)
        plt.title(title)
        plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)

        fmt = ".2f" if normalize else "d"
        thresh = cm.max() / 2.0
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            plt.text(
                j,
                i,
                format(cm[i, j], fmt),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

        plt.ylabel("True label")
        plt.xlabel("Predicted label")
        plt.tight_layout()


########################
## ORCHESTRATION ##
########################

class Pipeline:

    def __init__(self):
        self.model_name = "dbmdz/bert-base-turkish-cased"

        if torch.cuda.is_available():
            device = "cuda:0"
        else:
            device = "cpu"

        self.device = torch.device(device)

        self.processor = DataProcessor(self.model_name)

    def run(self):

        # Load data
        train = self.processor.load_json("/content/MyDrive/MyDrive/Data/THESIS DATA/train.json")
        val = self.processor.load_json("/content/MyDrive/MyDrive/Data/THESIS DATA/validation.json")
        test = self.processor.load_json("/content/MyDrive/MyDrive/Data/THESIS DATA/test.json")
        twitter_dataset = pd.read_csv("/content/MyDrive/MyDrive/Data/THESIS DATA/scrapped_tweets.json")

        # Feature extraction
        x_train, y_train = self.processor.feature_extraction(train)
        x_val, y_val = self.processor.feature_extraction(val)
        x_test, y_test = self.processor.feature_extraction(test)

        train_set = BOUNDataset(x_train, y_train)
        dev_set = BOUNDataset(x_val, y_val)
        test_set = BOUNDataset(x_test, y_test)

        # Trainer
        trainer_obj = ModelTrainer(self.model_name, self.device, y_train)
        trainer = trainer_obj.get_trainer(train_set, dev_set)

        trainer.train()

        # Prediction
        predictor = Predictor(trainer)

        # Unsupervised analysis with Istanbul Convention data
        istanbul_convention_data = ISTDataset(twitter_dataset)
        pred_1000 = predictor.predict(istanbul_convention_data)

        # Plot
        plotter = Plotter()
        cm_biba = confusion_matrix(balance_y, preds_b)

        plt.figure()
        plotter.plot_confusion_matrix(
            cm_biba, classes=["Negative", "Neutral", "Positive"]
        )
        plt.savefig("/content/MyDrive/MyDrive/bert_balance.png")


##################
## RUN PIPELINE ##
##################

if __name__ == "__main__":
    pipeline = Pipeline()
    pipeline.run()