import torch
import torch.nn as nn
import torch.nn.functional as F
import os

class Trainer:

    def __init__(self, train_model, device,save_path = None,thresold=None):

        self.device = device
        self.model = train_model.to(self.device)

        self.loss_function = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            weight_decay=0.0001,
            lr=0.001
        )
        self.thresold = thresold

        self.save_path = save_path

        if self.save_path is None:
            self.save_path = "model_checkpointer"

        os.makedirs(self.save_path,exist_ok=True)
        

    def train(self,train_data,validation_dataset=None,epochs=10):
        train_loss_list = []
        validation_loss_list = []
    
        train_epoch_mean = []
        validation_epoch_mean = []
    
        for epoch in range(epochs):
    
            # Training
            self.model.train()
    
            train_running_loss = 0.0
            train_total_samples = 0
    
            for batch_idx, (images, labels) in enumerate(
                train_data, start=1
            ):
                images = images.to(self.device)
                labels = labels.to(self.device)
    
                self.optimizer.zero_grad(set_to_none=True)
    
                outputs = self.model(images)
                loss = self.loss_function(outputs, labels)
    
                loss.backward()
                self.optimizer.step()
    
                batch_loss = loss.item()
                batch_size = images.size(0)
    
                train_running_loss += batch_loss * batch_size
                train_total_samples += batch_size
    
                current_epoch = epoch + batch_idx / len(train_data)
    
                train_loss_list.append({
                    "epoch": current_epoch,
                    "batch": batch_idx,
                    "loss": batch_loss
                })
    
                print(
                    f"Epoch [{current_epoch:.2f}/{epochs}] "
                    f"Train Batch [{batch_idx}/{len(train_data)}] "
                    f"Loss: {batch_loss:.4f}"
                )
    
            # Mean training loss for this epoch
            train_mean = train_running_loss / train_total_samples
    
            train_epoch_mean.append({
                "epoch": epoch + 1,
                "loss": train_mean
            })
    
            # Validation
            if validation_dataset is not None:
    
                self.model.eval()
    
                validation_running_loss = 0.0
                validation_total_samples = 0
    
                with torch.no_grad():
    
                    for batch_idx, (images, labels) in enumerate(
                        validation_dataset, start=1
                    ):
                        images = images.to(self.device)
                        labels = labels.to(self.device)
    
                        outputs = self.model(images)
                        loss = self.loss_function(outputs, labels)
    
                        batch_loss = loss.item()
                        batch_size = images.size(0)
    
                        validation_running_loss += batch_loss * batch_size
                        validation_total_samples += batch_size
    
                        validation_loss_list.append({
                            "epoch": epoch + 1,
                            "batch": batch_idx,
                            "loss": batch_loss
                        })
    
                        print(
                            f"Epoch [{epoch + 1}/{epochs}] "
                            f"Validation Batch "
                            f"[{batch_idx}/{len(validation_dataset)}] "
                            f"Loss: {batch_loss:.4f}"
                        )
    
                # Mean validation loss for this epoch
                validation_mean = (
                    validation_running_loss / validation_total_samples
                )
    
                validation_epoch_mean.append({
                    "epoch": epoch + 1,
                    "loss": validation_mean
                })
    
                print(
                    f"\nEpoch {epoch + 1} Summary | "
                    f"Train Mean Loss: {train_mean:.4f} | "
                    f"Validation Mean Loss: {validation_mean:.4f}"
                )
    
            else:
                print(
                    f"\nEpoch {epoch + 1} Summary | "
                    f"Train Mean Loss: {train_mean:.4f}"
                )
    
            print("-" * 60)


            checkpointer = {
                'epoch':epoch+1,
                'model_state_dict':self.model.state_dict(),
                'optimizer_state_dict':self.optimizer.state_dict(),
                'train_loss':train_mean
            }

            if validation_dataset is not  None:
                checkpointer['validation_loss'] = validation_mean

            checkpointer_path = os.path.join(
                self.save_path,
                f"Checkpoint_epoch_{epoch+1}.pth"
            )

            try:
                torch.save(checkpointer,checkpointer_path)

            except (OSError, RuntimeError) as error:
                print(f"Could not save checkpoint {checkpointer_path}: {error}")
                continue

            print(f"Checkpoint saved {checkpointer_path}")
    
        return (
            train_loss_list,
            validation_loss_list,
            train_epoch_mean,
            validation_epoch_mean
        )


    def evaluate(self, data, threshold=None):
    
        if len(data.dataset) == 0:
            raise ValueError("Empty dataset")

        if threshold is None:
            threshold = self.thresold
    
        self.model.eval()
    
        all_logits = []
        all_probabilities = []
        all_actual_labels = []
        all_predicted_classes = []
    
        with torch.no_grad():
            for images, labels in data:
                images = images.to(self.device)
                labels = labels.to(self.device)
    
                outputs = self.model(images)
                probabilities = torch.softmax(outputs, dim=1)
    
                max_probability, predicted_class = probabilities.max(dim=1)
    
                if threshold is not None:
                    predicted_class = torch.where(
                        max_probability >= threshold,
                        predicted_class,
                        -1
                    )
    
                all_logits.append(outputs.cpu())
                all_probabilities.append(probabilities.cpu())
                all_actual_labels.append(labels.cpu())
                all_predicted_classes.append(predicted_class.cpu())
    
        return (
            torch.cat(all_logits),
            torch.cat(all_probabilities),
            torch.cat(all_actual_labels),
            torch.cat(all_predicted_classes)
        )
    