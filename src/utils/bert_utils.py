import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from transformers import get_linear_schedule_with_warmup
import pickle
import os
from tqdm import tqdm

def train_bert_model(model, train_loader, criterion, optimizer, scheduler, device, epoch=None):
    """
    Train the BERT model for one epoch
    
    Args:
        model: BERT model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to train on
        epoch: Current epoch number (for logging)
    
    Returns:
        avg_loss: Average training loss
        accuracy: Training accuracy
    """
    model.train()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    progress_bar = tqdm(train_loader, desc=f'Training Epoch {epoch+1}' if epoch is not None else 'Training')
    
    for batch in progress_bar:
        # Move batch to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # Clear gradients
        optimizer.zero_grad()
        
        # Forward pass
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        
        # Calculate loss
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        
        # Clip gradients to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Update weights
        optimizer.step()
        scheduler.step()
        
        # Accumulate loss and predictions
        total_loss += loss.item()
        predictions = torch.argmax(logits, dim=-1)
        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        progress_bar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(train_loader)
    accuracy = accuracy_score(all_labels, all_predictions)
    
    return avg_loss, accuracy

def evaluate_bert_model(model, val_loader, criterion, device, epoch=None):
    """
    Evaluate the BERT model
    
    Args:
        model: BERT model
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to evaluate on
        epoch: Current epoch number (for logging)
    
    Returns:
        avg_loss: Average validation loss
        accuracy: Validation accuracy
        predictions: All predictions
        true_labels: All true labels
    """
    model.eval()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    progress_bar = tqdm(val_loader, desc=f'Validation Epoch {epoch+1}' if epoch is not None else 'Validation')
    
    with torch.no_grad():
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            
            # Calculate loss
            loss = criterion(logits, labels)
            
            # Accumulate loss and predictions
            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=-1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(val_loader)
    accuracy = accuracy_score(all_labels, all_predictions)
    
    return avg_loss, accuracy, all_predictions, all_labels

def save_bert_model_and_tokenizer(model, tokenizer, model_path, tokenizer_path=None):
    """
    Save the BERT model and tokenizer
    
    Args:
        model: Trained BERT model
        tokenizer: BERT tokenizer
        model_path: Path to save the model
        tokenizer_path: Path to save the tokenizer (optional)
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    # Save model state dict
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'model_name': model.model_name,
            'num_classes': model.num_classes,
            'dropout_rate': model.dropout_rate,
            'freeze_bert': model.freeze_bert
        }
    }, model_path)
    
    # Save tokenizer if path is provided
    if tokenizer_path:
        os.makedirs(os.path.dirname(tokenizer_path), exist_ok=True)
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(tokenizer, f)
    
    print(f"Model saved to: {model_path}")
    if tokenizer_path:
        print(f"Tokenizer saved to: {tokenizer_path}")

def load_bert_model_and_tokenizer(model_path, tokenizer_path=None, device='cpu'):
    """
    Load the BERT model and tokenizer
    
    Args:
        model_path: Path to the saved model
        tokenizer_path: Path to the saved tokenizer (optional)
        device: Device to load the model on
    
    Returns:
        model: Loaded BERT model
        tokenizer: Loaded tokenizer (if tokenizer_path is provided)
    """
    from src.models.bert import BertSentimentClassifier
    from transformers import BertTokenizer
    
    # Load model checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model_config = checkpoint['model_config']
    
    # Create model with saved configuration
    model = BertSentimentClassifier(
        model_name=model_config['model_name'],
        num_classes=model_config['num_classes'],
        dropout_rate=model_config['dropout_rate'],
        freeze_bert=model_config['freeze_bert']
    )
    
    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Load tokenizer if path is provided
    tokenizer = None
    if tokenizer_path and os.path.exists(tokenizer_path):
        with open(tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)
    else:
        # Use default tokenizer
        tokenizer = BertTokenizer.from_pretrained(model_config['model_name'])
    
    print(f"Model loaded from: {model_path}")
    if tokenizer_path:
        print(f"Tokenizer loaded from: {tokenizer_path}")
    
    if tokenizer_path is not None:
        return model, tokenizer
    else:
        return model

def get_classification_report(y_true, y_pred, target_names=None):
    """
    Generate detailed classification report
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        target_names: Names of the target classes
    
    Returns:
        report: Classification report as string
        metrics: Dictionary containing precision, recall, f1, and support
    """
    if target_names is None:
        target_names = ['Negative', 'Positive']
    
    report = classification_report(y_true, y_pred, target_names=target_names)
    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None
    )
    
    metrics = {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'support': support,
        'accuracy': accuracy_score(y_true, y_pred)
    }
    
    return report, metrics

def create_optimizer_and_scheduler(model, train_loader, learning_rate=2e-5, num_epochs=3, warmup_steps=0.1):
    """
    Create optimizer and learning rate scheduler for BERT fine-tuning
    
    Args:
        model: BERT model
        train_loader: Training data loader
        learning_rate: Learning rate
        num_epochs: Number of training epochs
        warmup_steps: Warmup steps ratio or absolute number
    
    Returns:
        optimizer: AdamW optimizer
        scheduler: Linear scheduler with warmup
    """
    # from transformers import AdamW
    from torch.optim import AdamW
    
    # Create optimizer
    optimizer = AdamW(model.parameters(), lr=learning_rate, eps=1e-8)
    
    # Calculate total steps
    total_steps = len(train_loader) * num_epochs
    
    # Calculate warmup steps
    if warmup_steps < 1:
        warmup_steps = int(total_steps * warmup_steps)
    
    # Create scheduler
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    return optimizer, scheduler