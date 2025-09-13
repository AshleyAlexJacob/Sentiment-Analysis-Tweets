import torch
import torch.nn as nn
from src.data.load_data import load_csv_data
from src.data.bert_dataset import TwitterSentimentBertDataset, collate_fn_bert
from src.models.bert import BertSentimentClassifier
from src.utils.bert_utils import (
    train_bert_model, evaluate_bert_model, save_bert_model_and_tokenizer,
    get_classification_report, create_optimizer_and_scheduler
)
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer
import mlflow
from datetime import datetime
import dagshub
import os
import warnings

# Suppress some warnings
warnings.filterwarnings("ignore", category=UserWarning)

def main():
    """
    Main training pipeline for BERT sentiment analysis
    """
    
    # MLflow experiment setup
    experiment_name = "Twitter-Sentiment-Analysis-BERT"
    _ = mlflow.set_experiment(experiment_name)
    
    # Hyperparameters
    NUM_EPOCHS = 50  # BERT typically needs fewer epochs
    BATCH_SIZE = 16  # Smaller batch size for BERT due to memory constraints
    LEARNING_RATE = 2e-5  # Standard BERT fine-tuning learning rate
    MAX_LENGTH = 128  # Maximum sequence length for BERT
    WARMUP_STEPS = 0.1  # 10% of training steps for warmup
    MODEL_NAME = 'bert-base-uncased'
    DROPOUT_RATE = 0.1
    FREEZE_BERT = False  # Set to True to freeze BERT layers
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create artifacts directory
    os.makedirs('artifacts', exist_ok=True)
    
    # Load data
    print("Loading data...")
    data = load_csv_data('data/processed/processed.csv')
    
    if data is None:
        print("Error: Could not load data")
        return
    
    # For quick testing (uncomment next line)
    # data = data[:1000]
    
    texts = data['cleaned_text'].tolist()
    labels = data['labels'].tolist()
    
    print(f"Total samples: {len(texts)}")
    print(f"Label distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    
    # Initialize tokenizer
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    
    # Create datasets
    print("Creating datasets...")
    train_dataset = TwitterSentimentBertDataset(
        X_train, y_train, tokenizer_name=MODEL_NAME, max_length=MAX_LENGTH
    )
    
    val_dataset = TwitterSentimentBertDataset(
        X_val, y_val, tokenizer_name=MODEL_NAME, max_length=MAX_LENGTH
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        collate_fn=collate_fn_bert,
        num_workers=2,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        collate_fn=collate_fn_bert,
        num_workers=2,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    
    # Initialize model
    print("Initializing BERT model...")
    model = BertSentimentClassifier(
        model_name=MODEL_NAME,
        num_classes=2,
        dropout_rate=DROPOUT_RATE,
        freeze_bert=FREEZE_BERT
    )
    
    model.to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer and scheduler
    optimizer, scheduler = create_optimizer_and_scheduler(
        model=model,
        train_loader=train_loader,
        learning_rate=LEARNING_RATE,
        num_epochs=NUM_EPOCHS,
        warmup_steps=WARMUP_STEPS
    )
    
    # Start MLflow run
    with mlflow.start_run(run_name=f"BERT-{datetime.now().strftime('%Y%m%d-%H%M%S')}") as run:
        
        # Log parameters
        mlflow.log_params({
            "model_name": MODEL_NAME,
            "num_epochs": NUM_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_length": MAX_LENGTH,
            "warmup_steps": WARMUP_STEPS,
            "dropout_rate": DROPOUT_RATE,
            "freeze_bert": FREEZE_BERT,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "train_size": len(X_train),
            "val_size": len(X_val),
            "criterion": "CrossEntropyLoss",
            "optimizer": "AdamW"
        })
        
        # Training loop
        best_val_acc = 0.0
        best_val_f1 = 0.0
        
        for epoch in range(NUM_EPOCHS):
            print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
            print("=" * 50)
            
            # Training
            train_loss, train_acc = train_bert_model(
                model, train_loader, criterion, optimizer, scheduler, device, epoch
            )
            
            # Validation
            val_loss, val_acc, val_predictions, val_true = evaluate_bert_model(
                model, val_loader, criterion, device, epoch
            )
            
            # Get detailed metrics
            val_report, val_metrics = get_classification_report(
                val_true, val_predictions, target_names=['Negative', 'Positive']
            )
            
            # Print results
            print(f"\nEpoch {epoch+1} Results:")
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            print(f"Val F1 (macro): {val_metrics['f1'].mean():.4f}")
            print("\nDetailed Classification Report:")
            print(val_report)
            
            # Log metrics to MLflow
            mlflow.log_metrics({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_f1_macro": val_metrics['f1'].mean(),
                "val_f1_negative": val_metrics['f1'][0],
                "val_f1_positive": val_metrics['f1'][1],
                "val_precision_macro": val_metrics['precision'].mean(),
                "val_recall_macro": val_metrics['recall'].mean(),
                "learning_rate": optimizer.param_groups[0]['lr']
            }, step=epoch)
            
            # Save best model based on validation accuracy
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_f1 = val_metrics['f1'].mean()
                
                # Save model and tokenizer
                save_bert_model_and_tokenizer(
                    model=model,
                    tokenizer=tokenizer,
                    model_path='artifacts/bert_sentiment_model.pth',
                    tokenizer_path='artifacts/bert_tokenizer.pkl'
                )
                
                print(f"\n✅ New best model saved!")
                print(f"Best validation accuracy: {best_val_acc:.4f}")
                print(f"Best validation F1: {best_val_f1:.4f}")
                
                # Log best model metrics
                mlflow.log_metrics({
                    "best_val_accuracy": best_val_acc,
                    "best_val_f1": best_val_f1
                })
                
            else:
                print(f"\n❌ Validation accuracy did not improve.")
                print(f"Current best: {best_val_acc:.4f}")
        
        # Final summary
        print("\n" + "="*60)
        print("TRAINING COMPLETED")
        print("="*60)
        print(f"Best Validation Accuracy: {best_val_acc:.4f}")
        print(f"Best Validation F1 Score: {best_val_f1:.4f}")
        print(f"Model saved to: artifacts/bert_sentiment_model.pth")
        print(f"Tokenizer saved to: artifacts/bert_tokenizer.pkl")

if __name__ == "__main__":
    # Initialize DagsHub for MLflow tracking
    dagshub.init(repo_owner='alexjacob260', repo_name='Sentiment-Analysis-Tweets', mlflow=True)
    
    # Import numpy here to avoid issues
    import numpy as np
    
    # Run main training pipeline
    main()