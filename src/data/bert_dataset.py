import torch
from torch.utils.data import Dataset
import pandas as pd
import re
from transformers import BertTokenizer

class TwitterSentimentBertDataset(Dataset):
    def __init__(self, texts, labels, tokenizer_name='bert-base-uncased', max_length=128):
        """
        BERT Dataset for Twitter Sentiment Analysis
        
        Args:
            texts: List of text strings
            labels: List of labels (0 or 1)
            tokenizer_name: Name of the BERT tokenizer to use
            max_length: Maximum sequence length for tokenization
        """
        self.texts = texts
        self.labels = labels
        self.max_length = max_length
        
        # Initialize tokenizer
        self.tokenizer = BertTokenizer.from_pretrained(tokenizer_name)
        
    def __len__(self):
        return len(self.texts)
    
    def clean_text(self, text):
        """
        Clean text for BERT processing
        
        Args:
            text: Input text string
            
        Returns:
            cleaned_text: Cleaned text string
        """
        if pd.isna(text) or not text or str(text) == 'nan':
            return ""
        
        text = str(text).strip()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove excessive punctuation (keep some for context)
        text = re.sub(r'[.]{3,}', '...', text)  # Replace multiple dots with ellipsis
        text = re.sub(r'[!]{2,}', '!', text)    # Replace multiple exclamation marks
        text = re.sub(r'[?]{2,}', '?', text)    # Replace multiple question marks
        
        return text.strip()
    
    def __getitem__(self, index):
        """
        Get a single item from the dataset
        
        Returns:
            dict containing input_ids, attention_mask, and labels
        """
        text = self.texts[index]
        label = self.labels[index]
        
        # Clean the text
        cleaned_text = self.clean_text(text)
        
        # Tokenize the text
        encoding = self.tokenizer(
            cleaned_text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def collate_fn_bert(batch):
    """
    Custom collate function for BERT dataset
    
    Args:
        batch: List of samples from the dataset
        
    Returns:
        dict containing batched tensors
    """
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels
    }