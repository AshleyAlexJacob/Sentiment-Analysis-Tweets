import torch
import torch.nn as nn
from transformers import BertModel, BertConfig

class BertSentimentClassifier(nn.Module):
    def __init__(self, model_name='bert-base-uncased', num_classes=2, dropout_rate=0.1, freeze_bert=False):
        super(BertSentimentClassifier, self).__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.freeze_bert = freeze_bert
        
        # Load pre-trained BERT model
        self.bert = BertModel.from_pretrained(model_name)
        
        # Freeze BERT parameters if specified
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        # Get BERT's hidden size
        self.hidden_size = self.bert.config.hidden_size
        
        # Classification layers
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.hidden_size, num_classes)
        
        # Initialize classifier weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize the classifier weights"""
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        """
        Forward pass
        
        Args:
            input_ids: Token ids of shape [batch_size, seq_len]
            attention_mask: Attention mask of shape [batch_size, seq_len]
            token_type_ids: Token type ids of shape [batch_size, seq_len]
        
        Returns:
            logits: Classification logits of shape [batch_size, num_classes]
        """
        # Get BERT outputs
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # Use [CLS] token representation for classification
        pooled_output = outputs.pooler_output  # [batch_size, hidden_size]
        
        # Apply dropout
        pooled_output = self.dropout(pooled_output)
        
        # Get classification logits
        logits = self.classifier(pooled_output)  # [batch_size, num_classes]
        
        return logits
    
    def get_embeddings(self, input_ids, attention_mask=None, token_type_ids=None):
        """
        Get BERT embeddings without classification head
        
        Returns:
            embeddings: BERT embeddings of shape [batch_size, hidden_size]
        """
        with torch.no_grad():
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            return outputs.pooler_output