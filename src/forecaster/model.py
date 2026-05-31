import torch
import torch.nn as nn
import torch.nn.functional as F

class PinballLoss(nn.Module):
    """
    Custom PyTorch Pinball Loss (Quantile Loss) for Quantile Regression.
    Optimizes multi-horizon predictions for quantiles q in [0.1, 0.5, 0.9].
    """
    def __init__(self, quantiles=[0.1, 0.5, 0.9]):
        super(PinballLoss, self).__init__()
        self.quantiles = quantiles

    def forward(self, preds, targets):
        """
        Args:
            preds: Predicted quantiles tensor of shape (batch_size, horizon, len(quantiles))
            targets: Actual ground-truth sales tensor of shape (batch_size, horizon)
        Returns:
            mean Pinball Loss across all steps, batches, and quantiles.
        """
        loss = 0.0
        for i, q in enumerate(self.quantiles):
            # Extract prediction for quantile i
            pred_q = preds[:, :, i]
            diff = targets - pred_q
            
            # Mathematical formula: L_q = max(q * diff, (q - 1) * diff)
            loss_q = torch.max(q * diff, (q - 1) * diff)
            loss += loss_q.mean()
            
        return loss / len(self.quantiles)

class TemporalAttention(nn.Module):
    """
    Dot-Product Attention mechanism to capture temporal alignments
    between decoder states and encoder hidden histories.
    """
    def __init__(self, hidden_dim):
        super(TemporalAttention, self).__init__()
        self.attn_linear = nn.Linear(hidden_dim * 3, hidden_dim) # combines bidirectional encoder state & decoder state
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs):
        """
        Args:
            decoder_hidden: Current hidden state of decoder of shape (batch_size, hidden_dim)
            encoder_outputs: Output history of encoder of shape (batch_size, seq_len, hidden_dim * 2)
        Returns:
            context_vector: Attentive summarization of encoder outputs (batch_size, hidden_dim * 2)
            weights: Softmax attention distribution (batch_size, seq_len, 1)
        """
        seq_len = encoder_outputs.size(1)
        # Repeat decoder hidden state across temporal sequence length
        decoder_hidden_expanded = decoder_hidden.unsqueeze(1).repeat(1, seq_len, 1)
        
        # Calculate alignment energy: tanh(W * [enc, dec])
        combined = torch.cat((encoder_outputs, decoder_hidden_expanded), dim=2)
        energy = torch.tanh(self.attn_linear(combined))
        
        # Calculate attention scores
        scores = self.v(energy) # (batch_size, seq_len, 1)
        weights = F.softmax(scores, dim=1)
        
        # Weighted context vector: sum(weights * encoder_outputs)
        context = torch.sum(weights * encoder_outputs, dim=1) # (batch_size, hidden_dim * 2)
        return context, weights

class DemandQuantileForecaster(nn.Module):
    """
    Master's level Encoder-Decoder LSTM Attention network for Multi-Horizon
    Quantile Demand Forecasting under high-variance business cycles.
    """
    def __init__(self, input_dim=4, hidden_dim=64, horizon=30, num_quantiles=3):
        super(DemandQuantileForecaster, self).__init__()
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.num_quantiles = num_quantiles
        
        # 1. Encoder: Bidirectional LSTM to capture past sales context
        self.encoder_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )
        
        # 2. Decoder: Unidirectional LSTM to step through the prediction horizon
        self.decoder_lstm = nn.LSTM(
            input_size=num_quantiles, # Recycles previous steps' predictions
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        
        # 3. Attention block
        self.attention = TemporalAttention(hidden_dim)
        
        # 4. Dense projections
        # Maps attention-concatenated decoder states to the final quantiles [P10, P50, P90]
        self.out_projection = nn.Linear(hidden_dim * 2 + hidden_dim, hidden_dim)
        self.quantile_projection = nn.Linear(hidden_dim, num_quantiles)
        
    def forward(self, x, teacher_forcing_target=None):
        """
        Args:
            x: Input sequence representing past sales/covariates of shape (batch_size, seq_len, input_dim)
            teacher_forcing_target: Target sales during training to accelerate convergence (batch_size, horizon)
        Returns:
            predictions: Quantile predictions of shape (batch_size, horizon, 3) representing [P10, P50, P90]
        """
        batch_size = x.size(0)
        
        # Run Encoder
        encoder_outputs, (enc_h, enc_c) = self.encoder_lstm(x)
        # encoder_outputs: (batch_size, seq_len, hidden_dim * 2)
        
        # Compress bidirectional encoder hidden states to match unidirectional decoder shape
        # enc_h has shape (num_layers * num_directions, batch_size, hidden_dim)
        # We take the top two layers of Bidirectional Encoder to initialize Unidirectional Decoder
        dec_h = (enc_h[0::2] + enc_h[1::2]) / 2.0
        dec_c = (enc_c[0::2] + enc_c[1::2]) / 2.0
        
        # Initialize decoder input with zeros representing baseline startup sequence
        decoder_input = torch.zeros(batch_size, 1, self.num_quantiles, device=x.device)
        
        predictions = []
        
        for t in range(self.horizon):
            # Run Decoder step
            decoder_output, (dec_h, dec_c) = self.decoder_lstm(decoder_input, (dec_h, dec_c))
            # decoder_output: (batch_size, 1, hidden_dim)
            
            # Compute attention context over encoder outputs
            context, _ = self.attention(dec_h[-1], encoder_outputs)
            # context: (batch_size, hidden_dim * 2)
            
            # Combine attention context and current decoder hidden state
            combined = torch.cat((context, dec_h[-1]), dim=1) # (batch_size, hidden_dim * 3)
            out_features = torch.relu(self.out_projection(combined))
            
            # Predict the 3 quantiles for current step t
            step_prediction = self.quantile_projection(out_features) # (batch_size, 3)
            predictions.append(step_prediction.unsqueeze(1))
            
            # Update decoder input for the next step.
            # During training, we can occasionally feed the true target (Teacher Forcing).
            # Otherwise (or during inference), we feed the predicted median (P50) or all quantiles.
            if teacher_forcing_target is not None and torch.rand(1).item() < 0.3:
                # Replicate the true value across the input units
                true_val = teacher_forcing_target[:, t].unsqueeze(1).unsqueeze(2)
                decoder_input = true_val.repeat(1, 1, self.num_quantiles)
            else:
                # Recycler: Feed the newly predicted quantiles back into the next step
                decoder_input = step_prediction.unsqueeze(1).detach()
                
        # Stack all step predictions together
        predictions = torch.cat(predictions, dim=1) # (batch_size, horizon, 3)
        
        # Ensure logical sorting constraint: P10 <= P50 <= P90
        # If necessary, enforce monotonicity to prevent crossing quantile errors
        p10 = predictions[:, :, 0:1]
        p50 = p10 + torch.relu(predictions[:, :, 1:2] - p10)
        p90 = p50 + torch.relu(predictions[:, :, 2:3] - p50)
        
        predictions = torch.cat((p10, p50, p90), dim=2)
        
        return predictions
