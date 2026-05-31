import sys
import os
import torch
import pytest

# Add src to python path to import modules
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from forecaster.model import DemandQuantileForecaster, PinballLoss, TemporalAttention

def test_pinball_loss_perfect_prediction():
    """Verify that Pinball Loss computes 0.0 when predictions match targets."""
    criterion = PinballLoss()
    
    # 2 batches, 5 steps horizon
    targets = torch.tensor([[10.0, 15.0, 20.0, 25.0, 30.0],
                            [5.0, 10.0, 15.0, 20.0, 25.0]], dtype=torch.float32)
                            
    # Replicate targets 3 times for P10, P50, P90
    preds = targets.unsqueeze(2).repeat(1, 1, 3)
    
    loss = criterion(preds, targets)
    assert abs(loss.item()) < 1e-5, f"Pinball Loss should be 0.0 for perfect predictions, got {loss.item()}"

def test_pinball_loss_under_over_predictions():
    """Verify loss increases under off-target predictions."""
    criterion = PinballLoss()
    
    targets = torch.tensor([[10.0]], dtype=torch.float32)
    
    # Underprediction: q * (target - pred) -> for q=0.9, 0.9 * (10 - 8) = 1.8
    # Overprediction: (q - 1) * (target - pred) -> for q=0.1, (0.1 - 1) * (10 - 12) = 1.8
    preds_under = torch.tensor([[[8.0, 8.0, 8.0]]], dtype=torch.float32)
    preds_over = torch.tensor([[[12.0, 12.0, 12.0]]], dtype=torch.float32)
    
    loss_under = criterion(preds_under, targets)
    loss_over = criterion(preds_over, targets)
    
    assert loss_under.item() > 0.0
    assert loss_over.item() > 0.0

def test_forecaster_shapes():
    """Test that bidirectional encoder and temporal attention outputs correct shapes."""
    batch_size = 4
    seq_len = 90
    input_dim = 9
    horizon = 30
    num_quantiles = 3
    
    model = DemandQuantileForecaster(input_dim=input_dim, hidden_dim=32, horizon=horizon)
    
    # Mock inputs: batch_size=4, 90 days history, 9 features
    x = torch.randn(batch_size, seq_len, input_dim)
    
    preds = model(x)
    
    # Verify outputs match expected: (batch_size, horizon, num_quantiles)
    assert preds.shape == (batch_size, horizon, num_quantiles), f"Expected shape {(batch_size, horizon, num_quantiles)}, got {preds.shape}"

def test_quantile_sorting_constraint():
    """Test that sorting RELUs guarantees P10 <= P50 <= P90 physically coherent ordering."""
    model = DemandQuantileForecaster(input_dim=9, hidden_dim=16, horizon=30)
    x = torch.randn(2, 90, 9)
    
    preds = model(x) # (2, 30, 3)
    
    p10 = preds[:, :, 0]
    p50 = preds[:, :, 1]
    p90 = preds[:, :, 2]
    
    # All indices should satisfy p10 <= p50 <= p90
    assert torch.all(p10 <= p50).item(), "P10 should be less than or equal to P50 at all steps"
    assert torch.all(p50 <= p90).item(), "P50 should be less than or equal to P90 at all steps"
