# Training, validation and checkpointing for the from-scratch MoE model.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm
import os
import json
from typing import Tuple, Optional

from moe_xsum.config import MoEConfig
from moe_xsum.models.transformer import MoETransformer, create_masks
from moe_xsum.data.dataset import prepare_dataloaders
from moe_xsum.moe import LoadBalanceTracker

def train_epoch(model: nn.Module,
                dataloader: DataLoader,
                optimizer: torch.optim.Optimizer,
                scaler: GradScaler,
                config: MoEConfig,
                device: torch.device,
                epoch: int,
                load_tracker: Optional[LoadBalanceTracker] = None) -> Tuple[float, float]:
    model.train()

    total_loss = 0
    total_aux_loss = 0
    total_tokens = 0
    pad_idx = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch_idx, batch in enumerate(pbar):
        src = batch['input_ids'].to(device)
        tgt = batch['labels'].to(device)

        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        src_mask, tgt_mask = create_masks(src, tgt_input, pad_idx)

        optimizer.zero_grad()

        with autocast('cuda', enabled=config.use_mixed_precision, dtype=torch.bfloat16):
            logits, aux_loss = model(src, tgt_input, src_mask, tgt_mask)

            vocab_size = logits.size(-1)
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                tgt_output.reshape(-1),
                ignore_index=pad_idx,
                reduction='mean'
            )

            total_loss_val = loss + aux_loss

        scaler.scale(total_loss_val).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)

        scaler.step(optimizer)
        scaler.update()

        num_tokens = (tgt_output != pad_idx).sum().item()
        total_loss += loss.item() * num_tokens
        total_aux_loss += aux_loss.item() * num_tokens
        total_tokens += num_tokens

        if load_tracker is not None and batch_idx % 100 == 0:
            with torch.no_grad():
                x_enc = model.src_embedding(src) * torch.sqrt(torch.tensor(config.d_model))
                x_enc = model.pos_encoding(x_enc)
                if hasattr(model.encoder.layers[0].ffn, 'gate'):
                    _, _, load, _ = model.encoder.layers[0].ffn.gate(x_enc)
                    load_tracker.update(load)

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'aux': f'{aux_loss.item():.4f}',
            'lr': f'{optimizer.param_groups[0]["lr"]:.2e}'
        })

    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0
    avg_aux_loss = total_aux_loss / total_tokens if total_tokens > 0 else 0

    return avg_loss, avg_aux_loss

def validate(model: nn.Module,
            dataloader: DataLoader,
            config: MoEConfig,
            device: torch.device) -> float:
    model.eval()

    total_loss = 0
    total_tokens = 0
    pad_idx = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            src = batch['input_ids'].to(device)
            tgt = batch['labels'].to(device)

            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]

            src_mask, tgt_mask = create_masks(src, tgt_input, pad_idx)

            logits, _ = model(src, tgt_input, src_mask, tgt_mask)

            vocab_size = logits.size(-1)
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                tgt_output.reshape(-1),
                ignore_index=pad_idx,
                reduction='mean'
            )

            num_tokens = (tgt_output != pad_idx).sum().item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0

    return avg_loss

def save_checkpoint(model, optimizer, epoch, loss, config, path):

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config': config.to_dict()
    }

    torch.save(checkpoint, path)
    print(f"✓ Saved checkpoint to {path}")

def load_checkpoint(path, model, optimizer=None, device='cuda'):

    checkpoint = torch.load(path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    epoch = checkpoint.get('epoch', 0)
    loss = checkpoint.get('loss', 0)

    print(f"✓ Loaded checkpoint from epoch {epoch}, loss {loss:.4f}")

    return epoch, loss

def train_moe_model(config: MoEConfig,
                   output_dir: str = './outputs/moe_model',
                   resume_from: Optional[str] = None) -> Tuple[nn.Module, object, DataLoader]:

    os.makedirs(output_dir, exist_ok=True)

    config.save(os.path.join(output_dir, 'config.json'))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("="*80)
    print(f"Training MoE Transformer")
    print("="*80)
    print(f"Configuration:")
    print(f"  Routing:          {config.routing_algorithm}")
    print(f"  Load Balancing:   {config.use_load_balancing}")
    print(f"  Num Experts:      {config.num_experts}")
    print(f"  Top-k:            {config.k_top}")
    print(f"  Device:           {device}")
    print(f"  Mixed Precision:  {config.use_mixed_precision} (bfloat16)")
    print(f"  Batch Size:       {config.batch_size}")
    print(f"  Learning Rate:    {config.learning_rate}")
    print(f"  Epochs:           {config.num_epochs}")
    print("="*80)

    print("\nPreparing data...")
    train_loader, val_loader, test_loader, tokenizer = prepare_dataloaders(config)

    config.vocab_size = len(tokenizer)
    print(f"✓ Updated vocab_size to {config.vocab_size} (from tokenizer)")

    print(f"Dataset sizes:")
    print(f"  Train batches:    {len(train_loader)}")
    print(f"  Val batches:      {len(val_loader)}")
    print(f"  Test batches:     {len(test_loader)}")

    print("\nCreating model...")
    model = MoETransformer(config).to(device)

    param_counts = model.count_parameters()
    print(f"Model created:")
    print(f"  Total parameters: {param_counts['total']:,}")
    print(f"  Expert parameters: {param_counts['expert_params']:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.98),
        eps=1e-9
    )

    def lr_lambda(step):
        if step < config.warmup_steps:
            return step / config.warmup_steps
        return max(0.1, (config.warmup_steps / step) ** 0.5)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    scaler = GradScaler('cuda', enabled=config.use_mixed_precision)

    load_tracker = LoadBalanceTracker(config.num_experts)

    start_epoch = 0
    if resume_from and os.path.exists(resume_from):
        print(f"\nResuming from checkpoint: {resume_from}")
        start_epoch, _ = load_checkpoint(resume_from, model, optimizer, device)

    best_val_loss = float('inf')
    train_losses = []
    val_losses = []

    print("\n" + "="*80)
    print("Starting Training")
    print("="*80)

    for epoch in range(start_epoch, config.num_epochs):
        print(f"\nEpoch {epoch + 1}/{config.num_epochs}")
        print("-"*80)

        train_loss, train_aux = train_epoch(
            model, train_loader, optimizer, scaler, config, device, epoch + 1, load_tracker
        )

        train_losses.append(train_loss)

        print(f"Train Loss:    {train_loss:.4f}")
        print(f"Train Aux Loss: {train_aux:.4f}")

        val_loss = validate(model, val_loader, config, device)
        val_losses.append(val_loss)

        print(f"Val Loss:      {val_loss:.4f}")

        if epoch % 2 == 0:
            load_tracker.print_stats()
            load_tracker.reset()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model, optimizer, epoch, val_loss, config,
                os.path.join(output_dir, 'best_model.pt')
            )
            print(f"✓ New best model saved (val_loss: {val_loss:.4f})")

        if (epoch + 1) % config.save_interval == 0:
            save_checkpoint(
                model, optimizer, epoch, val_loss, config,
                os.path.join(output_dir, f'checkpoint_epoch_{epoch+1}.pt')
            )

        scheduler.step()

    save_checkpoint(
        model, optimizer, config.num_epochs - 1, val_losses[-1], config,
        os.path.join(output_dir, 'final_model.pt')
    )

    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss
    }

    with open(os.path.join(output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print("\n" + "="*80)
    print("Training Complete!")
    print("="*80)
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"Final Val Loss: {val_losses[-1]:.4f}")
    print(f"Models saved to: {output_dir}")
    print("="*80)

    return model, tokenizer, test_loader

class WarmupLRScheduler:

    def __init__(self, optimizer, warmup_steps: int, d_model: int):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.d_model = d_model
        self.current_step = 0

    def step(self):
        self.current_step += 1
        lr = self._get_lr()

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def _get_lr(self):
        step = self.current_step

        if step < self.warmup_steps:
            return (self.d_model ** -0.5) * step * (self.warmup_steps ** -1.5)

        return (self.d_model ** -0.5) * (step ** -0.5)

def train_epoch_with_accumulation(model, dataloader, optimizer, scaler,
                                 config, device, epoch):
    model.train()

    total_loss = 0
    total_aux_loss = 0
    pad_idx = 0
    accumulation_steps = config.gradient_accumulation_steps

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(pbar):
        src = batch['input_ids'].to(device)
        tgt = batch['labels'].to(device)

        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        src_mask, tgt_mask = create_masks(src, tgt_input, pad_idx)

        with autocast('cuda', enabled=config.use_mixed_precision, dtype=torch.bfloat16):
            logits, aux_loss = model(src, tgt_input, src_mask, tgt_mask)

            vocab_size = logits.size(-1)
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                tgt_output.reshape(-1),
                ignore_index=pad_idx
            )

            total_loss_val = (loss + aux_loss) / accumulation_steps

        scaler.scale(total_loss_val).backward()

        if (batch_idx + 1) % accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item()
        total_aux_loss += aux_loss.item()

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'aux': f'{aux_loss.item():.4f}'
        })

    avg_loss = total_loss / len(dataloader)
    avg_aux_loss = total_aux_loss / len(dataloader)

    return avg_loss, avg_aux_loss

def quick_train(num_samples: int = 1000,
               num_epochs: int = 2,
               output_dir: str = './outputs/quick_test'):

    print("\n" + "="*80)
    print(f"Quick Training (Testing Mode)")
    print(f"  Samples: {num_samples}")
    print(f"  Epochs: {num_epochs}")
    print("="*80)

    config = MoEConfig(
        d_model=128,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        num_experts=4,
        k_top=2,
        batch_size=2,
        num_epochs=num_epochs,
        learning_rate=5e-4,
        use_subset=True,
        subset_size=num_samples,
        use_mixed_precision=True
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model, tokenizer, test_loader = train_moe_model(config, output_dir)

    print(f"\n✓ Quick training complete!")

    return model, tokenizer

class EarlyStopping:

    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

def train_with_early_stopping(config: MoEConfig, output_dir: str, patience: int = 5):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, val_loader, test_loader, tokenizer = prepare_dataloaders(config)

    config.vocab_size = len(tokenizer)

    model = MoETransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scaler = GradScaler('cuda', enabled=config.use_mixed_precision)

    early_stopping = EarlyStopping(patience=patience)

    for epoch in range(config.num_epochs):
        train_loss, train_aux = train_epoch(
            model, train_loader, optimizer, scaler, config, device, epoch + 1
        )

        val_loss = validate(model, val_loader, config, device)

        print(f"Epoch {epoch+1}: Train={train_loss:.4f}, Val={val_loss:.4f}")

        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            break

        if val_loss == early_stopping.best_loss:
            save_checkpoint(model, optimizer, epoch, val_loss, config,
                          os.path.join(output_dir, 'best_model.pt'))

    return model, tokenizer

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == '--quick':
            model, tokenizer = quick_train(num_samples=500, num_epochs=2)

        elif sys.argv[1] == '--routing':
            routing = sys.argv[2] if len(sys.argv) > 2 else 'topk'

            config = MoEConfig(
                routing_algorithm=routing,
                num_epochs=5,
                use_mixed_precision=True
            )

            model, tokenizer, test_loader = train_moe_model(
                config,
                output_dir=f'./outputs/moe_{routing}'
            )

        else:
            print("Usage: python train.py [--quick | --routing <topk|hash>]")

    else:
        print("No arguments provided. Running quick test...")
        print("Usage: python train.py [--quick | --routing <topk|hash>]")

        model, tokenizer = quick_train(num_samples=500, num_epochs=2)
