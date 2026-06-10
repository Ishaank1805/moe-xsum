# Greedy/beam summary generation for trained MoE models.
import torch
import torch.nn.functional as F
from typing import List, Optional, Tuple
from tqdm import tqdm

from moe_xsum.models.transformer import MoETransformer, create_masks

def greedy_decode(model: MoETransformer,
                 tokenizer,
                 src_text: str,
                 max_length: int = 90,
                 device: str = 'cuda') -> str:
    model.eval()

    inputs = tokenizer(
        src_text,
        max_length=400,
        truncation=True,
        return_tensors='pt'
    ).to(device)

    src = inputs['input_ids']

    with torch.no_grad():
        src_mask = (src != tokenizer.pad_token_id).unsqueeze(1).unsqueeze(2)
        enc_output, _ = model.encode(src, src_mask)

    bos_token_id = tokenizer.bos_token_id if tokenizer.bos_token_id else tokenizer.pad_token_id
    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id else tokenizer.pad_token_id

    generated = torch.full((1, 1), bos_token_id, dtype=torch.long, device=device)

    for _ in range(max_length):
        tgt_len = generated.size(1)
        tgt_mask = torch.tril(torch.ones(tgt_len, tgt_len, device=device)).bool()
        tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(1)

        with torch.no_grad():
            dec_output, _ = model.decode(generated, enc_output, src_mask, tgt_mask)
            logits = model.output_proj(dec_output[:, -1, :])

            next_token = logits.argmax(dim=-1, keepdim=True)

        generated = torch.cat([generated, next_token], dim=1)

        if next_token.item() == eos_token_id:
            break

    summary = tokenizer.decode(generated[0], skip_special_tokens=True)

    return summary

def beam_search_decode(model: MoETransformer,
                      tokenizer,
                      src_text: str,
                      beam_size: int = 4,
                      max_length: int = 90,
                      length_penalty: float = 2.0,
                      device: str = 'cuda') -> str:
    model.eval()

    inputs = tokenizer(
        src_text,
        max_length=400,
        truncation=True,
        return_tensors='pt'
    ).to(device)

    src = inputs['input_ids']
    batch_size = src.size(0)

    with torch.no_grad():
        src_mask = (src != tokenizer.pad_token_id).unsqueeze(1).unsqueeze(2)
        enc_output, _ = model.encode(src, src_mask)

    bos_token_id = tokenizer.bos_token_id if tokenizer.bos_token_id else tokenizer.pad_token_id
    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id else tokenizer.pad_token_id
    pad_token_id = tokenizer.pad_token_id

    beams = torch.full((batch_size * beam_size, 1), bos_token_id, dtype=torch.long, device=device)
    beam_scores = torch.zeros(batch_size * beam_size, device=device)

    beam_scores[beam_size:] = -1e9

    enc_output = enc_output.repeat_interleave(beam_size, dim=0)
    src_mask = src_mask.repeat_interleave(beam_size, dim=0)

    finished_beams = []
    finished_scores = []

    for step in range(max_length):
        tgt_len = beams.size(1)
        tgt_mask = torch.tril(torch.ones(tgt_len, tgt_len, device=device)).bool()
        tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(1)

        with torch.no_grad():
            dec_output, _ = model.decode(beams, enc_output, src_mask, tgt_mask)
            logits = model.output_proj(dec_output[:, -1, :])
            log_probs = F.log_softmax(logits, dim=-1)

        vocab_size = log_probs.size(-1)

        if length_penalty != 0:
            length_norm = ((5 + step + 1) / 6) ** length_penalty
            log_probs = log_probs / length_norm

        log_probs = log_probs + beam_scores.unsqueeze(1)

        log_probs = log_probs.view(batch_size, beam_size * vocab_size)

        top_scores, top_indices = torch.topk(log_probs, beam_size, dim=-1)

        beam_indices = top_indices // vocab_size
        token_indices = top_indices % vocab_size

        new_beams = []
        new_scores = []

        for b in range(batch_size):
            for k in range(beam_size):
                beam_idx = b * beam_size + beam_indices[b, k]
                token_idx = token_indices[b, k]
                score = top_scores[b, k]

                new_beam = torch.cat([beams[beam_idx], token_idx.unsqueeze(0)])

                if token_idx == eos_token_id:
                    finished_beams.append(new_beam)
                    finished_scores.append(score.item())
                else:
                    new_beams.append(new_beam)
                    new_scores.append(score.item())

        if len(new_beams) == 0:
            break

        max_len = max(len(b) for b in new_beams)
        beams = torch.stack([
            torch.cat([b, torch.full((max_len - len(b),), pad_token_id, device=device)])
            for b in new_beams
        ])

        beam_scores = torch.tensor(new_scores, device=device)

    if finished_beams:
        best_idx = torch.tensor(finished_scores).argmax()
        best_beam = finished_beams[best_idx]
    else:
        best_beam = beams[0]

    summary = tokenizer.decode(best_beam, skip_special_tokens=True)

    return summary

def generate_summary(model, tokenizer, document: str,
                    max_length: int = 90,
                    use_beam_search: bool = True,
                    beam_size: int = 4,
                    device: str = 'cuda') -> str:
    if use_beam_search:
        return beam_search_decode(model, tokenizer, document, beam_size, max_length, device=device)
    else:
        return greedy_decode(model, tokenizer, document, max_length, device=device)

def batch_generate_summaries(model, tokenizer, test_loader, device='cuda',
                            num_samples: Optional[int] = None,
                            use_beam_search: bool = False) -> Tuple[List[str], List[str], List[str]]:
    model.eval()

    predictions = []
    references = []
    sources = []

    count = 0

    for batch in tqdm(test_loader, desc="Generating summaries"):
        for i in range(len(batch['input_ids'])):
            if num_samples and count >= num_samples:
                break

            doc = batch['document'][i]
            ref = batch['summary'][i]

            pred = generate_summary(
                model, tokenizer, doc,
                use_beam_search=use_beam_search,
                device=device
            )

            predictions.append(pred)
            references.append(ref)
            sources.append(doc)

            count += 1

        if num_samples and count >= num_samples:
            break

    print(f"\n✓ Generated {len(predictions)} summaries")

    return predictions, references, sources

def top_p_sampling(logits: torch.Tensor, p: float = 0.9) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    sorted_indices_to_remove = cumulative_probs > p

    sorted_indices_to_remove[0] = False

    sorted_probs[sorted_indices_to_remove] = 0.0
    sorted_probs = sorted_probs / sorted_probs.sum()

    sampled_index = torch.multinomial(sorted_probs, 1)
    token_id = sorted_indices[sampled_index]

    return token_id

def generate_with_sampling(model, tokenizer, src_text: str,
                          max_length: int = 90,
                          temperature: float = 1.0,
                          top_p: float = 0.9,
                          device: str = 'cuda') -> str:
    model.eval()

    inputs = tokenizer(src_text, max_length=400, truncation=True, return_tensors='pt').to(device)
    src = inputs['input_ids']

    with torch.no_grad():
        src_mask = (src != tokenizer.pad_token_id).unsqueeze(1).unsqueeze(2)
        enc_output, _ = model.encode(src, src_mask)

    bos_token_id = tokenizer.bos_token_id if tokenizer.bos_token_id else tokenizer.pad_token_id
    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id else tokenizer.pad_token_id

    generated = torch.full((1, 1), bos_token_id, dtype=torch.long, device=device)

    for _ in range(max_length):
        tgt_len = generated.size(1)
        tgt_mask = torch.tril(torch.ones(tgt_len, tgt_len, device=device)).bool()
        tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(1)

        with torch.no_grad():
            dec_output, _ = model.decode(generated, enc_output, src_mask, tgt_mask)
            logits = model.output_proj(dec_output[:, -1, :]) / temperature

            next_token = top_p_sampling(logits[0], p=top_p)

        generated = torch.cat([generated, next_token.unsqueeze(0).unsqueeze(0)], dim=1)

        if next_token.item() == eos_token_id:
            break

    summary = tokenizer.decode(generated[0], skip_special_tokens=True)

    return summary

def beam_search_with_constraints(model, tokenizer, src_text: str,
                                 beam_size: int = 4,
                                 max_length: int = 90,
                                 no_repeat_ngram_size: int = 3,
                                 device: str = 'cuda') -> str:

    def get_ngrams(sequence, n):
        ngrams = set()
        for i in range(len(sequence) - n + 1):
            ngram = tuple(sequence[i:i+n])
            ngrams.add(ngram)
        return ngrams

    def is_repeat_ngram(sequence, next_token, n):
        if len(sequence) < n - 1:
            return False

        new_ngram = tuple(sequence[-(n-1):]) + (next_token,)
        existing_ngrams = get_ngrams(sequence, n)

        return new_ngram in existing_ngrams

    model.eval()

    inputs = tokenizer(src_text, max_length=400, truncation=True, return_tensors='pt').to(device)
    src = inputs['input_ids']

    with torch.no_grad():
        src_mask = (src != tokenizer.pad_token_id).unsqueeze(1).unsqueeze(2)
        enc_output, _ = model.encode(src, src_mask)

    enc_output = enc_output.repeat_interleave(beam_size, dim=0)
    src_mask = src_mask.repeat_interleave(beam_size, dim=0)

    bos_token_id = tokenizer.bos_token_id if tokenizer.bos_token_id else tokenizer.pad_token_id
    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id else tokenizer.pad_token_id

    beams = [[bos_token_id] for _ in range(beam_size)]
    beam_scores = [0.0] * beam_size

    finished = []

    for step in range(max_length):
        all_candidates = []

        for beam_idx, (beam, score) in enumerate(zip(beams, beam_scores)):
            if beam[-1] == eos_token_id:
                finished.append((beam, score))
                continue

            beam_tensor = torch.tensor([beam], dtype=torch.long, device=device)
            tgt_len = beam_tensor.size(1)
            tgt_mask = torch.tril(torch.ones(tgt_len, tgt_len, device=device)).bool()
            tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(1)

            with torch.no_grad():
                dec_output, _ = model.decode(
                    beam_tensor,
                    enc_output[beam_idx:beam_idx+1],
                    src_mask[beam_idx:beam_idx+1],
                    tgt_mask
                )
                logits = model.output_proj(dec_output[0, -1, :])
                log_probs = F.log_softmax(logits, dim=-1)

            if no_repeat_ngram_size > 0:
                for token_id in range(len(log_probs)):
                    if is_repeat_ngram(beam, token_id, no_repeat_ngram_size):
                        log_probs[token_id] = -1e9

            topk_log_probs, topk_indices = torch.topk(log_probs, beam_size)

            for k in range(beam_size):
                candidate_beam = beam + [topk_indices[k].item()]
                candidate_score = score + topk_log_probs[k].item()
                all_candidates.append((candidate_beam, candidate_score))

        ordered = sorted(all_candidates, key=lambda x: x[1], reverse=True)
        beams = [b for b, _ in ordered[:beam_size]]
        beam_scores = [s for _, s in ordered[:beam_size]]

        if len(finished) >= beam_size:
            break

    if finished:
        best_beam, _ = max(finished, key=lambda x: x[1])
    else:
        best_beam = beams[0]

    summary = tokenizer.decode(best_beam, skip_special_tokens=True)

    return summary

def load_model_for_inference(model_path: str, device: str = 'cuda'):
    print(f"Loading model from {model_path}...")

    checkpoint = torch.load(model_path, map_location=device)

    config_dict = checkpoint['config']
    from moe_xsum.config import MoEConfig
    config = MoEConfig.from_dict(config_dict)

    model = MoETransformer(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"✓ Model loaded successfully")

    return model, config

def interactive_generation(model, tokenizer, device='cuda'):

    print("\n" + "="*80)
    print("Interactive Summary Generation")
    print("Type 'quit' to exit")
    print("="*80)

    while True:
        print("\nEnter document (or 'quit'):")
        document = input("> ")

        if document.lower() == 'quit':
            break

        if not document.strip():
            continue

        print("\nGenerating summary...")
        summary = generate_summary(model, tokenizer, document, device=device)

        print(f"\n📝 Summary: {summary}")
        print("-"*80)

if __name__ == "__main__":

    print("Testing inference functions...")

    from moe_xsum.config import MoEConfig

    config = MoEConfig(
        d_model=128,
        n_heads=4,
        n_layers=2,
        num_experts=4,
        vocab_size=1000
    )

    model = MoETransformer(config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-base")

    test_doc = "Scientists have discovered a new species of dolphin in the Amazon river. The discovery was made during an expedition last month."

    print("\n1. Testing greedy decoding...")
    try:
        summary_greedy = greedy_decode(model, tokenizer, test_doc, max_length=20, device=device)
        print(f"   Greedy: {summary_greedy}")
    except Exception as e:
        print(f"   Error: {e}")

    print("\n2. Testing beam search...")
    try:
        summary_beam = beam_search_decode(model, tokenizer, test_doc, beam_size=2, max_length=20, device=device)
        print(f"   Beam: {summary_beam}")
    except Exception as e:
        print(f"   Error: {e}")

    print("\n✓ Inference tests complete!")
