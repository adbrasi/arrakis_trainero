# STATUS — Arrakis Trainero

Atualizado em 2026-11-26.

## Feito

- **FLUX 3 Klein (base)** treinando no DiffSynth-Studio com o nosso loop
  (`trainero/trainers/flux3_diffsynth.py`): receita da BFL (rank 32/32, lr 1e-4,
  AdamW β 0.9/0.95, warmup ≤200), máscara na loss, chaves de LoRA no formato do ComfyUI,
  faixas de VRAM (bf16 ≥20 GB, offload ≥14 GB, fp8 abaixo). Cada sample imprime o tempo.
- **Style Rush com três datasets**:
  1. estilo: as suas imagens, caption = trigger + só a cena (quem, o quê, pose, roupa,
     objetos, cenário); luz, paleta e clima ficam com a trigger;
  2. conversão (Atlas Cloud): uma frase fixa para todos os itens;
  3. lado a lado (máscara na metade esquerda): a mesma frase do 2.
  Imagem recusada pelo modelo de conversão sai só dos datasets 2 e 3 (teste garante).
- Conversão no **Atlas Cloud**, padrão **GPT Image 2.6 Flare, quality low** (escolha do dono,
  ~US$0,80 por 100 imagens); seis modelos baratos no painel ⚙ com o custo de cada um.
- Recorte antes do envio + escala uniforme na volta: nada estica nem achata.
- ~80 estilos em `data/style_prompts.txt`, de famílias bem distantes, sem cor nem luz.
- Captioner (repo data_araknideo): os perfis de estilo (`generic-style`, `style-lora`,
  `anima-style`) não descrevem mais luz, paleta nem clima; chamadas ao OpenRouter pedem o
  provedor mais rápido (`provider.sort = throughput`).

## Em andamento

- LoRA **animeka style** (FLUX 3 Klein base) no Modal, perfil `pammyrodriguessex`, L40S,
  fora deste repo: `~/projects/modal_runs/animeka/` (app, dataset, logs). 240 imagens de
  treino + 4 de validação, 8 épocas (1920 steps), uploads em
  `huggingface.co/AdwolfCzar/animeka-style-flux3-klein`.

## Não verificado ainda

- Geração real no Atlas (a conta devolveu HTTP 402, sem saldo).

## Próximo

- Primeiro Style Rush completo num pod com FLUX 3 Klein, quando o Atlas tiver saldo.
- Captioner: uma chamada presa num provedor ainda espera o read timeout de 90 s antes de
  tentar de novo (2 de 19 imagens custaram ~5 min no fallback).

## Bloqueado

- Atlas Cloud sem saldo (HTTP 402).

## Decisões do dono pendentes

- Nenhuma.
