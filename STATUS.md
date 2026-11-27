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

- **Primeiro Style Rush completo: animeka style** (FLUX 3 Klein base), Modal, perfil
  `pammyrodriguessex`, L40S, fora deste repo: `~/projects/modal_runs/animeka/`.
  Datasets: 240 estilo + 240 conversão (Atlas, GPT Image 2.6 Flare low, 6 recusas) + 50 lado
  a lado; 6 épocas, 3180 steps, 2 h 15 min. Checkpoints em
  `huggingface.co/AdwolfCzar/animeka-style-rush-flux3-klein`; comparação em
  `modal_runs/animeka/train/compare_checkpoints.jpg`.
  - Custo: GPU US$4,40 (treino) + US$0,55 (smoke e a tentativa de LoRA comum parada) + Atlas
    ~US$1,97.
  - As amostras se estabilizam a partir da época 3; a conversão mantém cena e cores.
    Recomendado: `final.safetensors` (época 6); alternativa: `step001590` (época 3).

## Em andamento

- Nada.

## Não verificado ainda

- O LoRA do animeka fora das amostras fixas (prompts novos, conversão de imagens de outros
  estilos) no ComfyUI.

## Próximo

- Atlas: algumas previsões ficam presas até o limite de 600 s (2 de ~250; uma imagem com nudez
  falhou 3 vezes seguidas). Vale um limite menor por previsão.
- Captioner: uma chamada presa num provedor ainda espera o read timeout de 90 s antes de
  tentar de novo (2 de 19 imagens custaram ~5 min no fallback).

## Bloqueado

- Nada.

## Decisões do dono pendentes

- Sobras do animeka: volumes Modal `animeka-data`, `flux3-models` (pesos do Klein base, úteis
  para o próximo treino) e `animeka-runs`; `modal_runs/animeka/old_recipes/` (289 MB, pares
  de conversão da receita anterior). Apagar só com OK.
