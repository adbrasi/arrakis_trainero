# STATUS — Arrakis Trainero

Atualizado em 2026-11-26.

## Feito

- **FLUX 3 Klein (base)** treinando no DiffSynth-Studio com o nosso loop
  (`trainero/trainers/flux3_diffsynth.py`): receita da BFL (rank 32/32, lr 1e-4,
  AdamW β 0.9/0.95, warmup ≤200), máscara na loss, chaves de LoRA no formato do ComfyUI,
  faixas de VRAM (bf16 ≥20 GB, offload ≥14 GB, fp8 abaixo).
- **Style Rush com três datasets**: estilo + conversão (Atlas Cloud) + lado a lado
  (máscara na metade esquerda). Restauração/artefatos removida.
- Conversão no **Atlas Cloud**, seis modelos baratos no painel ⚙ com o custo de cada um;
  padrão **GPT Image 2.6 Flare, quality low** (escolha do dono).
- Recorte antes do envio + escala uniforme na volta: nada estica nem achata; a tentativa
  é descartada se a proporção voltar com mais de 2% de diferença.
- ~80 estilos em `data/style_prompts.txt`, de famílias bem distantes, sem cor nem luz.
- Schedule do Style Rush calculado sobre a soma dos três datasets; o sample de cada época
  inclui uma conversão (musubi `--ci`, DiffSynth `ctrl_img`).

## Não verificado ainda

- Treino real do FLUX 3 Klein numa GPU (só testes sem GPU).
- Geração real no Atlas: a conta devolveu HTTP 402 (sem saldo).

## Próximo

- Com saldo no Atlas: rodar a comparação dos 6 modelos nas imagens de teste
  (`probe/compare.py` do scratchpad) e conferir se a conversão muda o estilo mantendo as cores.
- Primeiro Style Rush completo num pod com FLUX 3 Klein.

## Bloqueado

- Atlas Cloud sem saldo (HTTP 402).

## Decisões do dono pendentes

- Nenhuma.
